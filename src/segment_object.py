#!/usr/bin/env python3
"""Class-agnostic top-down object segmentation for the fixed-height dataset.

Replaces the HSV green/red colour threshold (species-specific, mis-grabs leaf
edges, fails on a brown box or an orange) with SAM 2, prompted geometrically:
the object is centred on a dark uniform table, so we seed positive points on the
central non-table blob and negative points at the corners (table/floor). Nothing
about colour or species is assumed -> works on plant, cardboard box, or orange.

Falls back to the foreground-blob mask if SAM 2 is unavailable.
"""
from pathlib import Path
import cv2
import numpy as np

_SAM = None
SAM_LONG = 1024   # downscale long side for CPU-friendly SAM inference


def load_sam():
    global _SAM
    if _SAM is None:
        from ultralytics import SAM
        _SAM = SAM("sam2_b.pt")
    return _SAM


def _foreground_blob(bgr):
    """Central object-vs-dark-table foreground (used for seeds + as fallback)."""
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32)
    s = hsv[..., 1].astype(np.float32)
    table_v = np.percentile(v, 40)               # dark table dominates the low end
    fg = ((v > table_v + 35) | (s > 70)).astype(np.uint8)
    # restrict to a central ellipse -> excludes floor/shoes at the frame edges
    cy, cx = H / 2, W / 2
    Y, X = np.ogrid[:H, :W]
    central = ((X - cx) ** 2 / (0.44 * W) ** 2 + (Y - cy) ** 2 / (0.44 * H) ** 2) <= 1
    fg &= central
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return fg.astype(bool), (cx, cy)
    # component whose centroid is nearest the image centre, weighted by size
    best = min(range(1, n),
               key=lambda i: (cent[i][0] - cx) ** 2 + (cent[i][1] - cy) ** 2
                             - 0.15 * stats[i, cv2.CC_STAT_AREA])
    blob = lbl == best
    return blob, (float(cent[best][0]), float(cent[best][1]))


def _seed_points(blob, centroid, k=5):
    """Positive seeds: centroid + random interior points of the foreground blob."""
    ys, xs = np.where(blob)
    pts = [list(centroid)]
    if len(xs) > k:
        idx = np.random.RandomState(0).choice(len(xs), k, replace=False)
        pts += [[float(xs[i]), float(ys[i])] for i in idx]
    return pts


def _height_seeds(depth, k=6):
    """Class-agnostic seeds from HEIGHT above the table (works for any object,
    colour-independent). depth in metres; table = robust background level."""
    soil = float(np.median(depth))
    height = soil - depth                         # raised (nearer) -> positive
    pos = height[height > 0]
    if pos.size == 0:
        return [], np.zeros(depth.shape, bool)
    thr = max(0.08, float(np.percentile(pos, 90)))   # firmly-raised pixels only
    fg = (height > thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return [], fg.astype(bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = lbl == big
    ys, xs = np.where(blob)
    pts = [[float(cent[big][0]), float(cent[big][1])]]
    if len(xs) > k:
        idx = np.random.RandomState(0).choice(len(xs), k, replace=False)
        pts += [[float(xs[i]), float(ys[i])] for i in idx]
    return pts, blob


def segment_with_depth(bgr, depth, use_sam=True):
    """SAM2 seeded by HEIGHT above the table (class-agnostic, off-centre safe)."""
    H, W = bgr.shape[:2]
    pts, blob = _height_seeds(depth)
    if not pts:
        return _foreground_blob(bgr)[0]
    if not use_sam:
        return blob
    try:
        model = load_sam()
    except Exception:
        return blob
    scale = SAM_LONG / max(H, W)
    small = cv2.resize(bgr, (round(W * scale), round(H * scale)))
    sh, sw = small.shape[:2]
    pos = [[p[0] * scale, p[1] * scale] for p in pts]
    neg = [[8, 8], [sw - 8, 8], [8, sh - 8], [sw - 8, sh - 8]]
    prompts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    res = model(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), points=[prompts], labels=[labels], verbose=False)
    md = res[0].masks
    if md is None or md.data is None or len(md.data) == 0:
        return blob
    masks = md.data.cpu().numpy() > 0.5            # (k, h, w)
    # choose the mask that best covers the seeds AND isn't the whole table (<45%)
    seed_xy = [(int(p[0]), int(p[1])) for p in pos]
    best, best_score = None, -1
    for m in masks:
        if m.mean() > 0.45:
            continue
        hits = sum(m[y, x] for x, y in seed_xy if 0 <= y < m.shape[0] and 0 <= x < m.shape[1])
        if hits > best_score:
            best, best_score = m, hits
    if best is None:
        return blob
    mask = cv2.resize(best.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask if mask.sum() > 0.3 * blob.sum() else blob


def _table_object(bgr):
    """Locate the object as the compact non-table region sitting ON the dark
    table. Robust + class-agnostic for the lab setup: detect the big dark table
    rectangle, then the largest bright/coloured blob inside its bounds (this
    also excludes the concrete floor and shoes outside the table)."""
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2].astype(np.float32)
    S = hsv[..., 1].astype(np.float32)
    tv = np.percentile(V, 55)
    table = ((V < tv) & (S < 70)).astype(np.uint8)
    table = cv2.morphologyEx(table, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(table, 8)
    if n <= 1:
        return _foreground_blob(bgr)[0], None
    ti = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    table_mask = (lbl == ti).astype(np.uint8)
    # Convex hull of the table fills the object's "hole"; hull minus table = the
    # object sitting on the table (colour-independent; excludes floor & shoes,
    # which lie OUTSIDE the hull).
    cnts, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack([c.reshape(-1, 2) for c in cnts]))
    filled = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(filled, hull, 1)
    table_dil = cv2.dilate(table_mask, np.ones((9, 9), np.uint8))
    obj = ((filled == 1) & (table_dil == 0)).astype(np.uint8)
    obj = cv2.morphologyEx(obj, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, np.ones((45, 45), np.uint8))
    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(obj, 8)
    if n2 <= 1:
        return _foreground_blob(bgr)[0], None
    oi = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
    blob = lbl2 == oi
    ys, xs = np.where(blob)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return blob, bbox


def segment_table_object(bgr, use_sam=True):
    """Table-detected object + SAM2 box-prompt refinement (class-agnostic)."""
    H, W = bgr.shape[:2]
    blob, bbox = _table_object(bgr)
    if bbox is None or not use_sam:
        return blob
    try:
        model = load_sam()
    except Exception:
        return blob
    scale = SAM_LONG / max(H, W)
    small = cv2.resize(bgr, (round(W * scale), round(H * scale)))
    box = [c * scale for c in bbox]
    res = model(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), bboxes=[box], verbose=False)
    md = res[0].masks
    if md is None or md.data is None or len(md.data) == 0:
        return blob
    m = np.any(md.data.cpu().numpy() > 0.5, axis=0).astype(np.uint8)
    mask = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    if mask.mean() > 0.5 or mask.sum() < 0.25 * blob.sum():   # grabbed table / collapsed
        return blob
    return mask


def segment_object(bgr, use_sam=True):
    """Boolean object mask (full image resolution)."""
    H, W = bgr.shape[:2]
    blob, centroid = _foreground_blob(bgr)
    if not use_sam:
        return blob

    try:
        model = load_sam()
    except Exception as e:
        print(f"  SAM2 unavailable ({type(e).__name__}: {e}); using foreground blob.")
        return blob

    scale = SAM_LONG / max(H, W)
    small = cv2.resize(bgr, (round(W * scale), round(H * scale)))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    sh, sw = small.shape[:2]
    pos = [[p[0] * scale, p[1] * scale] for p in _seed_points(blob, centroid)]
    neg = [[8, 8], [sw - 8, 8], [8, sh - 8], [sw - 8, sh - 8]]  # corners = table/floor
    pts = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    res = model(rgb, points=[pts], labels=[labels], verbose=False)
    md = res[0].masks
    if md is None or md.data is None or len(md.data) == 0:
        return blob
    m = np.any(md.data.cpu().numpy() > 0.5, axis=0).astype(np.uint8)
    mask = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    if mask.sum() < 0.2 * blob.sum():             # SAM collapsed -> fallback
        return blob
    return mask


def overlay(bgr, mask, path):
    o = bgr.copy()
    o[mask] = (0.4 * o[mask] + 0.6 * np.array([0, 200, 0])).astype(np.uint8)
    cv2.imwrite(str(path), o)


if __name__ == "__main__":
    import sys
    outdir = Path("results/seg_test"); outdir.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[1:]:
        bgr = cv2.imread(p)
        m = segment_object(bgr)
        op = outdir / (Path(p).stem.replace(" ", "_") + "_seg.png")
        overlay(bgr, m, op)
        print(f"{Path(p).name:42s} mask_px={int(m.sum()):>10,}  frac={m.mean():.3f}  -> {op}")
