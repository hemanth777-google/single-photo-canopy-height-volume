#!/usr/bin/env python3
"""Plant segmentation by SAM 2, prompted without using plant colour.

Why this module exists
----------------------
segmentation_robustness.py showed that every colour-threshold rule we have can
break, and that the current HSV box breaks catastrophically and silently: under a
1.3x white balance shift the mask keeps 12% of its area and the plant ranking
collapses from 1.000 to 0.000. The fix has to move the BOUNDARY decision off
colour.

segment_object.py already wraps SAM 2, but its geometric prompt was written for a
box or an orange filling the middle of the frame. It seeds positives inside a
fixed central ellipse of 0.44 x 0.44 of the frame. Our plant photos have a narrow
vertical board on a bright concrete floor, so that ellipse reaches past the board
edges and the "foreground" it finds is the FLOOR. The seeds land off the board and
SAM 2 faithfully segments what it was asked for. Measured: IoU 0.000 against the
HSV mask on the two large plants, while the one small plant where the heuristic
happens to work came out fine. So the failure was the prompt, not the model.

The prompt used here
--------------------
The only assumption is that the plant rests on a support surface that is visually
distinguishable from it. That is the SAME assumption support_surface_anchor.py
already makes, so it adds no new requirement to the pipeline.

    1. split brightness with Otsu and take the dark class
    2. board = the dark connected component nearest the image centre
    3. learn the board's OWN colour distribution, robustly (median and MAD in Lab)
    4. objects = pixels inside the board's outline that sit far from that
       distribution, measured in standard deviations
    5. the largest such object supplies the positive seeds, and negatives go on
       the bare board around it

Step 3 is the important one, and it replaces a first version of this module that
filled the board's holes instead. Hole filling assumes the plant is BRIGHTER than
its support, and the red mandevilla is not: its leaves measure L = 105 against the
board's L = 95, so it merged into the board and the largest "hole" turned out to be
the photographer's shoes. Learning the board's colour and flagging departures from
it separates cleanly on all five plants, because the mandevilla differs from the
board in chroma even though it matches in brightness:

    distance from board colour, in sigma:  plant 10th pct 3.4 to 7.3
                                           board 95th pct 2.1 to 2.4

Nothing here refers to green, or to hue at all. The rule is "different from the
surface it stands on", not "green", so a red, brown, dry, or variegated plant
prompts the same way. That is the property the HSV box lacks.

What this does and does not fix
-------------------------------
It moves the boundary decision from a fixed colour threshold to SAM 2, and the
seed decision from a fixed colour threshold to a per-image, self-learned contrast
with the support. It would still fail where the plant matches its support in both
brightness and chroma, and it still needs a support surface to be findable at all.
"""
import cv2
import numpy as np

SAM_LONG = 1024        # SAM 2 inference resolution on the long side, CPU friendly
MIN_BLOB_FRAC = 2e-5   # ignore specks smaller than this fraction of the frame


_SAM = None


def load_sam():
    global _SAM
    if _SAM is None:
        from ultralytics import SAM
        _SAM = SAM("sam2_b.pt")
    return _SAM


def _fill_holes(mask_u8):
    """Binary fill of enclosed holes, via flood fill from the border."""
    h, w = mask_u8.shape
    ff = mask_u8.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 255)
    return mask_u8 | cv2.bitwise_not(ff)


CONTRAST_SIGMA = 3.0   # how far from the board's own colour counts as "an object"


def find_support_and_objects(bgr, sigma=CONTRAST_SIGMA):
    """Return (board_mask, object_mask) without ever naming a colour.

    board_mask   the support surface the plant stands on
    object_mask  things sitting ON that surface, plant included

    Objects are found by learning the board's own colour and flagging pixels that
    depart from it, rather than by asking whether a pixel is green or bright.
    """
    h, w = bgr.shape[:2]
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    v = cv2.GaussianBlur(v, (0, 0), max(1.0, min(h, w) / 400.0))

    _, dark = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    n, lbl, stats, cent = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), bool), np.zeros((h, w), bool)

    # The board is the dark region that actually contains the middle of the frame.
    # Scoring by distance-to-centre alone would pick a shadow; requiring real area
    # as well keeps it on the board.
    cx, cy = w / 2.0, h / 2.0
    def sc(i):
        d = ((cent[i][0] - cx) / w) ** 2 + ((cent[i][1] - cy) / h) ** 2
        return d - 3.0 * stats[i, cv2.CC_STAT_AREA] / (h * w)
    board_lbl = min(range(1, n), key=sc)
    board = (lbl == board_lbl)

    # The search region is the board's filled outline, so a plant that merged into
    # the dark class (a dark plant on a dark board) is still inside it.
    region = _fill_holes((board.astype(np.uint8)) * 255) > 0
    if board.sum() < 500:
        return board, np.zeros((h, w), bool)

    # Robust board colour: median and MAD, so the plant sitting on the board does
    # not drag the statistics toward itself the way a mean and std would.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = lab[board]
    med = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - med), axis=0) * 1.4826 + 1e-3
    dist = np.abs((lab - med) / mad).max(axis=2)

    objects = region & (dist > sigma)
    objects = cv2.morphologyEx(objects.astype(np.uint8), cv2.MORPH_OPEN,
                               np.ones((5, 5), np.uint8))
    objects = cv2.morphologyEx(objects, cv2.MORPH_CLOSE,
                               np.ones((15, 15), np.uint8)) > 0
    return board, objects


def _prompt_points(board, objects, k_pos=6, k_neg=4, seed=0):
    """Positive seeds inside the largest object, negatives on the bare board."""
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(
        objects.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None, None
    h, w = objects.shape
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + int(np.argmax(areas))
    if areas.max() < MIN_BLOB_FRAC * h * w:
        return None, None
    blob = lbl == big

    rng = np.random.RandomState(seed)
    # Erode before sampling so seeds sit well inside the plant, not on its fringe,
    # where a point can easily land on background showing through the canopy.
    r = max(3, int(0.05 * np.sqrt(blob.sum())) | 1)
    inner = cv2.erode(blob.astype(np.uint8), np.ones((r, r), np.uint8)) > 0
    if inner.sum() < 20:
        inner = blob
    ys, xs = np.where(inner)
    idx = rng.choice(len(xs), min(k_pos - 1, len(xs)), replace=False)
    pos = [[float(cent[big][0]), float(cent[big][1])]]
    pos += [[float(xs[i]), float(ys[i])] for i in idx]

    # Negatives: bare board well away from any object. Board points are far more
    # informative than frame corners here, because the mistake we are guarding
    # against is SAM 2 swallowing the board, not the floor. Corners are only used
    # to pad if the board offers too few clean pixels.
    #
    # The total point count is capped deliberately: this SAM 2 build silently
    # returns an EMPTY mask once the prompt grows past about ten points, which is
    # how the first version of this function failed on every plant.
    far = cv2.dilate(objects.astype(np.uint8),
                     np.ones((max(3, r * 4) | 1,) * 2, np.uint8)) == 0
    bare = board & far
    neg = []
    if bare.sum() > 50:
        bys, bxs = np.where(bare)
        bidx = rng.choice(len(bxs), min(k_neg, len(bxs)), replace=False)
        neg = [[float(bxs[i]), float(bys[i])] for i in bidx]
    corners = [[8.0, 8.0], [w - 8.0, 8.0], [8.0, h - 8.0], [w - 8.0, h - 8.0]]
    neg += corners[: max(0, k_neg - len(neg))]
    return pos[:k_pos], neg[:k_neg]


def segment_plant_sam(bgr, fallback=None, return_info=False):
    """Boolean plant mask at full input resolution, prompted without hue.

    fallback: a mask to return if the prompt or SAM 2 fails. If None, the
    brightness-derived object blob is used, which is still colour agnostic.
    """
    H, W = bgr.shape[:2]
    board, objects = find_support_and_objects(bgr)
    info = {"board_frac": float(board.mean()), "object_frac": float(objects.mean())}

    pos, neg = _prompt_points(board, objects)
    if pos is None:
        info["status"] = "no object blob found"
        out = fallback if fallback is not None else objects
        return (out, info) if return_info else out

    try:
        model = load_sam()
    except Exception as e:
        info["status"] = f"SAM2 unavailable ({type(e).__name__})"
        out = fallback if fallback is not None else objects
        return (out, info) if return_info else out

    s = SAM_LONG / max(H, W)
    small = cv2.resize(bgr, (round(W * s), round(H * s)))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    pts = [[p[0] * s, p[1] * s] for p in pos] + [[p[0] * s, p[1] * s] for p in neg]
    labels = [1] * len(pos) + [0] * len(neg)

    # Retry ladder: this SAM 2 build returns an empty mask if the prompt is too
    # large, and the failure is silent, so we shed negatives before giving up.
    data = None
    for n_neg in (len(neg), 2, 0):
        sub = pts[: len(pos) + n_neg]
        sub_lab = labels[: len(pos) + n_neg]
        res = model(rgb, points=[sub], labels=[sub_lab], verbose=False)
        md = res[0].masks
        if md is not None and md.data is not None and len(md.data) > 0:
            data = md.data.cpu().numpy()
            info["n_negatives_used"] = n_neg
            break
    if data is None:
        info["status"] = "SAM2 returned no mask"
        out = fallback if fallback is not None else objects
        return (out, info) if return_info else out

    m = np.any(data > 0.5, axis=0).astype(np.uint8)
    mask = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)

    # Guard against the failure that made the old prompt useless: SAM 2 latching
    # onto the board or the floor instead of the plant. Both show up as a mask
    # far larger than the blob that seeded it.
    seed_area = max(objects.sum(), 1)
    ratio = mask.sum() / seed_area
    info["mask_over_seed"] = round(float(ratio), 2)
    if not (0.2 < ratio < 5.0) or mask.mean() > 0.5:
        info["status"] = f"rejected, mask/seed={ratio:.2f}"
        out = fallback if fallback is not None else objects
        return (out, info) if return_info else out

    info["status"] = "ok"
    return (mask, info) if return_info else mask


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------

MIN_AREA_FRAC = 0.0005   # below this the "plant" is speckle
MAX_AREA_FRAC = 0.40     # coarse backstop on frame coverage
MIN_ON_SUPPORT = 0.60    # fraction of the mask that must lie on the support
MAX_MASK_OVER_SUPPORT = 0.50   # a plant may not cover most of the surface it stands on


def mask_quality(mask, board=None):
    """Sanity checks on a plant mask. Returns (ok, list_of_reasons).

    The failure this exists for is silent. In segmentation_robustness.py the HSV
    rule under a 1.3x white balance shift kept 12% of its correct area and the
    plant ranking fell to 0.000, and nothing anywhere noticed. A volume was still
    printed. These checks make that case refuse to answer instead.

    Two support-relative checks, because they catch different failures:

    on-support fraction
        How much of the mask lies inside the support's outline. Catches a mask
        that has wandered OFF the support, which is how the resolution bug in
        segment_plant() failed: on a downscaled frame it put the mask on the
        concrete floor at the frame edge.

    mask over support area
        How much of the support the mask covers. Catches a mask that has
        swallowed the support itself, which is how the white balance shift fails:
        the board's hue moves into the green band, HSV takes most of the board,
        and 96 to 99% of that bad mask is still technically "on" the support, so
        the first check cannot see it. Measured on the five plants, this ratio is
        0.03 to 0.21 when the mask is right and 0.64 to 0.89 when it has taken the
        board. The 0.50 threshold sits in that gap with margin on both sides, and
        states something physical: a plant does not cover most of the surface it
        is standing on.

    Both thresholds are calibrated on five plants in one rig. They are sanity
    bounds, not tuned parameters, and they need rechecking on the larger dataset.
    """
    reasons = []
    frac = float(mask.mean())
    if frac < MIN_AREA_FRAC:
        reasons.append(f"mask covers only {frac*100:.3f}% of the frame")
    if frac > MAX_AREA_FRAC:
        reasons.append(f"mask covers {frac*100:.1f}% of the frame, too large for a plant")

    if mask.any() and board is not None and board.any():
        region = _fill_holes(board.astype(np.uint8) * 255) > 0
        on = float((mask & region).sum()) / float(mask.sum())
        if on < MIN_ON_SUPPORT:
            reasons.append(f"only {on*100:.0f}% of the mask sits on the support surface")
        over = float(mask.sum()) / float(max(region.sum(), 1))
        if over > MAX_MASK_OVER_SUPPORT:
            reasons.append(f"mask covers {over*100:.0f}% of the support surface, "
                           "so it has taken the surface rather than the plant")
    return (not reasons), reasons


def segment_plant_checked(bgr, method="support_contrast", return_info=False):
    """Segment, then refuse to return a mask that fails the sanity checks.

    method: "support_contrast" (colour agnostic, best worst-case in the
            robustness sweep), "sam2", or "hsv" (the original rule).

    Returns (mask, info). info["ok"] is False when the mask failed its checks, in
    which case the caller should decline to report a volume rather than report a
    wrong one.
    """
    from reconstruct_volume import segment_plant as _hsv

    board, objects = find_support_and_objects(bgr)
    if method == "hsv":
        mask = _hsv(bgr)
    elif method == "sam2":
        mask = segment_plant_sam(bgr, fallback=objects)
    elif method == "support_contrast":
        mask = objects
    else:
        raise ValueError(f"unknown method {method!r}")

    ok, reasons = mask_quality(mask, board)
    info = {"method": method, "ok": ok, "reasons": reasons,
            "area_frac": round(float(mask.mean()), 5)}
    return (mask, info) if return_info else mask


if __name__ == "__main__":
    import sys
    from reconstruct_volume import load_image, segment_plant
    from pathlib import Path

    for p in sorted(Path("Fixed Height Images").glob("*.JPG")):
        bgr = load_image(str(p))
        s = 1400 / max(bgr.shape[:2])
        small = cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)))
        hsv = segment_plant(small)
        m, info = segment_plant_sam(small, fallback=hsv, return_info=True)
        iou = (m & hsv).sum() / max((m | hsv).sum(), 1)
        print(f"{p.stem:<24} sam_area={m.sum():>8d} hsv_area={hsv.sum():>8d} "
              f"IoU={iou:.3f}  {info['status']}  mask/seed={info.get('mask_over_seed')}")
