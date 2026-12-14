#!/usr/bin/env python3
"""Step 4 of the 2026-09-23 known-object study: which depth route gets HEIGHT right.

Grid: 6 backbones x 3 framings (src/ko_depth.py) x 3 ground anchors, on the eight
known objects, against the hand-measured heights (experiments/ko7_truth.py).
The object mask is the verified geometric mask from ko7_masks.py (red outline,
checked by eye), so only depth + anchor are being graded here.

Anchors (all scale-free: h = H (1 - Z / Z_floor), H = 1.00 m, the rig height,
which is exact for a level camera because Z is depth along the optical axis):
  plane   robust plane on inverse depth over every non-object pixel in the frame
  ring    the same plane fitted only to a floor ring 1.5 to 6 cm-equivalent
          (15 to 60 working px) around the object
  ringmed the median depth of that ring, one number

Height statistic: 95th percentile of h over the mask (the top face dominates the
mask of a prism seen from above). Volume: the matched top-surface operator, 1 cm
ground grid, tallest point per cell, each pixel placed at its own ground
coordinates X = (u - cx) (H - h) / fx, so the magnified top face is shrunk back
to its true size. Footprint sides = minimum-area rectangle of cells above half
the height, plus one cell.

Nothing is fitted to the objects. Writes results/appl/ko7_heights.{json,csv}.
Usage: venv/bin/python experiments/ko7_heights.py [depth|depthpro|score|all]
(depthpro is about 7 min per image on this CPU, so it runs on its own)
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import ko_depth as kd                               # noqa: E402
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX  # noqa: E402
import ground_plane as gp                            # noqa: E402
from ground_plane import fit_inverse_depth_plane    # noqa: E402

# the ring is a few percent of a full frame by design; the 2 percent floor in
# ground_plane guards the whole-frame fit, not a deliberately local one
gp.MIN_BG_FRAC = 0.001
from ko7_depths import key_of                        # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "results" / "appl"
H_CAM = 1.00
WORK = 1920
FX_NATIVE = MAIN_CAM_FX_AT_5712 * 8064 / MAIN_CAM_LONG_PX
BACKBONES = ["m3d_small", "m3d_large", "depthpro", "zoedepth", "dav2_indoor", "dav2_outdoor"]
FRAMINGS = ["full", "land", "roi"]
ANCHORS = ["plane", "ring", "ringmed"]
CELL = 0.01


def frames(photo):
    """Yield (framing, rgb, fx, cx, cy, mask) for one photo."""
    full = np.asarray(Image.open(photo).convert("RGB"))
    Hn, Wn = full.shape[:2]
    s = WORK / max(Hn, Wn)
    rgb = cv2.resize(full, (round(Wn * s), round(Hn * s)), interpolation=cv2.INTER_AREA)
    m = cv2.imread(f"results/appl/ko7_masks/{key_of(photo)}_geo.png", 0) > 0
    fx = FX_NATIVE * s
    for fr in ("full", "land"):
        yield fr, rgb, fx, rgb.shape[1] / 2, rgb.shape[0] / 2, m
    ys, xs = np.where(m)
    cy, cx = ys.mean() / s, xs.mean() / s
    half = max(1.5 * max(np.ptp(ys), np.ptp(xs)) / s, 700)
    y0, y1 = int(max(0, cy - half)), int(min(Hn, cy + half))
    x0, x1 = int(max(0, cx - half)), int(min(Wn, cx + half))
    crop = full[y0:y1, x0:x1]
    r = 1064 / max(crop.shape[:2])
    crop = cv2.resize(crop, (round(crop.shape[1] * r), round(crop.shape[0] * r)), interpolation=cv2.INTER_AREA)
    mn = cv2.resize(m.astype(np.uint8), (Wn, Hn), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
    mn = cv2.resize(mn, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    yield "roi", crop, FX_NATIVE * r, (Wn / 2 - x0) * r, (Hn / 2 - y0) * r, mn


def ring_of(mask, fx):
    k = fx / (FX_NATIVE * WORK / 8064)                  # >1 when the frame is zoomed
    inner = ndimage.binary_dilation(mask, iterations=max(1, int(15 * k)))
    outer = ndimage.binary_dilation(mask, iterations=max(2, int(60 * k)))
    return outer & ~inner


def height_map(d, mask, fx, cx, cy, anchor):
    if anchor == "plane":
        bg = ~ndimage.binary_dilation(mask, iterations=10)
        Zf, _ = fit_inverse_depth_plane(d, bg, fx, fx, cx, cy)
    elif anchor == "ring":
        Zf, _ = fit_inverse_depth_plane(d, ring_of(mask, fx), fx, fx, cx, cy)
    else:
        Zf = np.full_like(d, float(np.median(d[ring_of(mask, fx)])))
    return np.clip(H_CAM * (1.0 - d / Zf), 0, None)


def measure(h, mask, fx, cx, cy):
    hv = h[mask]
    H95 = float(np.percentile(hv, 95))
    v, u = np.nonzero(mask)
    z = H_CAM - h[v, u]
    X, Y = (u - cx) * z / fx, (v - cy) * z / fx
    lo = np.array([X.min(), Y.min()])
    ix, iy = ((X - lo[0]) / CELL).astype(int), ((Y - lo[1]) / CELL).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    top = np.full(nx * ny, -np.inf)
    np.maximum.at(top, ix * ny + iy, h[v, u])
    top = top.reshape(nx, ny)
    occ = np.isfinite(top)
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, np.ones((3, 3))))
    t = np.where(np.isfinite(top), top, np.nan)
    fill = ndimage.generic_filter(t, np.nanmean, size=3, mode="constant", cval=np.nan)
    t = np.where(np.isfinite(t), t, fill)
    t = np.clip(np.nan_to_num(t, nan=0.0), 0, None) * occ
    vol_L = float(t.sum()) * CELL ** 2 * 1000
    cxs, cys = np.nonzero(occ & (t > 0.5 * H95))
    if len(cxs) >= 3:
        (_, _), (a, b), _ = cv2.minAreaRect((np.c_[cxs, cys].astype(np.float32) + 0.5) * 100 * CELL)
    else:
        a = b = 0.0
    return {"H_p95_cm": round(H95 * 100, 2), "H_max_cm": round(float(hv.max()) * 100, 2),
            "L_cm": round(max(a, b) + 1, 1), "B_cm": round(min(a, b) + 1, 1),
            "footprint_cm2": int(occ.sum()), "vol_L": round(vol_L, 4)}


def combos(b):
    """land only differs from full for Metric3D (fixed 616 x 1064 canvas); the HF
    processors keep the aspect ratio, so for them land is not run."""
    return [fr for fr in FRAMINGS if not (fr == "land" and not b.startswith("m3d"))]


def run_depth(backbones):
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        for fr, rgb, fx, cx, cy, m in frames(p):
            for b in backbones:
                if fr not in combos(b):
                    continue
                t0 = time.time()
                kd.depth(rgb, fx, key_of(p), b, fr)
                print(f"{Path(p).stem[:24]:25s} {fr:5s} {b:13s} {time.time() - t0:5.1f}s", flush=True)


def score():
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    rows = []
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        name = Path(p).stem
        t = truth[name]
        for fr, rgb, fx, cx, cy, m in frames(p):
            for b in BACKBONES:
                if fr not in combos(b) or not (kd.CACHE / f"ko7x_{key_of(p)}_{b}_{fr}.npy").exists():
                    continue
                d = kd.depth(rgb, fx, key_of(p), b, fr)
                for a in ANCHORS:
                    try:
                        res = measure(height_map(d, m, fx, cx, cy, a), m, fx, cx, cy)
                    except Exception as e:
                        res = {"err": f"{type(e).__name__}: {str(e)[:60]}"}
                    row = {"object": name, "shape": t["shape"], "backbone": b, "framing": fr, "anchor": a,
                           "true_H_cm": t["hand_H_cm"], "true_L_cm": t["hand_L_cm"], "true_B_cm": t["hand_B_cm"],
                           "true_vol_L": t["hand_vol_L"], **res}
                    if "H_p95_cm" in res:
                        row["H_err_pct"] = round(100 * (res["H_p95_cm"] - t["hand_H_cm"]) / t["hand_H_cm"], 1)
                        row["L_err_pct"] = round(100 * (res["L_cm"] - t["hand_L_cm"]) / t["hand_L_cm"], 1)
                        row["B_err_pct"] = round(100 * (res["B_cm"] - t["hand_B_cm"]) / t["hand_B_cm"], 1)
                        row["vol_ratio"] = round(res["vol_L"] / t["hand_vol_L"], 3)
                    rows.append(row)
    json.dump(rows, open(OUT / "ko7_heights.json", "w"), indent=1)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(OUT / "ko7_heights.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # summary per configuration
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        if "H_err_pct" in r:
            g[(r["backbone"], r["framing"], r["anchor"])].append(r)
    summ = []
    for k, rs in g.items():
        he = np.array([abs(r["H_err_pct"]) for r in rs])
        vr = np.array([r["vol_ratio"] for r in rs])
        summ.append((float(np.median(he)), k, float(np.mean(he)),
                     float(np.exp(np.median(np.abs(np.log(np.clip(vr, 1e-6, None)))))), len(rs)))
    summ.sort()
    print(f"{'backbone':13s} {'frame':5s} {'anchor':8s} medAbsHerr meanAbsHerr volFold n")
    for med, k, mean, vf, n in summ:
        print(f"{k[0]:13s} {k[1]:5s} {k[2]:8s} {med:9.1f}% {mean:10.1f}% {vf:6.2f}x {n}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("depth", "all"):
        run_depth([b for b in BACKBONES if b != "depthpro"])
    if what == "depthpro":
        run_depth(["depthpro"])
    if what in ("score", "all"):
        score()
