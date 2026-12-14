#!/usr/bin/env python3
"""Step 6 of the 2026-09-23 known-object study: multi-zoom test-time ensemble.

ko7_heights showed the zoom of the crop decides a lot: a tight crop makes the
orange read 21 cm (true 8.5), the full frame makes the slim box read 10 cm (true
34). Nothing is known in deployment about which zoom suits which object, so the
honest fix is to run each network at several zooms and take the MEDIAN height map
ratio, not to pick a zoom per object.

Zooms: square crops centred on the object mask, side = k x the object's larger
image extent, k in {1.5, 2, 3, 4, 6}, plus the full 1920 px frame; each crop is
resized to 1064 px with fx scaled accordingly. Anchor: floor ring (ring median of
depth, 1.5 to 6 cm-equivalent around the object) in each zoom, so every zoom
gives a scale-free ratio map h = H (1 - Z / Z_ring). The per-pixel ratio maps are
mapped back to the 1920 frame and the median across zooms is taken, then measured
with the same operator as ko7_heights.

Nothing is fitted. Writes results/appl/ko7_zoom.{json,csv}
Usage: venv/bin/python experiments/ko7_zoom.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import ko_depth as kd                                     # noqa: E402
from ko7_depths import key_of                              # noqa: E402
from ko7_heights import FX_NATIVE, H_CAM, WORK, measure, ring_of  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "results" / "appl"
KS = [1.5, 2.0, 3.0, 4.0, 6.0]
BACKBONES = ["zoedepth", "dav2_outdoor", "dav2_indoor", "m3d_large", "m3d_small"]


def zoom_maps(photo, backbone):
    """Return list of (label, height map on the 1920 frame, valid mask) for one photo."""
    full = np.asarray(Image.open(photo).convert("RGB"))
    Hn, Wn = full.shape[:2]
    s = WORK / max(Hn, Wn)
    m = cv2.imread(f"results/appl/ko7_masks/{key_of(photo)}_geo.png", 0) > 0
    h1920, w1920 = m.shape
    out = []
    # full frame
    rgb = cv2.resize(full, (w1920, h1920), interpolation=cv2.INTER_AREA)
    fx = FX_NATIVE * s
    d = kd.depth(rgb, fx, key_of(photo), backbone, "full")
    Zr = float(np.median(d[ring_of(m, fx)]))
    out.append(("full", np.clip(H_CAM * (1 - d / Zr), 0, None), np.ones_like(m)))
    ys, xs = np.where(m)
    cy, cx = ys.mean() / s, xs.mean() / s
    ext = max(np.ptp(ys), np.ptp(xs)) / s
    for k in KS:
        half = max(k * ext / 2, 250)
        y0, y1 = int(max(0, cy - half)), int(min(Hn, cy + half))
        x0, x1 = int(max(0, cx - half)), int(min(Wn, cx + half))
        crop = full[y0:y1, x0:x1]
        r = 1064 / max(crop.shape[:2])
        crop = cv2.resize(crop, (round(crop.shape[1] * r), round(crop.shape[0] * r)), interpolation=cv2.INTER_AREA)
        fxz = FX_NATIVE * r
        mn = cv2.resize(m.astype(np.uint8), (Wn, Hn), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
        mn = cv2.resize(mn, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        ring = ring_of(mn, fxz)
        if ring.sum() < 50:
            continue
        dz = kd.depth(crop, fxz, key_of(photo), backbone, f"z{k:g}")
        hz = np.clip(H_CAM * (1 - dz / float(np.median(dz[ring]))), 0, None)
        # back to the 1920 frame
        big = np.full((h1920, w1920), np.nan, np.float32)
        a0, a1 = int(y0 * s), int(round(y1 * s))
        b0, b1 = int(x0 * s), int(round(x1 * s))
        big[a0:a1, b0:b1] = cv2.resize(hz, (b1 - b0, a1 - a0), interpolation=cv2.INTER_LINEAR)
        out.append((f"z{k:g}", big, np.isfinite(big)))
    return out, m, fx


def main():
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    rows = []
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        name = Path(p).stem
        t = truth[name]
        for b in BACKBONES:
            maps, m, fx = zoom_maps(p, b)
            h, w = m.shape
            stack = np.stack([np.where(v, hm, np.nan) for _, hm, v in maps])
            variants = {lab: hm for lab, hm, _ in maps}
            variants["median_all"] = np.nanmedian(stack, 0)
            variants["median_zooms"] = np.nanmedian(stack[1:], 0)
            for lab, hm in variants.items():
                hm = np.nan_to_num(hm, nan=0.0)
                res = measure(hm, m, fx, w / 2, h / 2)
                row = {"object": name, "backbone": b, "zoom": lab, "true_H_cm": t["hand_H_cm"],
                       "true_vol_L": t["hand_vol_L"], "true_L_cm": t["hand_L_cm"], "true_B_cm": t["hand_B_cm"], **res}
                row["H_err_pct"] = round(100 * (res["H_p95_cm"] - t["hand_H_cm"]) / t["hand_H_cm"], 1)
                row["vol_ratio"] = round(res["vol_L"] / t["hand_vol_L"], 3)
                rows.append(row)
        print(name, "done", flush=True)
    json.dump(rows, open(OUT / "ko7_zoom.json", "w"), indent=1)
    with open(OUT / "ko7_zoom.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["backbone"], r["zoom"])].append(r)
    res = []
    for k, rs in g.items():
        he = [abs(r["H_err_pct"]) for r in rs]
        vf = np.exp(np.median([abs(np.log(max(r["vol_ratio"], 1e-6))) for r in rs]))
        w2 = np.mean([0.5 <= r["vol_ratio"] <= 2 for r in rs]) * 100
        res.append((np.median(he), k, np.mean(he), vf, w2))
    res.sort()
    for med, k, mean, vf, w2 in res:
        print(f"{k[0]:13s} {k[1]:13s} medAbsH {med:5.1f}%  meanAbsH {mean:5.1f}%  volFold {vf:.2f}x  within2x {w2:.0f}%")


if __name__ == "__main__":
    main()
