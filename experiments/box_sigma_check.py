#!/usr/bin/env python3
"""Validate the depth-noise model on a surface that is physically flat.

src/height_debias.py corrects the clipping bias using a per-pixel sigma measured
by test-time augmentation. TTA measures how much the model's own prediction moves
under augmentation, which is a LOWER BOUND on its error: a model can be perfectly
repeatable and perfectly wrong. Before trusting the correction, the TTA sigma has
to be checked against a real error, and the known objects provide one.

A cardboard box top face is flat to about a millimetre and sits at a known height
above the board. So over that face:
    residual spread of the anchored height field  = the TRUE depth noise
    TTA spread                                    = what the correction assumes
and the ratio between them says how much the correction is under-reaching.

The box face is located geometrically, not by hand: take the height field inside
the verified object mask, keep the cells in the top decile of height, and require
them to form one connected region. No threshold is fitted to the answer.

Writes results/appl/box_sigma_check.json
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"
CACHE = Path("results/depth_cache")

import segmenters as sg                                       # noqa: E402
from height_debias import tta_depth_sigma                     # noqa: E402
from reconstruct_volume import get_metric3d_depth             # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402

TRUE_H_CM = {"S3-01": 20.9, "S3-02": 39.0}      # upright, corrected 2026-09-15


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    boxes = [r for r in inv if r["subject_id"] in TRUE_H_CM]
    rows = []
    for r in boxes:
        sid = r["subject_id"]
        rgb, fx, _ = load_photo(r["photo"])
        H = (r.get("camera_height_cm") or 100) / 100.0
        key = cache_key(r)
        depth = np.load(CACHE / f"{key}_m3d.npy").astype(np.float32)

        f = CACHE / f"{key}_m3dtta.npy"
        if f.exists() and np.load(f).shape == rgb.shape[:2]:
            sigma = np.load(f).astype(np.float32)
        else:
            _, sigma = tta_depth_sigma(rgb, fx, get_metric3d_depth)
            np.save(f, sigma.astype(np.float16))

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        obj = sg.segment(bgr, "support_contrast")[0]           # the verified object mask
        if obj.mean() < 1e-4:
            obj = sg.segment(bgr, "sam2")[0]
        bg = ~obj
        soil = float(np.median(depth[bg]))
        k = H / soil
        dc = depth * k
        hm = H - dc                                            # unclipped, on purpose

        # the top face: highest decile inside the object, largest connected part
        inside = obj & np.isfinite(hm)
        if inside.sum() < 500:
            print(f"  {sid}: object mask too small ({int(inside.sum())} px)"); continue
        thr = np.percentile(hm[inside], 90)
        face = inside & (hm >= thr)
        nlab, lab, stats_, _ = cv2.connectedComponentsWithStats(face.astype(np.uint8), 8)
        if nlab > 1:
            face = lab == (1 + int(np.argmax(stats_[1:, cv2.CC_STAT_AREA])))

        hf = hm[face] * 100                                    # cm
        true_h = TRUE_H_CM[sid]
        # residual spread about the face's own plane, which is the real noise
        sd_face = float(np.std(hf))
        tta_face = float(np.median(sigma[face]) * k * 100)
        # flat board around the object, where true height is 0
        ring = cv2.dilate(obj.astype(np.uint8), np.ones((81, 81), np.uint8)).astype(bool) & ~obj
        h_ring = hm[ring] * 100
        sd_ring = float(np.std(h_ring))
        tta_ring = float(np.median(sigma[ring]) * k * 100)

        row = dict(subject_id=sid, true_H_cm=true_h,
                   face_px=int(face.sum()),
                   face_median_h_cm=round(float(np.median(hf)), 2),
                   face_height_err_pct=round(100 * (float(np.median(hf)) - true_h) / true_h, 1),
                   face_sd_cm=round(sd_face, 3), face_tta_sigma_cm=round(tta_face, 3),
                   face_sd_over_tta=round(sd_face / max(tta_face, 1e-6), 2),
                   board_px=int(ring.sum()),
                   board_median_h_cm=round(float(np.median(h_ring)), 3),
                   board_sd_cm=round(sd_ring, 3), board_tta_sigma_cm=round(tta_ring, 3),
                   board_sd_over_tta=round(sd_ring / max(tta_ring, 1e-6), 2),
                   phantom_from_tta_cm=round(0.3989 * tta_ring, 3),
                   phantom_from_true_cm=round(0.3989 * sd_ring, 3))
        rows.append(row)
        print(f"\n{sid}  true height {true_h} cm")
        print(f"  top face : median {row['face_median_h_cm']:6.2f} cm "
              f"({row['face_height_err_pct']:+.1f}%), sd {sd_face:.2f} cm, "
              f"TTA sigma {tta_face:.2f} cm  -> true/TTA = {row['face_sd_over_tta']:.2f}x")
        print(f"  flat board: median {row['board_median_h_cm']:6.3f} cm (truth 0), "
              f"sd {sd_ring:.2f} cm, TTA sigma {tta_ring:.2f} cm "
              f"-> true/TTA = {row['board_sd_over_tta']:.2f}x")
        print(f"  phantom height on flat ground: {row['phantom_from_tta_cm']:.2f} cm "
              f"predicted from TTA, {row['phantom_from_true_cm']:.2f} cm from the real spread")

    json.dump(rows, open(OUT / "box_sigma_check.json", "w"), indent=1)
    print(f"\nwrote {OUT/'box_sigma_check.json'}")


if __name__ == "__main__":
    main()
