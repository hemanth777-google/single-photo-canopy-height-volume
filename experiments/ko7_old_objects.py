#!/usr/bin/env python3
"""Step 10 of the known-object study: P21 to P25 on the three July objects (session S3).

So the object comparison covers every rigid object the project photographed, not
only the eight of 2026-09-23. S3 = large box (39 x 27.5 x 21.5 cm, stood on end,
height 39), small box (20.9 x 13.5 x 11.5, height 20.9, shot on the UNCALIBRATED
2.22 mm ultrawide, fx from the 35 mm equivalent) and an orange with a water-
displacement volume of 257.9 cm3 and no ruler sizes. All three sit on a dark lab
table, not bare concrete.

Mask: the by-eye-verified hue mask of known_object_validation.reference_mask
(checked 2026-09-13). Pipelines exactly as ko7_final: object crop at native
resolution, floor-ring median anchor, perspective-corrected grid operator. P25's
relief calibration is fitted on all eight 09-23 objects (independent of S3).

Writes results/appl/ko7_old_objects.json
Usage: venv/bin/python experiments/ko7_old_objects.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import ko_depth as kd                                          # noqa: E402
from known_object_validation import photo_and_fx, reference_mask, upright_dims  # noqa: E402
from ko7_heights import H_CAM, measure, ring_of                # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "results" / "appl"
PIPES = [("P21", "m3d_large", 6.0), ("P22", "zoedepth", 3.0), ("P23", "dav2_outdoor", None),
         ("P24", "dav2_indoor", 3.0), ("P25", "m3d_small", None)]
SUBJ = [("S3-02", "Large box (July)", "Fixed Height Images/new dataset/Largebox_39cmx27.5cmx21.5cm.jpeg", 23.0588),
        ("S3-01", "Small box (July, ultrawide)", "Fixed Height Images/new dataset/smallbox_20.9cmx13.5cmx11.5cm.jpeg", 3.2447),
        ("S3-03", "Orange (July)", "Fixed Height Images/new dataset/orange_8.72 OZ.jpeg", 0.2579)]


def height_map(photo, key, backbone, k):
    rgb, fx, lens = photo_and_fx(photo)                    # 1920 working frame + its fx
    m = reference_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    h1920, w1920 = m.shape
    if k is None:
        d = kd.depth(rgb, fx, key, backbone, "full")
        Zr = float(np.median(d[ring_of(m, fx)]))
        return np.clip(H_CAM * (1 - d / Zr), 0, None), m, fx, lens
    full = np.asarray(ImageOps.exif_transpose(Image.open(photo)).convert("RGB"))
    Hn, Wn = full.shape[:2]
    s = w1920 / Wn
    fxn = fx / s
    ys, xs = np.where(m)
    cy, cx = ys.mean() / s, xs.mean() / s
    half = max(k * max(np.ptp(ys), np.ptp(xs)) / s / 2, 250)
    y0, y1 = int(max(0, cy - half)), int(min(Hn, cy + half))
    x0, x1 = int(max(0, cx - half)), int(min(Wn, cx + half))
    crop = full[y0:y1, x0:x1]
    r = 1064 / max(crop.shape[:2])
    crop = cv2.resize(crop, (round(crop.shape[1] * r), round(crop.shape[0] * r)), interpolation=cv2.INTER_AREA)
    fxz = fxn * r
    mn = cv2.resize(m.astype(np.uint8), (Wn, Hn), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
    mn = cv2.resize(mn, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    # ring width is defined in 1920-frame pixels; convert through the zoom
    ring = ring_of(mn, fxz * (1384.2 / fx))
    dz = kd.depth(crop, fxz, key, backbone, f"z{k:g}")
    hz = np.clip(H_CAM * (1 - dz / float(np.median(dz[ring]))), 0, None)
    big = np.zeros((h1920, w1920), np.float32)
    a0, a1, b0, b1 = int(y0 * s), int(round(y1 * s)), int(x0 * s), int(round(x1 * s))
    big[a0:a1, b0:b1] = cv2.resize(hz, (b1 - b0, a1 - a0), interpolation=cv2.INTER_LINEAR)
    return big, m, fx, lens


def main():
    new = {r["object"]: r for r in json.load(open(OUT / "ko7_final.json")) if r["pid"] == "P25"}
    truth_new = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    # P25 calibration fitted on the raw M3D-S full-frame heights of all eight 09-23 objects
    raw25 = {r["object"]: r for r in json.load(open(OUT / "ko7_relief_cal.json"))
             if r["backbone"] == "m3d_small" and r["variant"] == "raw"}
    bb, la = np.polyfit(np.log([raw25[o]["H_p95_cm"] for o in raw25]),
                        np.log([truth_new[o]["hand_H_cm"] for o in raw25]), 1)
    rows = []
    for sid, name, photo, true_L in SUBJ:
        L, B, Ht = upright_dims(photo)
        for pid, b, k in PIPES:
            h, m, fx, lens = height_map(photo, f"ko7old_{sid}", b, k)
            if pid == "P25":
                hc = h * 100.0
                h = np.clip(np.where(hc > 1.0, np.exp(la) * np.power(np.clip(hc, 1e-6, None), bb), hc) / 100.0, 0, 0.95)
            res = measure(h, m, fx, m.shape[1] / 2, m.shape[0] / 2)
            row = {"subject_id": sid, "object": name, "pid": pid, "lens": lens, "true_L_cm": L, "true_B_cm": B,
                   "true_H_cm": Ht, "true_vol_L": true_L, **res, "vol_ratio": round(res["vol_L"] / true_L, 3)}
            if Ht:
                row["H_err_pct"] = round(100 * (res["H_p95_cm"] - Ht) / Ht, 1)
            rows.append(row)
            print(f"{sid} {pid} H {res['H_p95_cm']:5.1f}/{Ht}  V {res['vol_L']:.3f}/{true_L:.3f} x{row['vol_ratio']}  {lens[:24]}",
                  flush=True)
    # P18 on the same verified mask, from the stored known-object run
    for r in json.load(open(OUT / "known_object_validation.json")):
        if r["pid"] == "P18" and r["mode"] == "reference_mask":
            rows.append({"subject_id": r["subject_id"], "object": dict((s[0], s[1]) for s in SUBJ)[r["subject_id"]],
                         "pid": "P18", "lens": r["lens"], "true_L_cm": r.get("true_L_cm"), "true_B_cm": r.get("true_B_cm"),
                         "true_H_cm": r.get("true_H_cm"), "true_vol_L": r["true_vol_L"], "H_p95_cm": r.get("H_p95_cm"),
                         "L_cm": r.get("L_cm"), "B_cm": r.get("B_cm"), "vol_L": r["vol_L"],
                         "vol_ratio": round(r["vol_L"] / r["true_vol_L"], 3),
                         **({"H_err_pct": round(100 * (r["H_p95_cm"] - r["true_H_cm"]) / r["true_H_cm"], 1)}
                            if r.get("true_H_cm") else {})})
    json.dump(rows, open(OUT / "ko7_old_objects.json", "w"), indent=1)
    print("wrote results/appl/ko7_old_objects.json")


if __name__ == "__main__":
    main()
