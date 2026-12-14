#!/usr/bin/env python3
"""Step 2 of the 2026-09-23 known-object study: hand truth and LiDAR scan sizes.

Hand sizes were measured with a scale by Hemanth on 2026-09-23 (all cm). For every
object the stated HEIGHT is the vertical side as it stood on the floor; this was
checked against the photo top faces (slim box 41.5 x 8 face up, Raspberry 15.4 x
5.8, Ansell 11.9 x 9.2, white box 7.1 x 7.2, large box 40.5 x 24.5, both
cylinders read as discs). Truth volume: box L x B x H; cylinder pi r^2 H; orange a
spheroid, 4/3 pi (W/2)^2 (H/2).

The scan side CANNOT use the frozen plant scanner isolation: these are object-mode
scans (info.json captureMode 2) that keep almost no floor, so its RANSAC ground
lands on a box face (it read the slim box 19 cm tall against 34). Object-scan
operator used instead, Y is up in the ARKit frame:
  ground   the plane through the lowest 2 percent of vertices (robust least squares
           y = a x + b z + c, points within 1.5 cm kept), so a slightly tilted floor
           patch is handled
  object   vertices more than 1.5 cm above that plane, rasterised to a 1 cm grid on
           the ground (tallest point per cell), 3 x 3 closing, largest blob
  sizes    height = 99th percentile of the cell tops; length and breadth = the
           minimum-area rectangle of the cells above half the height, plus one cell
  volume   sum of cell tops x 1 cm^2: the same top-surface height field the photo
           pipelines measure, so a box or cylinder should read its solid volume
The orange has no scan.

Writes results/appl/ko7_truth.{json,csv}
Usage: venv/bin/python experiments/ko7_truth.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import cv2                                         # noqa: E402
import numpy as np                                 # noqa: E402
from scipy import ndimage                          # noqa: E402

CELL = 0.01          # 1 cm grid, same cell as the plant reference

OUT = ROOT / "results" / "appl"
D = Path("7 Files")

# name, shape, L, B (cm; diameter twice for cylinders), H (vertical)
OBJECTS = [
    ("Cardboard Box slim",          "box",      41.5, 8.0,  34.0),
    ("Large Cardboard Box",         "box",      40.5, 24.5, 48.7),
    ("cardboard box Ansell",        "box",      11.9, 9.2,  28.0),
    ("Raspberry Kit cardboard box", "box",      15.4, 5.8,  24.4),
    ("White cardboard box mid",     "box",      7.2,  7.1,  17.5),
    ("Cylindrical Paint tin",       "cylinder", 10.9, 10.9, 12.7),
    ("White Spray Cylindrical",     "cylinder", 6.2,  6.2,  20.0),
    ("Orange",                      "spheroid", 7.7,  7.7,  8.5),
]


def true_volume(shape, L, B, H):
    if shape == "box":
        return L * B * H
    if shape == "cylinder":
        return math.pi * (L / 2) ** 2 * H
    return 4.0 / 3.0 * math.pi * (L / 2) * (B / 2) * (H / 2)


def true_top_area(shape, L, B):
    return L * B if shape == "box" else math.pi * (L / 2) * (B / 2)


def scan_object(v):
    y = v[:, 1]
    low = v[y <= np.percentile(y, 2)]
    A = np.c_[low[:, 0], low[:, 2], np.ones(len(low))]
    coef = np.linalg.lstsq(A, low[:, 1], rcond=None)[0]
    for _ in range(5):                                   # trim outliers, refit
        r = low[:, 1] - A @ coef
        k = np.abs(r) < 0.015
        if k.sum() < 10:
            break
        coef = np.linalg.lstsq(A[k], low[k, 1], rcond=None)[0]
    h = y - (coef[0] * v[:, 0] + coef[1] * v[:, 2] + coef[2])
    obj = h > 0.015
    if obj.sum() < 50:
        return None
    x, z, hh = v[obj, 0], v[obj, 2], h[obj]
    lo = np.array([x.min(), z.min()])
    ix = ((x - lo[0]) / CELL).astype(int)
    iz = ((z - lo[1]) / CELL).astype(int)
    nx, nz = ix.max() + 1, iz.max() + 1
    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, hh)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    closed = ndimage.binary_closing(occ, np.ones((3, 3)))
    lab, n = ndimage.label(closed)
    keep = lab == (1 + int(np.argmax(ndimage.sum(closed, lab, range(1, n + 1)))))
    # cells filled only by the closing take the mean of their occupied neighbours
    fill = ndimage.generic_filter(np.where(occ, top, np.nan), np.nanmean, size=3, mode="constant",
                                  cval=np.nan)
    tops = np.where(occ, top, fill)[keep]
    tops = np.clip(np.nan_to_num(tops, nan=0.0), 0, None)
    H99 = float(np.percentile(tops, 99))
    cx, cz = np.nonzero(keep & (np.where(occ, top, 0) > 0.5 * H99))
    pts = (np.c_[cx, cz].astype(np.float32) + 0.5) * CELL * 100
    (_, _), (a, b), _ = cv2.minAreaRect(pts)
    tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    return {"scan_L_cm": round(max(a, b) + 1.0, 1), "scan_B_cm": round(min(a, b) + 1.0, 1),
            "scan_H_p95_cm": round(H99 * 100, 1), "scan_H_max_cm": round(float(tops.max()) * 100, 1),
            "scan_footprint_cm2": int(keep.sum()),
            "scan_heightfield_L": round(float(tops.sum()) * CELL ** 2 * 1000, 3),
            "ground_tilt_deg": round(tilt, 2)}


def main():
    rows = []
    for name, shape, L, B, H in OBJECTS:
        v = true_volume(shape, L, B, H)
        row = {"object": name, "shape": shape, "hand_L_cm": L, "hand_B_cm": B, "hand_H_cm": H,
               "hand_vol_cm3": round(v, 1), "hand_vol_L": round(v / 1000, 4),
               "hand_top_area_cm2": round(true_top_area(shape, L, B), 1),
               "photo": str(D / "photos_jpg" / f"{name}.jpg")}
        sd = D / name
        if sd.is_dir():
            f = sd / "export_refined.obj"
            mesh = trimesh.load(f if f.exists() else sd / "export.obj", force="mesh")
            row["scan_dir"] = str(sd)
            iso = scan_object(mesh.vertices)
            if iso is not None:
                row.update(iso)
                for k, s in (("L", "scan_L_cm"), ("B", "scan_B_cm"), ("H", "scan_H_p95_cm")):
                    row[f"scan_vs_hand_{k}_pct"] = round(100 * (row[s] - row[f"hand_{k}_cm"])
                                                         / row[f"hand_{k}_cm"], 1)
                row["scan_vs_hand_vol_ratio"] = round(row["scan_heightfield_L"] / row["hand_vol_L"], 3)
            else:
                row["scan_note"] = "isolation failed"
        rows.append(row)
        print({k: row.get(k) for k in ("object", "hand_vol_L", "scan_heightfield_L", "scan_L_cm",
                                       "scan_B_cm", "scan_H_p95_cm", "scan_vs_hand_vol_ratio",
                                       "scan_note")}, flush=True)
    json.dump(rows, open(OUT / "ko7_truth.json", "w"), indent=1)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(OUT / "ko7_truth.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print("wrote results/appl/ko7_truth.{json,csv}")


if __name__ == "__main__":
    main()
