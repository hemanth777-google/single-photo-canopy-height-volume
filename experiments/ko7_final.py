#!/usr/bin/env python3
"""Step 8 of the 2026-09-23 known-object study: the final top-5 table.

Five known-object pipelines (P21 to P25, continuing the registry numbering), all
with the verified class-agnostic object mask (ko7_masks.py), the floor-ring
median anchor (h = H (1 - Z / Z_ring), H = 1.00 m) and the perspective-corrected
top-surface operator (ko7_heights.measure), chosen on the eight objects from the
grids in ko7_heights / ko7_zoom / ko7_relief_cal:

  P21  Metric3D v2 ViT-Large, object crop 6 x its extent
  P22  ZoeDepth,               object crop 3 x its extent
  P23  Depth Anything V2 metric outdoor, full frame
  P24  Depth Anything V2 metric indoor,  object crop 3 x its extent
  P25  Metric3D v2 ViT-Small, full frame, + leave-one-object-out relief
       calibration (power law on height, fitted on the other seven objects)

plus P18 (the field paper's pipeline, as registered: Metric3D ViT-Small, median
anchor, matched operator) run with the same object mask, as the baseline, and the
LiDAR scan (ko7_truth.py object-scan operator) as a second instrument.

⚠️ The five were SELECTED on these same eight objects out of about 40 settings,
so their scores are optimistic. Leave-one-object-out selection (select on seven,
score the eighth) gives volume fold 1.38 and 7 of 8 within 2 times; that number
is reported next to the selected ones.

Writes results/appl/ko7_final.{json,csv}
Usage: venv/bin/python experiments/ko7_final.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from ko7_heights import measure          # noqa: E402
from ko7_zoom import zoom_maps            # noqa: E402

OUT = ROOT / "results" / "appl"
PIPES = [("P21", "M3DL-CROP6-RING", "m3d_large", "z6", False),
         ("P22", "ZOE-CROP3-RING", "zoedepth", "z3", False),
         ("P23", "DAV2O-FULL-RING", "dav2_outdoor", "full", False),
         ("P24", "DAV2I-CROP3-RING", "dav2_indoor", "z3", False),
         ("P25", "M3DS-FULL-RING-RELIEFCAL", "m3d_small", "full", True)]


def errs(row, t):
    row["H_err_pct"] = round(100 * (row["H_p95_cm"] - t["hand_H_cm"]) / t["hand_H_cm"], 1)
    row["L_err_pct"] = round(100 * (row["L_cm"] - t["hand_L_cm"]) / t["hand_L_cm"], 1)
    row["B_err_pct"] = round(100 * (row["B_cm"] - t["hand_B_cm"]) / t["hand_B_cm"], 1)
    row["vol_ratio"] = round(row["vol_L"] / t["hand_vol_L"], 3)
    return row


def main():
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    photos = sorted(glob.glob("7 Files/photos_jpg/*.jpg"))
    rows = []
    for pid, name, b, z, cal in PIPES:
        maps = {}
        for p in photos:
            ms, m, fx = zoom_maps(p, b)
            maps[Path(p).stem] = (np.nan_to_num(dict((k, h) for k, h, _ in ms)[z], nan=0.0), m, fx)
        raw = {o: measure(h, m, fx, m.shape[1] / 2, m.shape[0] / 2) for o, (h, m, fx) in maps.items()}
        for o, (h, m, fx) in maps.items():
            res = raw[o]
            if cal:
                others = [k for k in maps if k != o]
                bb, la = np.polyfit(np.log([raw[k]["H_p95_cm"] for k in others]),
                                    np.log([truth[k]["hand_H_cm"] for k in others]), 1)
                hc = h * 100.0
                hc = np.where(hc > 1.0, np.exp(la) * np.power(np.clip(hc, 1e-6, None), bb), hc) / 100.0
                res = measure(np.clip(hc, 0, 0.95), m, fx, m.shape[1] / 2, m.shape[0] / 2)
            rows.append(errs({"object": o, "pid": pid, "pipeline": name, **res}, truth[o]))
    # P18 baseline, same object mask, from ko7_pipelines
    for r in json.load(open(OUT / "ko7_pipelines.json")):
        if r["pid"] == "P18" and r["mode"] == "geo":
            t = truth[r["object"]]
            rows.append(errs({"object": r["object"], "pid": "P18", "pipeline": "M3D-EXGR-MED-MATCHED (object mask)",
                              "H_p95_cm": r["H_p95_cm"], "L_cm": r["L_cm"], "B_cm": r["B_cm"],
                              "vol_L": r["vol_L"]}, t))
    # LiDAR scan as an instrument
    for o, t in truth.items():
        if t.get("scan_heightfield_L"):
            rows.append(errs({"object": o, "pid": "LiDAR", "pipeline": "iPhone LiDAR scan, object-scan operator",
                              "H_p95_cm": t["scan_H_p95_cm"], "L_cm": t["scan_L_cm"], "B_cm": t["scan_B_cm"],
                              "vol_L": t["scan_heightfield_L"]}, t))
    json.dump(rows, open(OUT / "ko7_final.json", "w"), indent=1)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(OUT / "ko7_final.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    summ = []
    for pid in [p[0] for p in PIPES] + ["P18", "LiDAR"]:
        rs = [r for r in rows if r["pid"] == pid]
        s = {"pid": pid, "pipeline": rs[0]["pipeline"], "n": len(rs),
             "median_abs_H_err_pct": round(float(np.median([abs(r["H_err_pct"]) for r in rs])), 1),
             "median_abs_L_err_pct": round(float(np.median([abs(r["L_err_pct"]) for r in rs])), 1),
             "median_abs_B_err_pct": round(float(np.median([abs(r["B_err_pct"]) for r in rs])), 1),
             "vol_median_fold": round(float(np.exp(np.median([abs(np.log(r["vol_ratio"])) for r in rs]))), 3),
             "vol_within_2x": sum(0.5 <= r["vol_ratio"] <= 2 for r in rs),
             "vol_within_25pct": sum(0.75 <= r["vol_ratio"] <= 1.25 for r in rs),
             "H_within_25pct": sum(abs(r["H_err_pct"]) <= 25 for r in rs)}
        summ.append(s)
        print(s)
    json.dump(summ, open(OUT / "ko7_final_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
