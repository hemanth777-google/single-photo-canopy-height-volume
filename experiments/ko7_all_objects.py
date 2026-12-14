#!/usr/bin/env python3
"""Merge every rigid object the project photographed into one table.

  eight 2026-09-23 objects (ko7_final.json), ruler truth, P21 selected on these
  three July S3 objects (ko7_old_objects.json), NOT used in any selection, so
      they are a held-out check of P21 to P25; LiDAR from object_dimension_check
  five October objects (Experiment 7, ko5_new_objects.json), also never used in
      any selection: three balls, a milk carton and a bottle, ruler truth

July orange (2026-10-05, Hemanth): no water displacement in the paper; it is the
same orange as Experiment 6, so its truth is the same spheroid pi/6 x 7.7^2 x 8.5
(0.2639 L, height 8.5 cm) instead of the 0.2579 L water volume.

Writes results/appl/ko7_all_objects.json and ko7_all_summary.json
Usage: venv/bin/python experiments/ko7_all_objects.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
A = ROOT / "results" / "appl"
ORANGE = {"true_L_cm": 7.7, "true_B_cm": 7.7, "true_H_cm": 8.5,
          "true_vol_L": round(3.141592653589793 / 6 * 7.7 * 7.7 * 8.5 / 1000, 4)}
PIDS = ["P21", "P22", "P23", "P24", "P25", "P18", "LiDAR"]


def main():
    rows = []
    truth = {r["object"]: r for r in json.load(open(A / "ko7_truth.json"))}
    for r in json.load(open(A / "ko7_final.json")):
        t = truth[r["object"]]
        rows.append({"object": r["object"], "set": "Sep 23 (selection)", "pid": r["pid"],
                     "true_H_cm": t["hand_H_cm"], "true_L_cm": t["hand_L_cm"], "true_B_cm": t["hand_B_cm"],
                     "true_vol_L": t["hand_vol_L"], "H_p95_cm": r["H_p95_cm"], "L_cm": r["L_cm"],
                     "B_cm": r["B_cm"], "vol_L": r["vol_L"], "vol_ratio": r["vol_ratio"],
                     "H_err_pct": r["H_err_pct"]})
    for r in json.load(open(A / "ko7_old_objects.json")):
        rows.append({"object": r["object"], "set": "July (held out)", "pid": r["pid"],
                     "true_H_cm": r.get("true_H_cm"), "true_L_cm": r.get("true_L_cm"), "true_B_cm": r.get("true_B_cm"),
                     "true_vol_L": r["true_vol_L"], "H_p95_cm": r.get("H_p95_cm"), "L_cm": r.get("L_cm"),
                     "B_cm": r.get("B_cm"), "vol_L": r["vol_L"], "vol_ratio": r["vol_ratio"],
                     "H_err_pct": r.get("H_err_pct")})
    for r in rows:
        if r["object"] == "Orange (July)":
            r.update(ORANGE)
            r["vol_ratio"] = round(r["vol_L"] / r["true_vol_L"], 3)
            if r.get("H_p95_cm") is not None:
                r["H_err_pct"] = round(100 * (r["H_p95_cm"] - r["true_H_cm"]) / r["true_H_cm"], 1)
    for r in json.load(open(A / "ko5_new_objects.json"))["rows"]:
        if r["pid"] in PIDS:
            rows.append({k: r.get(k) for k in ("object", "set", "pid", "true_H_cm", "true_L_cm", "true_B_cm",
                                                "true_vol_L", "H_p95_cm", "L_cm", "B_cm", "vol_L", "vol_ratio",
                                                "H_err_pct")})
    names = {"S3-02": "Large box (July)", "S3-01": "Small box (July, ultrawide)"}
    for r in json.load(open(A / "object_dimension_check.json")):
        if r["subject_id"] in names and r.get("scan_heightfield_L"):
            rows.append({"object": names[r["subject_id"]], "set": "July (held out)", "pid": "LiDAR",
                         "true_H_cm": r["hand_H_cm"], "true_L_cm": r["hand_L_cm"], "true_B_cm": r["hand_B_cm"],
                         "true_vol_L": r["hand_vol_L"], "H_p95_cm": r["scan_H_p95_cm"], "L_cm": r["scan_L_cm"],
                         "B_cm": r["scan_B_cm"], "vol_L": r["scan_heightfield_L"],
                         "vol_ratio": round(r["scan_heightfield_L"] / r["hand_vol_L"], 3),
                         "H_err_pct": round(100 * (r["scan_H_p95_cm"] - r["hand_H_cm"]) / r["hand_H_cm"], 1)})
    json.dump(rows, open(A / "ko7_all_objects.json", "w"), indent=1)

    summ = []
    for scope in ("all", "Sep 23 (selection)", "July (held out)", "Experiment 7"):
        for pid in PIDS:
            rs = [r for r in rows if r["pid"] == pid and (scope == "all" or r["set"] == scope)]
            if not rs:
                continue
            hs = [abs(r["H_err_pct"]) for r in rs if r.get("H_err_pct") is not None]
            s = {"scope": scope, "pid": pid, "n_vol": len(rs), "n_H": len(hs),
                 "median_abs_H_err_pct": round(float(np.median(hs)), 1) if hs else None,
                 "H_within_25pct": sum(h <= 25 for h in hs),
                 "vol_median_fold": round(float(np.exp(np.median([abs(np.log(r["vol_ratio"])) for r in rs]))), 3),
                 "vol_within_2x": sum(0.5 <= r["vol_ratio"] <= 2 for r in rs),
                 "vol_within_25pct": sum(0.75 <= r["vol_ratio"] <= 1.25 for r in rs)}
            summ.append(s)
            print(s)
    json.dump(summ, open(A / "ko7_all_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
