#!/usr/bin/env python3
"""Step 7 of the 2026-09-23 known-object study: leave-one-object-out relief calibration.

Monocular networks rank object heights well but compress them (a 48.7 cm box
reads ~29 cm). This is the relief-compression the pre-specified SSRC plan
(results/innovation/PREREG_SSRC.md) targets. Here it is tested on rigid objects
with exact truth, leave-one-object-out:

  fit   ln h_true = ln a + b ln h_pred  on the p95 heights of the OTHER 7 objects
  apply h' = a h^b to every pixel of the held-out object's height map (h > 1 cm),
        then re-measure with the same operator (ground coordinates recomputed
        from the new heights, so the footprint shrinks consistently)

Configurations: the two leaders of ko7_zoom (m3d_large at zoom 6, zoedepth at
zoom 3), plus the as-built project default (m3d_small, full frame) for contrast.

Writes results/appl/ko7_relief_cal.{json,csv}
Usage: venv/bin/python experiments/ko7_relief_cal.py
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
CFGS = [("m3d_large", "z6"), ("zoedepth", "z3"), ("m3d_small", "full")]


def main():
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    photos = sorted(glob.glob("7 Files/photos_jpg/*.jpg"))
    rows = []
    for b, z in CFGS:
        maps = {}
        for p in photos:
            ms, m, fx = zoom_maps(p, b)
            hm = dict((lab, h) for lab, h, _ in ms)[z]
            maps[Path(p).stem] = (np.nan_to_num(hm, nan=0.0), m, fx)
        raw = {o: measure(h, m, fx, m.shape[1] / 2, m.shape[0] / 2) for o, (h, m, fx) in maps.items()}
        for o, (h, m, fx) in maps.items():
            others = [k for k in maps if k != o]
            x = np.log([raw[k]["H_p95_cm"] for k in others])
            y = np.log([truth[k]["hand_H_cm"] for k in others])
            bb, la = np.polyfit(x, y, 1)
            a = float(np.exp(la))
            hc = h * 100.0                                   # cm
            hc = np.where(hc > 1.0, a * np.power(np.clip(hc, 1e-6, None), bb), hc) / 100.0
            hc = np.clip(hc, 0, 0.95)                        # stay below the lens
            res = measure(hc, m, fx, m.shape[1] / 2, m.shape[0] / 2)
            t = truth[o]
            for tag, rr in (("raw", raw[o]), ("calibrated", res)):
                rows.append({"object": o, "backbone": b, "zoom": z, "variant": tag,
                             "cal_a": round(a, 4) if tag == "calibrated" else None,
                             "cal_b": round(float(bb), 4) if tag == "calibrated" else None,
                             "true_H_cm": t["hand_H_cm"], "true_L_cm": t["hand_L_cm"], "true_B_cm": t["hand_B_cm"],
                             "true_vol_L": t["hand_vol_L"], **rr,
                             "H_err_pct": round(100 * (rr["H_p95_cm"] - t["hand_H_cm"]) / t["hand_H_cm"], 1),
                             "L_err_pct": round(100 * (rr["L_cm"] - t["hand_L_cm"]) / t["hand_L_cm"], 1),
                             "B_err_pct": round(100 * (rr["B_cm"] - t["hand_B_cm"]) / t["hand_B_cm"], 1),
                             "vol_ratio": round(rr["vol_L"] / t["hand_vol_L"], 3)})
    json.dump(rows, open(OUT / "ko7_relief_cal.json", "w"), indent=1)
    with open(OUT / "ko7_relief_cal.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for b, z in CFGS:
        for v in ("raw", "calibrated"):
            rs = [r for r in rows if r["backbone"] == b and r["zoom"] == z and r["variant"] == v]
            he = np.median([abs(r["H_err_pct"]) for r in rs])
            vf = np.exp(np.median([abs(np.log(r["vol_ratio"])) for r in rs]))
            w2 = np.mean([0.5 <= r["vol_ratio"] <= 2 for r in rs]) * 100
            le = np.median([abs(r["L_err_pct"]) for r in rs])
            print(f"{b:10s} {z:5s} {v:11s} medAbsH {he:5.1f}%  medAbsL {le:5.1f}%  volFold {vf:.2f}x  within2x {w2:.0f}%")
            if v == "calibrated":
                for r in rs:
                    print(f"      {r['object'][:22]:23s} H {r['H_p95_cm']:5.1f}/{r['true_H_cm']:5.1f}  L {r['L_cm']:5.1f}/{r['true_L_cm']:5.1f}  B {r['B_cm']:5.1f}/{r['true_B_cm']:5.1f}  V x{r['vol_ratio']}  (a={r['cal_a']}, b={r['cal_b']})")


if __name__ == "__main__":
    main()
