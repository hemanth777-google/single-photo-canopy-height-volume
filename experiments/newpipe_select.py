#!/usr/bin/env python3
"""Pick the best new single-image pipeline among the open-weight candidates (2026-10-12).

Candidates = every backbone of newpipe_gpu_backbones.py (plus MoGe-2 with its own focal, the 10-11 run) through
newpipe_geometry.py, each in two scale modes:
  own   the backbone's own metric scale (camera height read from the photo, like N8)
  cam   point map rescaled so the camera-to-ground distance equals the nominal camera height (like N9)
All are scored by newpipe_score.main (same masks, split seed 2026, constants fitted on training).

Selection rule (fixed before any candidate was scored): the lowest mean TRAINING MdAPE over six cells:
volume objects, crops, weeds and calibrated height objects, crops, weeds. Testing numbers are reported only
for the winner and the 10-11 P9, never used to choose.

Writes results/appl/newpipe/select.json
Usage: venv/bin/python experiments/newpipe_select.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import newpipe_score as ns                                               # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"
NAMES = {"moge": "MoGe-2, own focal", "mogek": "MoGe-2, given focal", "dpro": "Depth Pro, own focal",
         "dprok": "Depth Pro, given focal", "dav2": "Depth Anything V2 Metric Outdoor Large, given focal",
         # 2026-10-12 (later): added with the same rule, before any of them was scored
         "da3n": "Depth Anything 3 Nested Giant-Large, own focal", "da3nk": "Depth Anything 3 Nested Giant-Large, given focal",
         "da3m": "Depth Anything 3 Metric Large, given focal", "uni": "UniDepth V2 ViT-L, own camera",
         "unik": "UniDepth V2 ViT-L, given camera",
         # 2026-10-13 (Hemanth: MoGe-3, MetricAnything): added with the same rule, before any of them was scored;
         # the 10-12 result is kept as select_1012.json / scores_candidates_1012.json
         "moge3l": "MoGe-3 ViT-L, own focal", "moge3lk": "MoGe-3 ViT-L, given focal",
         "moge3g": "MoGe-3 ViT-G, own focal", "moge3gk": "MoGe-3 ViT-G, given focal",
         "map": "MetricAnything point map, own focal", "mapk": "MetricAnything point map, given focal",
         "madk": "MetricAnything depth map, given focal"}
CELLS = [("volume", "objects"), ("volume", "crops"), ("volume", "weeds"),
         ("height_cal", "objects"), ("height_cal", "crops"), ("height_cal", "weeds")]


def main():
    base = {r["id"]: dict(r) for r in json.load(open(NP / "geometry.json"))}
    pids, labels = [], {}
    for key in NAMES:
        f = NP / ("geometry.json" if key == "moge" else f"geometry_{key}.json")
        if not f.exists():
            print("missing", f.name)
            continue
        for r in json.load(open(f)):
            for mode, src in (("own", "N8"), ("cam", "N9")):
                pid = f"{key}_{mode}"
                for k in ("vol_L", "H_p95_cm", "H_max_cm"):
                    base[r["id"]][f"{pid}_{k}"] = r[f"{src}_{k}"]
                base[r["id"]][f"{key}_H_est_m"] = r["H_est_m"]
        for mode in ("own", "cam"):
            pids.append(f"{key}_{mode}")
            labels[f"{key}_{mode}"] = f"{key}_{mode}"
    res = ns.main(geo=base, pids=pids, labels=labels, out=NP / "scores_candidates.json")
    rows = []
    for pid in pids:
        tr = res["training_new"][pid]
        cells = [tr[a][b] for a, b in CELLS]
        rows.append({"pid": pid, "backbone": NAMES[pid.rsplit("_", 1)[0]], "scale": pid.rsplit("_", 1)[1],
                     "train_cells": cells, "train_mean": float(np.mean(cells)),
                     "test": res["testing"][pid], "all": res["all_new"][pid]})
    rows.sort(key=lambda r: r["train_mean"])
    print("\nTRAINING mean MdAPE over 6 cells (vol obj/crop/weed, H cal obj/crop/weed):")
    for r in rows:
        print(f"  {r['pid']:10s} {r['train_mean']:8.1f}   " + " ".join(f"{c:7.1f}" for c in r["train_cells"]))
    best = rows[0]
    print("\nWINNER", best["pid"], "-", best["backbone"], best["scale"])
    for pid in (best["pid"], "moge_cam"):
        t = res["testing"][pid]
        print(f"  TESTING {pid:10s} vol " + " ".join(f"{t['volume'][k]:.1f}" for k in ("objects", "crops", "weeds", "indoor"))
              + " | H cal " + " ".join(f"{t['height_cal'][k]:.1f}" for k in ("objects", "crops", "weeds")))
    cam = {}
    for key in NAMES:
        hk = f"{key}_H_est_m"
        v = [100 * (base[i][hk] - base[i]["H_nom_m"]) / base[i]["H_nom_m"] for i in base if hk in base[i]]
        if v:
            cam[key] = {"median_abs_pct": float(np.median(np.abs(v))), "median_signed_pct": float(np.median(v))}
    print("camera height read from photo:", {k: round(v["median_signed_pct"], 1) for k, v in cam.items()})
    json.dump({"rule": "lowest mean training MdAPE over vol obj/crop/weed + calibrated H obj/crop/weed",
               "ranking": rows, "winner": best["pid"], "camera_height": cam}, open(NP / "select.json", "w"), indent=1)


if __name__ == "__main__":
    main()
