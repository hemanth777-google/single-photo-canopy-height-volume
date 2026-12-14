#!/usr/bin/env python3
"""Score the scan-supervised relief refiner on the photos with the paper protocol (2026-10-23).
Trains on TRAINING subjects' scan frames only. Modes: context (10-20 absolute model), relative (10-23 scale-free).
Writes results/appl/newpipe/relief_refiner_scores.json with per-plant heights and the summary scores.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import relief_lab as L, relief_refiner as R
tr = {p["subject_id"] for p in L.PAPER["plants"] if p["split"] == "training"}
base = L.geometry(None)
out = {"P8": {"score": L.score(base)}}
L.show("P8", out["P8"]["score"])
B = {r["id"]: r for r in base}
for mode in ("context", "relative"):
    m = R.train(tr, mode)
    rows = L.geometry(R.photo_relief_fn(m))
    s = L.score(rows)
    L.show(f"refiner {mode}", s)
    out[mode] = {"score": s, "plants": [{"name": r["name"], "H_P8": B[r["id"]]["N9_H_p95_cm"], "H": r["N9_H_p95_cm"],
                                          "V_P8": B[r["id"]]["N9_vol_L"], "V": r["N9_vol_L"]}
                                         for r in rows if r["kind"] == "plant"]}
json.dump(out, open(ROOT / "results/appl/newpipe/relief_refiner_scores.json", "w"), indent=1)
for p in out["relative"]["plants"]:
    print(f"{p['name']:8s} H {p['H_P8'] or 0:5.1f} -> {p['H'] or 0:5.1f}   V {p['V_P8']:7.2f} -> {p['V']:7.2f}")
