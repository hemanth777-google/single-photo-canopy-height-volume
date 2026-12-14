#!/usr/bin/env python3
"""Score SAM 3 / SAM 3D / TRELLIS.2 / Hunyuan3D 2.1 pipelines like P1 to P8 (2026-10-17).

Versions (all on the SAM 3 plant mask and the P8 point map scale; same split, constants fitted on training):
  P8s        P8 geometry (MoGe-2, given focal, camera height) with the SAM 3 mask   (newpipe_mask_score.py)
  sam3d_raw  SAM 3D closed shape at SAM 3D's own predicted placement in the P8 point map
  sam3d_magc SAM 3D shape after metric-anchored generative completion (newpipe_anchor.py)
  hy3d_magc, trellis2_magc   Hunyuan3D 2.1 / TRELLIS.2 shape after MAGC (they have no placement of their own)
  hy3d_raw, trellis2_raw     their best outline start before the ICP refinement (scale from the outline)
Selection rule as newpipe_select.py (fixed 2026-10-12): lowest mean TRAINING MdAPE over vol obj/crop/weed and
calibrated H obj/crop/weed. Testing is reported, never used to choose.

Writes results/appl/newpipe/scores_gen.json
Usage: venv/bin/python experiments/newpipe_gen_score.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import newpipe_score as ns                                               # noqa: E402
from newpipe_select import CELLS                                          # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"


def main():
    base = {r["id"]: dict(r) for r in json.load(open(NP / "geometry.json"))}
    pids = []
    for f, pid in (("geometry_mogek.json", "P8"), ("geometry_mogek_sam3.json", "P8s")):
        for r in json.load(open(NP / f)):
            for k in ("vol_L", "H_p95_cm"):
                base[r["id"]][f"{pid}_{k}"] = r[f"N9_{k}"]
        pids.append(pid)
    for model in ("sam3d", "hy3d", "trellis2"):
        f = NP / f"anchor_{model}.json"
        if not f.exists():
            continue
        rows = {r["id"]: r for r in json.load(open(f))}
        for tag in ("raw", "magc"):
            pid = f"{model}_{tag}"
            for tid in base:
                r = rows.get(tid)
                base[tid][f"{pid}_vol_L"] = r[f"{tag}_vol_L"] if r else None
                base[tid][f"{pid}_H_p95_cm"] = r[f"{tag}_H_p95_cm"] if r else None
            pids.append(pid)
    res = ns.main(geo=base, pids=pids, labels={p: p for p in pids}, out=NP / "scores_gen.json")
    rank = []
    for pid in pids:
        cells = [res["training_new"][pid][a][b] for a, b in CELLS]
        rank.append((float(np.mean([c for c in cells if c is not None])), pid, cells))
    rank.sort()
    print("\nTRAINING mean MdAPE (vol obj/crop/weed, H cal obj/crop/weed)")
    for m, pid, cells in rank:
        print(f"  {pid:14s} {m:7.1f}  " + " ".join(f"{c:7.1f}" if c is not None else "   -   " for c in cells))
    print("WINNER (training rule):", rank[0][1])
    res["ranking"] = [{"pid": p, "train_mean": m, "train_cells": c} for m, p, c in rank]
    json.dump(res, open(NP / "scores_gen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
