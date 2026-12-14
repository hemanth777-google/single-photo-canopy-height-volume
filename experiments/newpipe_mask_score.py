#!/usr/bin/env python3
"""P8 with the SAM 3 plant mask against P8 with the ExG-ExR mask (2026-10-17).

Same backbone (MoGe-2, given focal, scaled to camera height = mogek_cam = paper P8), same split, same
constants fitted on training, same matched operator; only the plant mask differs. Objects use the verified
masks in both, so their numbers must be identical (asserted).

Writes results/appl/newpipe/scores_mask_sam3.json
Usage: venv/bin/python experiments/newpipe_mask_score.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import newpipe_score as ns                                               # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"
RUNS = {"P8": "geometry_mogek.json", "P8_sam3": "geometry_mogek_sam3.json"}


def main():
    base = {r["id"]: dict(r) for r in json.load(open(NP / "geometry.json"))}
    for pid, f in RUNS.items():
        for r in json.load(open(NP / f)):
            for k in ("vol_L", "H_p95_cm", "H_max_cm"):
                base[r["id"]][f"{pid}_{k}"] = r[f"N9_{k}"]
    res = ns.main(geo=base, pids=list(RUNS), labels={p: p for p in RUNS}, out=NP / "scores_mask_sam3.json")
    a, b = res["testing"]["P8"], res["testing"]["P8_sam3"]
    assert a["volume"]["objects"] == b["volume"]["objects"], "object masks must be unchanged"
    for split in ("training_new", "all_new"):
        print(split)
        for pid in RUNS:
            s = res[split][pid]
            print(f"  {pid:8s} vol " + " ".join(f"{s['volume'][k]:6.1f}" for k in ("crops", "weeds", "indoor"))
                  + " | H cal " + " ".join(f"{s['height_cal'][k]:5.1f}" for k in ("crops", "weeds")))


if __name__ == "__main__":
    main()
