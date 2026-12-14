#!/usr/bin/env python3
"""The 70 percent training / 30 percent testing split of the paper (2026-09-28).

Replaces the leave-one-out calibration of the 09-26 paper (Hemanth: "keep 70%
training and other 30% testing"). Written, seeded and run ONCE before any
score was computed on it; the seed is not to be changed after seeing results.

Rule, stratum by stratum, test count = round(0.3 * n) with numpy default_rng(SEED):
  field targets in the volume analysis   stratified by crop/weed x point tape
                                         height yes/no (so the height test set
                                         is also about 30 percent)
  field targets excluded from volume     only the two with a point tape height
                                         matter (height analysis); split as
                                         their own stratum
  indoor plants                          5 plants -> 2 testing
  rigid objects                          not random: Experiment 6 (8 objects)
                                         chose the input framing and fitted the
                                         P25 relief calibration, so it is the
                                         training set; Experiment 3 (3 objects)
                                         is the testing set (8/3 = 73/27).
                                         2026-10-05: the five Experiment 7
                                         objects (never used in any choice)
                                         were added to the testing set (8/8)
Everything fitted (volume constants, height constants, the V6 power law, the
per-class test, the tape envelope constant) is fitted on training targets only
and every headline error is computed on testing targets only.

Writes results/appl/split_7030.json
Usage: venv/bin/python experiments/split_7030.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
A = ROOT / "results" / "appl"
SEED = 2026
TEST_FRAC = 0.3


def main():
    G = json.load(open(A / "general_pipelines_scores.json"))
    rng = np.random.default_rng(SEED)
    strata = {}
    for p in G["plants"]:
        if p["group"] == "indoor":
            key = ("indoor",)
        elif p["excluded"]:
            if not p["tape_h_cm"]:
                continue                      # used nowhere (weed 5)
            key = ("excluded", "tape")
        else:
            key = (p["group"], "tape" if p["tape_h_cm"] else "no tape")
        strata.setdefault(key, []).append(p["subject_id"])
    split = {}
    for key in sorted(strata):
        ids = sorted(strata[key])
        n_test = int(round(TEST_FRAC * len(ids) + 1e-9)) or 1
        test = set(rng.choice(ids, size=n_test, replace=False).tolist())
        for s in ids:
            split[s] = "testing" if s in test else "training"
        print(key, len(ids), "->", len(ids) - n_test, "training,", n_test, "testing:", sorted(test))
    objs = {}
    for o in G["objects"]:
        objs[o["object"]] = "testing" if o["set"].startswith(("July", "Experiment 7")) else "training"
    print("objects", sorted(objs.items(), key=lambda x: x[1]))
    json.dump({"seed": SEED, "test_fraction": TEST_FRAC, "plants": split, "objects": objs},
              open(A / "split_7030.json", "w"), indent=1)


if __name__ == "__main__":
    main()
