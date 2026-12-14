#!/usr/bin/env python3
"""Candidate new method (2026-10-13, Hemanth item 5): conformal label-step decision (CLD).

The herbicide labels are written as height steps (the glyphosate species table prints maximum weed heights of
1 to 60 in; the generic rule is 6 in). A point estimate of height picks the lower rate whenever it falls below a
step, so a plant under-read by the network gets the lower rate and is under-dosed. CLD sits between the calibrated
height and the label:

  1. on the TRAINING plants, residual r = log(tape height / calibrated estimate) (the same plants that fit the
     pipeline's height scale factor);
  2. split-conformal upper quantile q = the ceil((n + 1)(1 - alpha))-th smallest residual (infinite if that rank
     exceeds n, then the lower rate is never chosen);
  3. a target is placed BELOW a step s only if its upper bound  estimate x exp(q)  is at most s; otherwise it gets
     the rate above the step.
Under exchangeability, P(true height > s and the lower rate chosen) <= alpha for every step s (marginal guarantee).

Scored on the TESTING plants with a tape height against the naive rule (estimate <= s), for every label step
between 3 and 24 in. Pipelines: P4 (project P21) and P8 (MoGe-2 + photo ground plane), heights after their scale
factor. A leave-one-out variant over all tape plants is reported as supplementary (the scale factor itself was
fitted on training, so LOO reuses it).

Writes results/appl/innov/conformal_label_step.json
Usage: venv/bin/python experiments/innov_conformal_label_step.py
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results" / "appl"
IN = 2.54
ALPHAS = [0.1, 0.2]


def label_steps():
    """distinct maximum-weed-height cells of the glyphosate annual species table, 3 to 24 in (plus the generic 6 in)"""
    s = set()
    for r in csv.DictReader(open(A / "label_rates_glyphosate_annuals.csv")):
        v = r["max_weed_height_in"].rstrip("+")
        try:
            s.add(float(v))
        except ValueError:
            pass
    return sorted(x for x in s | {6.0} if 3 <= x <= 24)


def plants():
    D = json.load(open(A / "paper_0926_data.json"))
    P8 = {x["subject_id"]: x for x in json.load(open(A / "paper_p8_data.json"))["plants"]}
    rows = []
    for p in D["plants"]:
        # 10-18: the volume exclusions concern the LiDAR scan only, so the paper's height set (19 plants, 13 training,
        # 6 testing) keeps them; the 10-13 run had dropped them (kept as conformal_label_step_1013_noexcl.json)
        if not p["tape_h_cm"]:
            continue
        rows.append({"id": p["subject_id"], "target": p["target"], "group": p["group"], "split": p["split"],
                     "tape_in": p["tape_h_cm"] / IN, "P4": p["P21_Hcal_cm"] / IN,
                     "P8": P8[p["subject_id"]]["Hcal_cm"] / IN if p["subject_id"] in P8 else None})
    return rows


def cq(res, alpha):
    n = len(res)
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(np.sort(res)[k - 1])


def score(test, est, q, steps):
    out = {"always_high_over": sum(1 for t in test for s in steps if t["tape_in"] <= s), "pairs": 0, "under_naive": 0, "under_cld": 0, "over_naive": 0, "over_cld": 0, "deferred": 0}
    for t in test:
        for s in steps:
            above = t["tape_in"] > s
            naive_low = t[est] <= s
            cld_low = t[est] * math.exp(q) <= s
            out["pairs"] += 1
            out["under_naive"] += int(above and naive_low)
            out["under_cld"] += int(above and cld_low)
            out["over_naive"] += int(not above and not naive_low)
            out["over_cld"] += int(not above and not cld_low)
            out["deferred"] += int(naive_low and not cld_low)      # moved up a step by the bound
    return out


def main():
    steps = label_steps()
    R = plants()
    res = {"steps_in": steps, "n_plants": len(R), "split": {}, "loo": {}}
    for est in ("P4", "P8"):
        rows = [r for r in R if r[est]]
        tr = [r for r in rows if r["split"] == "training"]
        te = [r for r in rows if r["split"] == "testing"]
        lr = np.array([math.log(r["tape_in"] / r[est]) for r in tr])
        for a in ALPHAS:
            q = cq(lr, a)
            res["split"][f"{est}_alpha{a}"] = {"n_train": len(tr), "n_test": len(te), "q_log": q,
                                               "bound_factor": math.exp(q), **score(te, est, q, steps)}
            # leave-one-out over every tape plant (supplementary)
            tot = None
            for i, r in enumerate(rows):
                others = np.array([math.log(o["tape_in"] / o[est]) for j, o in enumerate(rows) if j != i])
                s1 = score([r], est, cq(others, a), steps)
                tot = s1 if tot is None else {k: tot[k] + s1[k] for k in tot}
            res["loo"][f"{est}_alpha{a}"] = {"n": len(rows), **tot}
    (A / "innov").mkdir(exist_ok=True)
    json.dump(res, open(A / "innov" / "conformal_label_step.json", "w"), indent=1)
    print("label steps (in):", steps)
    for part in ("split", "loo"):
        for k, v in res[part].items():
            print(f"{part:5s} {k:12s} pairs {v['pairs']:3d}  under-dose naive {v['under_naive']:2d} -> CLD {v['under_cld']:2d}"
                  f"   over-dose naive {v['over_naive']:2d} -> CLD {v['over_cld']:2d}   moved up {v['deferred']:2d}"
                  + (f"   bound x{v['bound_factor']:.2f}" if part == "split" else ""))


if __name__ == "__main__":
    main()
