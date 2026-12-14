#!/usr/bin/env python3
"""Second new method (2026-10-17): ensemble-normalised conformal label-step decision (E-CLD).

CLD (innov_conformal_label_step.py) widens every plant's height estimate by the same factor exp(q). A plant on
which independent 3D reconstructions disagree is more likely to be misread than one on which they agree, so the
bound should be wider there and narrower elsewhere. E-CLD uses the spread of an ensemble of single-image
pipelines that share nothing but the photograph and the camera height:

  ensemble  calibrated heights from P8 (MoGe-2 point map, ExG-ExR mask), P8s (same, SAM 3 mask), SAM 3D + MAGC,
            Hunyuan3D 2.1 + MAGC, TRELLIS.2 + MAGC (whichever exist; each with its own training constant)
  centre    m_i = geometric mean of the ensemble heights for plant i
  spread    u_i = max(u_min, standard deviation of log heights over the ensemble); u_min = median u over the
            training plants / 2, so a chance agreement cannot shrink the bound to nothing
  score     r_i = log(tape_i / m_i) / u_i on the TRAINING plants; q = split-conformal upper quantile
  decision  plant i goes BELOW a label step s only if  m_i x exp(q u_i) <= s
Same marginal guarantee as CLD (normalised split conformal, exchangeability). Compared with CLD on the same
ensemble centre and with naive, on the TESTING tape plants, every label step 3 to 24 in, alpha 0.1 and 0.2.
Rule fixed before any E-CLD number was computed.

Writes results/appl/innov/ensemble_cld.json
Usage: venv/bin/python experiments/innov_ensemble_cld.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from innov_conformal_label_step import ALPHAS, IN, cq, label_steps

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results" / "appl"
MEMBERS = ["P8", "P8s", "sam3d_magc", "hy3d_magc", "trellis2_magc"]


def main():
    S = json.load(open(A / "newpipe" / "scores_gen.json"))
    have = [m for m in MEMBERS if any(f"{m}_Hcal_cm" in p for p in S["plants"])]
    rows = []
    for p in S["plants"]:
        if not p["tape_h_cm"] or p["excluded"] or p["group"] not in ("crop", "weed"):
            continue
        hs = [p.get(f"{m}_Hcal_cm") for m in have]
        if any(h is None or h <= 0 for h in hs):
            continue
        lh = np.log(np.array(hs) / IN)
        rows.append({"id": p["subject_id"], "split": p["split"], "tape_in": p["tape_h_cm"] / IN,
                     "m": float(math.exp(lh.mean())), "u": float(lh.std(ddof=1)),
                     "P8": hs[have.index("P8")] / IN})
    tr = [r for r in rows if r["split"] == "training"]
    te = [r for r in rows if r["split"] == "testing"]
    u_min = float(np.median([r["u"] for r in tr])) / 2
    for r in rows:
        r["u_eff"] = max(r["u"], u_min)
    steps = label_steps()

    def count(test, bound):
        o = {"pairs": 0, "under": 0, "over": 0}
        for r in test:
            b = bound(r)
            for s in steps:
                above = r["tape_in"] > s
                low = b <= s
                o["pairs"] += 1
                o["under"] += int(above and low)
                o["over"] += int(not above and not low)
        return o

    res = {"members": have, "n_train": len(tr), "n_test": len(te), "u_min": u_min, "steps_in": steps,
           "spread_vs_error_spearman_train": None, "methods": {}}
    from scipy.stats import spearmanr
    res["spread_vs_error_spearman_train"] = float(spearmanr([r["u"] for r in tr],
                                                            [abs(math.log(r["tape_in"] / r["m"])) for r in tr])[0])
    res["methods"]["naive_P8"] = count(te, lambda r: r["P8"])
    res["methods"]["naive_ensemble"] = count(te, lambda r: r["m"])
    for a in ALPHAS:
        q_c = cq(np.array([math.log(r["tape_in"] / r["m"]) for r in tr]), a)
        q_e = cq(np.array([math.log(r["tape_in"] / r["m"]) / r["u_eff"] for r in tr]), a)
        q_8 = cq(np.array([math.log(r["tape_in"] / r["P8"]) for r in tr]), a)
        res["methods"][f"CLD_P8_a{a}"] = {"q": q_8, **count(te, lambda r: r["P8"] * math.exp(q_8))}
        res["methods"][f"CLD_ensemble_a{a}"] = {"q": q_c, **count(te, lambda r: r["m"] * math.exp(q_c))}
        res["methods"][f"ECLD_a{a}"] = {"q": q_e, **count(te, lambda r: r["m"] * math.exp(q_e * r["u_eff"]))}
        # mean bound width (log) on testing, a sharper method is narrower at the same guarantee
        res["methods"][f"CLD_ensemble_a{a}"]["mean_log_width"] = q_c
        res["methods"][f"ECLD_a{a}"]["mean_log_width"] = float(np.mean([q_e * r["u_eff"] for r in te]))
    # leave-one-out over all rows (supplementary, more pairs)
    for a in ALPHAS:
        tot = {"CLD": {"pairs": 0, "under": 0, "over": 0}, "ECLD": {"pairs": 0, "under": 0, "over": 0}}
        for i, r in enumerate(rows):
            oth = [o for j, o in enumerate(rows) if j != i]
            um = float(np.median([o["u"] for o in oth])) / 2
            qc = cq(np.array([math.log(o["tape_in"] / o["m"]) for o in oth]), a)
            qe = cq(np.array([math.log(o["tape_in"] / o["m"]) / max(o["u"], um) for o in oth]), a)
            for k, b in (("CLD", r["m"] * math.exp(qc)), ("ECLD", r["m"] * math.exp(qe * max(r["u"], um)))):
                c = count([r], lambda _r, b=b: b)
                tot[k] = {x: tot[k][x] + c[x] for x in c}
        res["methods"][f"LOO_a{a}"] = tot
    (A / "innov").mkdir(exist_ok=True)
    json.dump(res, open(A / "innov" / "ensemble_cld.json", "w"), indent=1)
    print("members", have, "n train/test", len(tr), len(te), "spread-vs-error rho (train)",
          round(res["spread_vs_error_spearman_train"], 3))
    for k, v in res["methods"].items():
        print(f"  {k:22s} {v}")


if __name__ == "__main__":
    main()
