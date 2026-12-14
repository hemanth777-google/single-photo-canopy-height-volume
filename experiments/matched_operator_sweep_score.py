#!/usr/bin/env python3
"""Score every swept setting with the protocol used everywhere else, and report
the RANGE rather than the best cell.

The question this answers: P18 inherited crop radius 0.45 m, a 1 cm grid and a
2 cm height floor from the frozen reference. How much of rho = 0.658 depends on
those exact values? A result that only exists at one setting is a lucky cell.

Writes results/appl/sweep_scores.{csv,json}
"""
from __future__ import annotations

import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
RNG = np.random.default_rng(20260907)

rows = json.load(open(os.path.join(OUT, "sweep_raw.json")))
combos = sorted({k[2:] for r in rows for k in r if k.startswith("V|")})
FIELD = [r for r in rows if r["env"] == "field" and not r["excl"]]
STRATA = {"field": FIELD,
          "crops": [r for r in FIELD if r["cls"] == "crop"],
          "weeds": [r for r in FIELD if r["cls"] == "weed"]}

# the pre-registered pipeline's own predictions, for the Steiger comparison
FM = json.load(open(os.path.join(OUT, "full_metrics.json")))
P1 = {r["subject_id"]: r.get("P1") for r in FM["per_image"]}
REF = {r["subject_id"]: r["reference_L"] for r in FM["per_image"]}


def loo(members, col):
    ok = [r for r in members if isinstance(r.get(col), (int, float)) and r[col] > 0]
    if len(ok) < 6:
        return None
    lr = {r["subject_id"]: math.log(r["ref_L"] / r[col]) for r in ok}
    tot, n = sum(lr.values()), len(ok)
    pred = np.array([math.exp((tot - lr[r["subject_id"]]) / (n - 1)) * r[col] for r in ok])
    obs = np.array([r["ref_L"] for r in ok])
    return pred, obs, [r["subject_id"] for r in ok]


def steiger(r12, r13, r23, n):
    """Dependent correlations sharing one variable (Williams's t)."""
    if n < 5:
        return float("nan")
    d = (1 - r12 ** 2 - r13 ** 2 - r23 ** 2) + 2 * r12 * r13 * r23
    det = max(d, 1e-12)
    av = (r12 + r13) / 2
    cube = (1 - r23) ** 3
    t = (r12 - r13) * math.sqrt((n - 1) * (1 + r23) /
                                ((2 * (n - 1) / (n - 3)) * det + av ** 2 * cube))
    return float(2 * (1 - stats.t.cdf(abs(t), n - 3)))


out = []
for c in combos:
    depth, mask, anchor, setting = c.split("|")
    r_s, cell_s, h_s, centre = setting.split("_")
    for sname, members in STRATA.items():
        got = loo(members, "V|" + c)
        if got is None:
            continue
        pred, obs, sids = got
        lr = np.log(pred / obs)
        rho = float(stats.spearmanr(pred, obs)[0])
        sse = float(((pred - obs) ** 2).sum())
        sst = float(((obs - obs.mean()) ** 2).sum())
        rec = dict(stratum=sname, depth=depth, mask=mask, anchor=anchor,
                   crop_r=(None if r_s == "rnone" else float(r_s[1:])),
                   cell_m=float(cell_s[1:]), min_h=float(h_s[1:]), centre=centre,
                   n=len(obs), spearman=rho,
                   median_fold=float(np.exp(np.median(np.abs(lr)))),
                   within_2x=float(100 * np.mean(np.abs(lr) < math.log(2))),
                   MdAPE=float(np.median(100 * np.abs(pred - obs) / obs)),
                   NSE=1 - sse / sst if sst > 0 else float("nan"))
        if sname == "field":
            p1 = np.array([P1.get(s) for s in sids], dtype=float)
            ok = np.isfinite(p1)
            if ok.sum() >= 10:
                r12 = stats.spearmanr(pred[ok], obs[ok])[0]
                r13 = stats.spearmanr(p1[ok], obs[ok])[0]
                r23 = stats.spearmanr(pred[ok], p1[ok])[0]
                rec["steiger_p_vs_prereg"] = steiger(r12, r13, r23, int(ok.sum()))
        out.append(rec)

keys = list(out[0].keys())
with open(os.path.join(OUT, "sweep_scores.csv"), "w", newline="") as fh:
    wtr = csv.DictWriter(fh, fieldnames=keys)
    wtr.writeheader()
    wtr.writerows(out)
json.dump(out, open(os.path.join(OUT, "sweep_scores.json"), "w"), indent=1)
print(f"wrote sweep_scores.csv ({len(out)} rows)")
