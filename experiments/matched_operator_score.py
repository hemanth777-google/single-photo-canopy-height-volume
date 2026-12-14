#!/usr/bin/env python3
"""Score every matched-operator variant with the protocol used everywhere else:
leave-one-out geometric calibration within stratum, then the same metric panel.

Writes results/appl/matched_operator_scores.{csv,json}
"""
import csv, json, math, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
RNG = np.random.default_rng(20260907)

rows = json.load(open(os.path.join(OUT, "matched_operator_raw.json")))
combos = sorted({k[2:] for r in rows for k in r if k.startswith("V|")})

STRATA = {
    "field": [r for r in rows if r["env"] == "field" and not r["excl"]],
    "crops": [r for r in rows if r["env"] == "field" and not r["excl"] and r["cls"] == "crop"],
    "weeds": [r for r in rows if r["env"] == "field" and not r["excl"] and r["cls"] == "weed"],
}


def loo(members, col):
    ok = [r for r in members if isinstance(r.get(col), (int, float)) and r[col] > 0]
    if len(ok) < 6:
        return None
    lr = {r["subject_id"]: math.log(r["ref_L"] / r[col]) for r in ok}
    tot, n = sum(lr.values()), len(ok)
    pred = np.array([math.exp((tot - lr[r["subject_id"]]) / (n - 1)) * r[col] for r in ok])
    obs = np.array([r["ref_L"] for r in ok])
    return pred, obs


def boot_med_fold(lr, nb=3000):
    idx = RNG.integers(0, len(lr), size=(nb, len(lr)))
    s = np.exp(np.median(np.abs(lr[idx]), axis=1))
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def panel(pred, obs):
    err = pred - obs
    lr = np.log(pred / obs)
    ape = 100 * np.abs(err) / obs
    m, sd = float(lr.mean()), float(lr.std(ddof=1))
    lo, hi = boot_med_fold(lr)
    sse, sst = float((err ** 2).sum()), float(((obs - obs.mean()) ** 2).sum())
    return dict(
        n=len(obs),
        median_fold=float(np.exp(np.median(np.abs(lr)))),
        fold_ci_lo=lo, fold_ci_hi=hi,
        MdAPE=float(np.median(ape)),
        nRMSE=float(100 * math.sqrt((err ** 2).mean()) / obs.mean()),
        within_2x=float(100 * np.mean(np.abs(lr) < math.log(2))),
        within_50=float(100 * np.mean(ape <= 50)),
        R2=1 - sse / sst if sst > 0 else float("nan"),
        spearman=float(stats.spearmanr(pred, obs)[0]),
        spearman_p=float(stats.spearmanr(pred, obs)[1]),
        LoA_lo=float(math.exp(m - 1.96 * sd)), LoA_hi=float(math.exp(m + 1.96 * sd)),
        CCC=float(2 * np.mean((np.log(pred) - np.log(pred).mean()) *
                              (np.log(obs) - np.log(obs).mean())) /
                  (np.log(pred).var() + np.log(obs).var() +
                   (np.log(pred).mean() - np.log(obs).mean()) ** 2)),
    )


out = []
for c in combos:
    depth, mask, anchor, variant = c.split("|")
    for sname, members in STRATA.items():
        got = loo(members, "V|" + c)
        if got is None:
            continue
        p = panel(*got)
        p.update(stratum=sname, depth=depth, mask=mask, anchor=anchor, variant=variant,
                 combo=c)
        out.append(p)

keys = ["stratum", "depth", "mask", "anchor", "variant", "n", "median_fold",
        "fold_ci_lo", "fold_ci_hi", "MdAPE", "nRMSE", "within_2x", "within_50",
        "R2", "CCC", "spearman", "spearman_p", "LoA_lo", "LoA_hi"]
with open(os.path.join(OUT, "matched_operator_scores.csv"), "w", newline="") as fh:
    wtr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
    wtr.writeheader()
    for r in out:
        wtr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
json.dump(out, open(os.path.join(OUT, "matched_operator_scores.json"), "w"), indent=1)
print(f"scored {len(out)} combination-stratum rows")

# ---- the ablation, on the field stratum, for the field-correct configuration
print("\n=== ABLATION, field n=29, Metric3D + HSV + median anchor")
print(f"{'operator variant':<24}{'fold':>7}{'95% CI':>16}{'MdAPE%':>8}{'w2x%':>7}"
      f"{'nRMSE%':>8}{'R2':>7}{'rho':>7}{'LoA':>16}")
order = [v[0] for v in [("frozen",), ("crop",), ("crop+floor",), ("crop+floor+grid",),
                        ("matched",), ("matched centroid",), ("matched r=0.30",),
                        ("matched r=0.60",), ("matched no floor",),
                        ("grid+isolate no crop",)]]
for v in order:
    r = next((x for x in out if x["stratum"] == "field" and x["depth"] == "metric3d"
              and x["mask"] == "hsv" and x["anchor"] == "median" and x["variant"] == v), None)
    if not r:
        continue
    print(f"{v:<24}{r['median_fold']:>7.2f}"
          f"{f'[{r[chr(102)+chr(111)+chr(108)+chr(100)+chr(95)+chr(99)+chr(105)+chr(95)+chr(108)+chr(111)]:.2f}, {r[chr(102)+chr(111)+chr(108)+chr(100)+chr(95)+chr(99)+chr(105)+chr(95)+chr(104)+chr(105)]:.2f}]':>16}"
          f"{r['MdAPE']:>8.0f}{r['within_2x']:>7.0f}{r['nRMSE']:>8.0f}"
          f"{r['R2']:>7.2f}{r['spearman']:>7.3f}"
          f"{f'{r[chr(76)+chr(111)+chr(65)+chr(95)+chr(108)+chr(111)]:.2f}-{r[chr(76)+chr(111)+chr(65)+chr(95)+chr(104)+chr(105)]:.1f}x':>16}")
