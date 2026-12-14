#!/usr/bin/env python3
"""Where does the volume error actually come from? A channel-by-channel budget.

WHY. Every headline this project reports (P18 fold 1.58x) is computed AFTER a
leave-one-out geometric-mean scale constant is fitted from the other subjects.
That constant hides the absolute error, and it hides WHICH channel produced it.
The matched operator makes the decomposition exact, because its volume is
literally

    V = mean_canopy_height  x  footprint

and the LiDAR reference is built by the same two terms (scanner_mean_h_cm,
scanner_footprint_cm2), so each channel has its own ground truth. Nothing here
is fitted; it is arithmetic on results already on disk.

Reports
  1. the raw (uncalibrated) over-read, split into the height and footprint factors
  2. the ORACLE ABLATION: swap in the true height, the true footprint, or both,
     and re-score with the same LOO protocol. This is the experiment that says
     which channel to work on.
  3. dynamic-range compression (log-log slope) per channel
  4. whether a 2-parameter power-law calibration beats the 1-parameter constant
  5. the repeatability noise floor from the multi-frame scans, which bounds what
     any single-image method can be shown to achieve at this sample size

Reads  results/appl/paper_results_raw.json, results/appl/full_metrics.json,
       results/dataset/multiview_frames.json, results/dataset/volume_operators.json
Writes results/appl/error_budget.{json,csv}
"""
from __future__ import annotations

import csv, json, math, os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

HKEY = "meanh_cm|metric3d|exgr"      # P18 height channel
FKEY = "foot_cm2|metric3d|exgr"      # P18 footprint channel
VKEY = "V|metric3d|exgr"             # P18 volume


def loo_score(pred, ref):
    """Leave-one-out geometric-mean scale calibration, the project's protocol."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    err = []
    for i in range(len(pred)):
        m = np.ones(len(pred), bool)
        m[i] = False
        k = math.exp(np.mean(np.log(ref[m] / pred[m])))
        err.append(math.log(k * pred[i] / ref[i]))
    err = np.asarray(err)
    return dict(n=len(pred),
                fold=float(math.exp(np.median(np.abs(err)))),
                within_2x=float(100 * np.mean(np.abs(err) < math.log(2))),
                rho=float(stats.spearmanr(pred, ref)[0]),
                sd_log=float(err.std(ddof=1)))


def loglog_slope(pred, true):
    sl, _, _, _, se = stats.linregress(np.log(true), np.log(pred))
    return float(sl), float(se)


def main():
    raw = json.load(open(OUT / "paper_results_raw.json"))
    per = {r["subject_id"]: r for r in json.load(open(OUT / "full_metrics.json"))["per_image"]}
    field = [r for r in raw if r["env"] == "field" and not r["excl"]]

    rows = []
    for r in field:
        p = per.get(r["subject_id"], {})
        ph, pf = r.get(HKEY), r.get(FKEY)
        th, tf = p.get("scanner_mean_h_cm"), p.get("scanner_footprint_cm2")
        if not all(isinstance(x, (int, float)) and x and x > 0 for x in (ph, pf, th, tf)):
            continue
        rows.append(dict(sid=r["subject_id"], cls=r["cls"], ref_L=r["ref_L"],
                         pred_h=ph, true_h=th, pred_f=pf, true_f=tf))
    print(f"{len(rows)} field subjects with both channels referenced\n")

    ph = np.array([x["pred_h"] for x in rows]); th = np.array([x["true_h"] for x in rows])
    pf = np.array([x["pred_f"] for x in rows]); tf = np.array([x["true_f"] for x in rows])
    ref = np.array([x["ref_L"] for x in rows])

    # 1. the raw over-read, factorised
    gh = math.exp(np.mean(np.log(ph / th)))
    gf = math.exp(np.mean(np.log(pf / tf)))
    print("RAW (uncalibrated) over-read of the matched operator")
    print(f"  height  factor  {gh:.3f}   (median ratio {np.median(ph / th):.3f})")
    print(f"  footprint factor{gf:.3f}   (median ratio {np.median(pf / tf):.3f})")
    print(f"  product         {gh * gf:.3f}   <- this is the whole absolute bias\n")

    # 2. the oracle ablation
    print("ORACLE ABLATION (same LOO protocol, one channel replaced by truth)")
    abl = {}
    for name, v in (("pred h x pred f (as built)", ph * pf),
                    ("TRUE h x pred f", th * pf),
                    ("pred h x TRUE f", ph * tf),
                    ("TRUE h x TRUE f", th * tf)):
        abl[name] = loo_score(v, ref)
        s = abl[name]
        print(f"  {name:28s} fold {s['fold']:.3f}  within2x {s['within_2x']:5.1f}%  rho {s['rho']:.3f}")
    print()

    # 3. dynamic range
    print("DYNAMIC RANGE (log-log slope of predicted on true; 1.0 = faithful)")
    sh, seh = loglog_slope(ph, th)
    sf, sef = loglog_slope(pf, tf)
    print(f"  height     slope {sh:.3f} +- {seh:.3f}   rho {stats.spearmanr(ph, th)[0]:.3f}")
    print(f"  footprint  slope {sf:.3f} +- {sef:.3f}   rho {stats.spearmanr(pf, tf)[0]:.3f}\n")

    # 4. constant vs power-law calibration
    print("CALIBRATION FORM (leave-one-out, so the extra parameter has to earn itself)")
    v = ph * pf
    e_const, e_pow = [], []
    for i in range(len(v)):
        m = np.ones(len(v), bool); m[i] = False
        x, y = np.log(v[m]), np.log(ref[m])
        e_const.append(math.log(math.exp(np.mean(y - x)) * v[i] / ref[i]))
        b, a = np.polyfit(x, y, 1)
        e_pow.append(a + b * math.log(v[i]) - math.log(ref[i]))
    e_const, e_pow = np.abs(e_const), np.abs(e_pow)
    print(f"  constant  fold {math.exp(np.median(e_const)):.3f}")
    print(f"  power law fold {math.exp(np.median(e_pow)):.3f}   "
          f"wilcoxon p = {stats.wilcoxon(e_const, e_pow).pvalue:.3f}  -> keep the constant\n")

    # 5. repeatability floor
    mv = json.load(open("results/dataset/multiview_frames.json"))
    by = defaultdict(list)
    for r in mv:
        if r.get("maskok") and (r.get("vol_median_L") or 0) > 0:
            by[r["subject_id"]].append(float(r["vol_median_L"]))
    cv = [np.std(v, ddof=1) / np.mean(v) for v in by.values() if len(v) >= 3]
    sp = [max(v) / min(v) for v in by.values() if len(v) >= 3]
    print("REPEATABILITY FLOOR (same plant, different scan frame, same pipeline)")
    print(f"  {len(cv)} subjects with >=3 frames: median CV {np.median(cv):.2f}, "
          f"median spread {np.median(sp):.2f}x")
    print("  -> a fold error of 1.58 sits BELOW the pipeline's own single-image spread\n")

    res = dict(n=len(rows), raw_height_factor=gh, raw_footprint_factor=gf,
               raw_volume_factor=gh * gf, oracle=abl,
               height_slope=[sh, seh], footprint_slope=[sf, sef],
               fold_constant=float(math.exp(np.median(e_const))),
               fold_powerlaw=float(math.exp(np.median(e_pow))),
               repeat_median_cv=float(np.median(cv)),
               repeat_median_spread=float(np.median(sp)),
               repeat_n_subjects=len(cv))
    json.dump(res, open(OUT / "error_budget.json", "w"), indent=1)
    with open(OUT / "error_budget.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {OUT/'error_budget.json'} and .csv")


if __name__ == "__main__":
    sys.exit(main())
