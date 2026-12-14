#!/usr/bin/env python3
"""Pick the five most reliable pipelines out of the twenty, on evidence from three
experiments, and grade their HEIGHT separately.

THE RULE (stated once, applied to all twenty):
  1. Eligible only if the pipeline returns a physical measurement that a
     known-dimension object can check. Area-only stacks (P12-P15) return an area,
     not a volume or a height; the DINOv2 stacks (P16, P17) return a learned plant
     volume with no geometry. Both kinds are reported but not ranked.
  2. For each eligible pipeline, the typical miss (fold error, 1.00 = exact) is
     taken from each experiment that has a real reference:
        field plants      median fold, n = 29, 3D scanner reference, leave-one-out
        indoor lab plants median fold, n = 5, 3D scanner reference, leave-one-out
        known objects     geometric mean fold over the small box, the large box
                          and the orange, exact physical truth, NO calibration,
                          verified object mask
     A pipeline that cannot produce a value on an experiment is scored on the
     experiments it can do and flagged.
  3. Score = geometric mean of those per-experiment fold errors (each experiment
     weighs the same, which is the "consistency across experiments" criterion).
     Lower is better. The five lowest are selected.
  Two alternative rules are computed beside it (field volume error only, field
  ordering only) so the stability of the pick is visible.

HEIGHT is graded on its own because it decides whether a predicted height can
drive a label height threshold: box height error (2 boxes, exact), and plant
height against the hand tape (field subjects with a tape reading) and against the
scanner's max canopy height.

Writes results/appl/pipeline_selection.{json,csv}. EXPLORATORY.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

IN_CM = 2.54
THRESH_IN = (4.0, 6.0)          # label height lines checked for classification


def fnum(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fold(r):
    return None if (r is None or r <= 0) else max(r, 1.0 / r)


def gmean(xs):
    xs = [x for x in xs if x is not None]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def main():
    met = {(r["stratum"], r["pid"]): r for r in csv.DictReader(open(OUT / "full_metrics.csv"))}
    fm = json.load(open(OUT / "full_metrics.json"))
    names = {p[0]: (p[1], p) for p in fm["pipelines"]} if isinstance(fm["pipelines"][0], list) else {}
    ko = json.load(open(OUT / "known_object_validation.json"))
    heights = {r["subject_id"]: r for r in json.load(open(OUT / "pipeline_heights.json"))}
    per = {r["subject_id"]: r for r in fm["per_image"]}

    pids = [f"P{i}" for i in range(1, 21)]
    rows = []
    for pid in pids:
        f = met.get(("field_noE2", pid), {})
        ind = met.get(("indoor", pid), {})
        row = {"pid": pid, "pipeline": f.get("pipeline"),
               "field_n": fnum(f.get("n")), "field_rho": fnum(f.get("spearman")),
               "field_fold": fnum(f.get("median_fold")), "field_within2x_pct": fnum(f.get("within_2x_pct")),
               "field_nse": fnum(f.get("R2_NSE")), "steiger_p_vs_P1": fnum(f.get("steiger_p_vs_prereg")),
               "crops_fold": fnum(met.get(("field_crops", pid), {}).get("median_fold")),
               "weeds_fold": fnum(met.get(("field_weeds", pid), {}).get("median_fold")),
               "indoor_n": fnum(ind.get("n")), "indoor_fold": fnum(ind.get("median_fold")),
               "indoor_within2x_pct": fnum(ind.get("within_2x_pct"))}

        # ---- known objects, verified mask, raw metric output
        objs = {}
        for r in ko:
            if r["pid"] != pid:
                continue
            key = (r["subject_id"], r["mode"])
            objs[key] = r
        for sid, tag in (("S3-01", "small_box"), ("S3-02", "large_box"), ("S3-03", "orange")):
            ref = objs.get((sid, "reference_mask"), {})
            blt = objs.get((sid, "as_built"), {})
            row[f"{tag}_vol_ratio"] = ref.get("vol_ratio")
            row[f"{tag}_asbuilt_vol_ratio"] = blt.get("vol_ratio")
            for k in ("L_cm", "B_cm", "H_p95_cm", "L_err_pct", "B_err_pct", "H_err_pct", "area_ratio"):
                if ref.get(k) is not None:
                    row[f"{tag}_{k}"] = ref[k]
        ko_folds = [fold(row.get(f"{t}_vol_ratio")) for t in ("small_box", "large_box", "orange")]
        row["ko_gmean_fold"] = gmean(ko_folds) if all(x is not None for x in ko_folds) else None
        row["ko_worst_fold"] = max(ko_folds) if all(x is not None for x in ko_folds) else None
        hb = [row.get("small_box_H_err_pct"), row.get("large_box_H_err_pct")]
        row["box_H_mean_abs_err_pct"] = (sum(abs(x) for x in hb) / 2) if all(x is not None for x in hb) else None

        # ---- plant height vs tape and vs scanner (field subjects)
        pt, ps, cls_hits = [], [], {t: [] for t in THRESH_IN}
        for sid, h in heights.items():
            p = per.get(sid, {})
            pred = fnum(h.get(f"{pid}_H_p95_cm"))
            if pred is None or p.get("env") != "field":
                continue
            tape = p.get("tape_h_cm")
            scan = p.get("scanner_max_h_cm")
            if tape:
                pt.append((pred, tape))
                for t in THRESH_IN:
                    cls_hits[t].append((pred > t * IN_CM) == (tape > t * IN_CM))
            if scan:
                ps.append((pred, scan))
        if pt:
            a = np.array(pt)
            row["tape_n"] = len(pt)
            row["tape_H_median_abs_err_pct"] = round(float(np.median(np.abs(a[:, 0] - a[:, 1]) / a[:, 1] * 100)), 1)
            row["tape_H_median_ratio"] = round(float(np.median(a[:, 0] / a[:, 1])), 3)
            row["tape_H_rho"] = round(float(stats.spearmanr(a[:, 0], a[:, 1])[0]), 3)
            for t in THRESH_IN:
                row[f"tape_class_acc_{t:g}in"] = round(float(np.mean(cls_hits[t])), 3)
        if ps:
            a = np.array(ps)
            row["scan_n"] = len(ps)
            row["scan_H_median_abs_err_pct"] = round(float(np.median(np.abs(a[:, 0] - a[:, 1]) / a[:, 1] * 100)), 1)
            row["scan_H_median_ratio"] = round(float(np.median(a[:, 0] / a[:, 1])), 3)
            row["scan_H_rho"] = round(float(stats.spearmanr(a[:, 0], a[:, 1])[0]), 3)

        # ---- eligibility and score
        pnum = int(pid[1:])
        if 12 <= pnum <= 15:
            row["eligible"], row["why_not"] = False, "area only: no volume or height to check on a known object"
        elif pnum in (16, 17):
            row["eligible"], row["why_not"] = False, "learned plant-volume regression: no geometry; orange read at 40x to 74x"
        else:
            row["eligible"], row["why_not"] = True, ""
        parts = [row["field_fold"], row["indoor_fold"], row["ko_gmean_fold"]]
        row["experiments_scored"] = sum(x is not None for x in parts)
        row["score"] = round(gmean(parts), 4) if row["eligible"] and gmean(parts) else None
        rows.append(row)

    elig = [r for r in rows if r["eligible"] and r["score"] is not None]
    for i, r in enumerate(sorted(elig, key=lambda r: r["score"]), 1):
        r["rank_composite"] = i
    for i, r in enumerate(sorted(elig, key=lambda r: r["field_fold"]), 1):
        r["rank_field_fold"] = i
    for i, r in enumerate(sorted(elig, key=lambda r: -(r["field_rho"] or -9)), 1):
        r["rank_field_rho"] = i
    top = [r["pid"] for r in sorted(elig, key=lambda r: r["score"])[:5]]
    alt_fold = [r["pid"] for r in sorted(elig, key=lambda r: r["field_fold"])[:5]]
    alt_rho = [r["pid"] for r in sorted(elig, key=lambda r: -(r["field_rho"] or -9))[:5]]

    res = {"rule": "geometric mean of per-experiment median fold error (field n=29, indoor n=5, "
                   "known objects n=3 exact truth); eligible = returns a checkable physical measurement",
           "top5": top, "top5_by_field_fold_only": alt_fold, "top5_by_field_rho_only": alt_rho,
           "rows": rows}
    json.dump(res, open(OUT / "pipeline_selection.json", "w"), indent=1)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT / "pipeline_selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print("TOP 5 (composite):", top)
    print("top 5 by field fold only:", alt_fold)
    print("top 5 by field rho only:", alt_rho)
    print(f"\n{'pid':4s} {'pipeline':22s} {'score':>6s} {'field':>6s} {'indoor':>6s} {'objects':>7s} "
          f"{'worst':>6s} {'boxH%':>6s} {'tapeH%':>6s} {'scanH%':>6s} {'acc4in':>6s} {'acc6in':>6s}")
    for r in sorted(rows, key=lambda r: (r.get("score") is None, r.get("score") or 0)):
        g = lambda k, n=2: "-" if r.get(k) is None else f"{r[k]:.{n}f}"
        print(f"{r['pid']:4s} {str(r['pipeline']):22s} {g('score'):>6s} {g('field_fold'):>6s} "
              f"{g('indoor_fold'):>6s} {g('ko_gmean_fold'):>7s} {g('ko_worst_fold'):>6s} "
              f"{g('box_H_mean_abs_err_pct', 0):>6s} {g('tape_H_median_abs_err_pct', 0):>6s} "
              f"{g('scan_H_median_abs_err_pct', 0):>6s} {g('tape_class_acc_4in'):>6s} "
              f"{g('tape_class_acc_6in'):>6s}  {r['why_not']}")
    print("\nwrote results/appl/pipeline_selection.{json,csv}")


if __name__ == "__main__":
    main()
