"""
Stage B: from estimated volume to an application-rate decision.

Reads the Stage A per-image table and the rate structure taken from the five
EPA labels in Labels/, and answers, in order:

  B0  Is VOLUME a defensible proxy for the quantity the labels actually band on
      (weed height / rosette diameter)?  Measured on ground truth only, so it
      bounds any volume-based rule from above.
  B1  Where do this dataset's subjects fall relative to the label thresholds?
      (a prevalence check that must be done before any accuracy number is quoted)
  B2  Estimated volume -> label band.  Confusion matrix, accuracy against the
      majority-class baseline, under- and over-application counts.
  B3  Data-driven size categories (sample tertiles), which are NOT agronomic
      bands, as the categorisation the sample can actually support.
  B4  Herbicide use under a label-legal two-band rate versus uniform high-rate
      spraying, and versus the continuous dose-proportional-to-volume model the
      project used previously (which no label authorises).

Writes results/appl/stageB_*.csv / .json / .md
"""
import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20260906)

IN_CM = 2.54

# ------------------------------------------------------------------ labels
# Every entry below is a verbatim rate structure read out of the PDFs in
# Labels/.  page = page of the PDF as extracted by pdftotext.
LABEL_RULES = [
    dict(product="Glyphosate", page=16, crop="corn (tank mix)",
         quote="apply 1 to 1.5 pints of this product per acre when weeds are less than "
               "6 inches tall, and 2 to 3 pints when weeds are over 6 inches tall",
         variable="weed height", threshold_in=6.0,
         low_rate=1.25, high_rate=2.5, unit="pt/ac"),
    dict(product="Glyphosate", page=18, crop="grain sorghum",
         quote="apply 1.5 to 2 pints of this product per acre when weeds are less than "
               "6 inches tall, and 2 to 3 pints per acre when weeds are over 6 inches tall",
         variable="weed height", threshold_in=6.0,
         low_rate=1.75, high_rate=2.5, unit="pt/ac"),
    dict(product="Glyphosate", page=41, crop="farmstead",
         quote="use 1 quart per acre of this product when weeds are less than 6 inches "
               "tall and 2 quarts per acre when weeds are greater than 6 inches tall",
         variable="weed height", threshold_in=6.0,
         low_rate=1.0, high_rate=2.0, unit="qt/ac"),
    dict(product="Glyphosate", page=49, crop="annual weeds, 10-40 GPA",
         quote="Use 1 quart per acre if weeds are less than 6 inches tall and 1.5 quarts "
               "per acre if weeds are over 6 inches tall",
         variable="weed height", threshold_in=6.0,
         low_rate=1.0, high_rate=1.5, unit="qt/ac"),
    dict(product="Dicamba DGA", page=8, crop="Table 2, annual weeds",
         quote="Annual: Small, actively growing 8 to 16 fl.oz/Ac; Established weed growth "
               "16 to 24 fl.oz/Ac",
         variable="growth stage (not numerically defined for annuals)", threshold_in=None,
         low_rate=12.0, high_rate=20.0, unit="fl oz/ac"),
    dict(product="Dicamba DGA", page=8, crop="Table 2, biennial weeds",
         quote="Biennial: Rosette diameter 1 to 3 inches 8 to 16; Rosette diameter 3 or "
               "more inches 16 to 32",
         variable="rosette diameter", threshold_in=3.0,
         low_rate=12.0, high_rate=24.0, unit="fl oz/ac"),
    dict(product="Atrazine 4L", page=14, crop="corn, postemergence",
         quote="Apply before weeds exceed 1.5 inches in height and before corn exceeds "
               "12 inches in height",
         variable="weed height (GO / NO-GO gate, not a graded rate)", threshold_in=1.5,
         low_rate=None, high_rate=None, unit="-"),
    dict(product="2,4-D", page=15, crop="general",
         quote="weeds should be small, actively growing; use lower rate when annual weeds "
               "are small (2 to 3 inches tall), higher rate on older and drought-stressed weeds",
         variable="weed height (qualitative)", threshold_in=3.0,
         low_rate=None, high_rate=None, unit="-"),
    dict(product="Trifluralin 60D", page=None, crop="all",
         quote="TRIFLURALIN 60D is a preemergence herbicide that is incorporated into the "
               "soil ... does not control established weeds; broadcast rate is set by soil texture",
         variable="none (applied before weeds emerge; rate set by soil texture)",
         threshold_in=None, low_rate=None, high_rate=None, unit="lb/ac"),
]

# The graded structures that a vision system could actually drive
GRADED = [r for r in LABEL_RULES if r["low_rate"] and r["high_rate"]]
THRESHOLDS_IN = sorted({r["threshold_in"] for r in LABEL_RULES if r["threshold_in"]})


def load():
    rs = list(csv.DictReader(open(os.path.join(OUT, "stageA_per_image.csv"))))
    out = []
    for r in rs:
        if r["env"] != "field" or r["excl_E2"] == "True":
            continue
        if not r["lidar_max_h_cm"]:
            continue
        d = dict(r)
        for k in ("ref_L", "lidar_max_h_cm", "lidar_mean_h_cm", "lidar_foot_cm2"):
            d[k] = float(r[k])
        d["tape_h_cm"] = float(r["tape_h_cm"]) if r["tape_h_cm"] else None
        out.append(d)
    return out


def boot_ci(vals, fn, n=4000):
    vals = np.asarray(vals)
    idx = RNG.integers(0, len(vals), size=(n, len(vals)))
    s = np.array([fn(vals[i]) for i in idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def confusion(true_hi, pred_hi):
    tp = int(np.sum(pred_hi & true_hi))
    tn = int(np.sum(~pred_hi & ~true_hi))
    fp = int(np.sum(pred_hi & ~true_hi))   # over-application
    fn = int(np.sum(~pred_hi & true_hi))   # under-application
    n = len(true_hi)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else float("nan")
    return dict(n=n, TP=tp, TN=tn, FP_over=fp, FN_under=fn,
                accuracy=(tp + tn) / n, precision=prec, recall=rec, f1=f1,
                over_rate=fp / n, under_rate=fn / n)


def main():
    rows = load()
    n = len(rows)
    V = np.array([r["ref_L"] for r in rows])
    H = np.array([r["lidar_max_h_cm"] for r in rows])
    Hm = np.array([r["lidar_mean_h_cm"] for r in rows])
    cls = np.array([r["cls"] for r in rows])
    report = {"n_field_noE2": n}

    # ---------------------------------------------------------------- B0
    b0 = {}
    b0["spearman_V_vs_maxH"] = list(map(float, stats.spearmanr(V, H)))
    b0["spearman_V_vs_meanH"] = list(map(float, stats.spearmanr(V, Hm)))
    b0["pearson_logV_logH"] = list(map(float, stats.pearsonr(np.log(V), np.log(H))))
    tp_rows = [r for r in rows if r["tape_h_cm"]]
    if len(tp_rows) >= 5:
        tv = np.array([r["ref_L"] for r in tp_rows])
        th = np.array([r["tape_h_cm"] for r in tp_rows])
        b0["spearman_V_vs_tapeH"] = list(map(float, stats.spearmanr(tv, th)))
        b0["n_tape"] = len(tp_rows)
    report["B0_volume_as_proxy_for_height"] = b0

    # ---------------------------------------------------------------- B1
    prev = []
    for t_in in THRESHOLDS_IN:
        t_cm = t_in * IN_CM
        hi = H > t_cm
        row = dict(threshold_in=t_in, threshold_cm=round(t_cm, 2),
                   n=n, n_high=int(hi.sum()), n_low=int((~hi).sum()),
                   majority_frac=float(max(hi.mean(), 1 - hi.mean())),
                   crops_high=int((hi & (cls == "crop")).sum()),
                   crops_n=int((cls == "crop").sum()),
                   weeds_high=int((hi & (cls == "weed")).sum()),
                   weeds_n=int((cls == "weed").sum()))
        prev.append(row)
    report["B1_label_threshold_prevalence"] = prev

    # ---------------------------------------------------------------- B2
    pipes = [c[5:] for c in rows[0] if c.startswith("pred_") and rows[0][c]]
    b2 = []
    for t_in in THRESHOLDS_IN:
        t_cm = t_in * IN_CM
        true_hi = H > t_cm
        if true_hi.sum() in (0, n):
            b2.append(dict(threshold_in=t_in, note="degenerate: one class only", n=n,
                           n_high=int(true_hi.sum())))
            continue
        # the ceiling: the best a rule that sees the TRUE volume could do
        for src in ["ref_L"] + ["pred_" + p for p in pipes]:
            vals = []
            ok = True
            for r in rows:
                v = r.get(src)
                if not v:
                    ok = False
                    break
                vals.append(float(v))
            if not ok:
                continue
            x = np.array(vals)
            # leave-one-out volume threshold: chosen on the other n-1 subjects
            pred_hi = np.zeros(n, bool)
            for i in range(n):
                m = np.ones(n, bool); m[i] = False
                cand = np.unique(x[m])
                best, best_thr = -1, cand[0]
                for c in cand:
                    acc = np.mean((x[m] > c) == true_hi[m])
                    if acc > best:
                        best, best_thr = acc, c
                pred_hi[i] = x[i] > best_thr
            c = confusion(true_hi, pred_hi)
            c["threshold_in"] = t_in
            c["predictor"] = "GROUND-TRUTH VOLUME (ceiling)" if src == "ref_L" else src[5:]
            base = float(max(true_hi.mean(), 1 - true_hi.mean()))
            c["majority_baseline"] = base
            c["gain_over_baseline"] = c["accuracy"] - base
            lo, hi_ci = boot_ci((pred_hi == true_hi).astype(float), np.mean)
            c["acc_ci95"] = [lo, hi_ci]
            b2.append(c)
    report["B2_label_band_classification"] = b2

    # ---------------------------------------------------------------- B3
    # sample tertiles of TRUE volume -> small / medium / large (data-driven,
    # explicitly NOT an agronomic band)
    q = np.percentile(V, [100 / 3, 200 / 3])
    true_cat = np.digitize(V, q)
    b3 = []
    for p in pipes:
        vals = [r.get("pred_" + p) for r in rows]
        if not all(vals):
            continue
        x = np.array([float(v) for v in vals])
        pred_cat = np.zeros(n, int)
        for i in range(n):
            m = np.ones(n, bool); m[i] = False
            qq = np.percentile(x[m], [100 / 3, 200 / 3])
            pred_cat[i] = int(np.digitize(x[i], qq))
        exact = float(np.mean(pred_cat == true_cat))
        within1 = float(np.mean(np.abs(pred_cat - true_cat) <= 1))
        kappa_obs = exact
        kappa_exp = float(sum((np.mean(true_cat == k) * np.mean(pred_cat == k)) for k in range(3)))
        kappa = (kappa_obs - kappa_exp) / (1 - kappa_exp) if kappa_exp < 1 else float("nan")
        cm = [[int(np.sum((true_cat == a) & (pred_cat == b))) for b in range(3)] for a in range(3)]
        lo, hi_ci = boot_ci((pred_cat == true_cat).astype(float), np.mean)
        b3.append(dict(pipeline=p, exact=exact, exact_ci95=[lo, hi_ci], within_one=within1,
                       kappa=kappa, chance=1 / 3.0, confusion=cm))
    b3.sort(key=lambda d: -d["exact"])
    report["B3_tertile_categories"] = dict(cut_L=[float(q[0]), float(q[1])], results=b3)

    # ---------------------------------------------------------------- B4
    # Label-legal two-band dosing at the 6 inch glyphosate threshold, on the
    # per-plant footprint each plant actually occupies.
    b4 = []
    t_cm = 6.0 * IN_CM
    true_hi = H > t_cm
    area = np.array([r["lidar_foot_cm2"] for r in rows]) / 1e4   # m^2
    for rule in GRADED:
        if rule["threshold_in"] != 6.0:
            continue
        lo_r, hi_r = rule["low_rate"], rule["high_rate"]
        uniform = float(np.sum(hi_r * area))                 # blanket high rate
        ideal = float(np.sum(np.where(true_hi, hi_r, lo_r) * area))
        row = dict(product=rule["product"], page=rule["page"], crop=rule["crop"],
                   unit=rule["unit"], low_rate=lo_r, high_rate=hi_r,
                   rate_ratio=hi_r / lo_r,
                   uniform_total=uniform, perfect_banding_total=ideal,
                   max_possible_saving_pct=100 * (1 - ideal / uniform))
        for p in pipes:
            vals = [r.get("pred_" + p) for r in rows]
            if not all(vals):
                continue
            x = np.array([float(v) for v in vals])
            pred_hi = np.zeros(n, bool)
            for i in range(n):
                m = np.ones(n, bool); m[i] = False
                cand = np.unique(x[m])
                accs = [np.mean((x[m] > c) == true_hi[m]) for c in cand]
                pred_hi[i] = x[i] > cand[int(np.argmax(accs))]
            applied = np.where(pred_hi, hi_r, lo_r) * area
            need = np.where(true_hi, hi_r, lo_r) * area
            row["saving_pct_" + p] = float(100 * (1 - applied.sum() / uniform))
            row["under_applied_plants_" + p] = int(np.sum(pred_hi < true_hi))
            row["under_applied_area_frac_" + p] = float(
                np.sum(area[pred_hi < true_hi]) / np.sum(area))
            row["rate_deviation_L1_" + p] = float(np.sum(np.abs(applied - need)) / np.sum(need))
        b4.append(row)
    report["B4_label_legal_banded_dosing"] = b4

    # continuous dose-proportional-to-volume, for contrast with the banded rule
    cont = {}
    cont["note"] = ("dose proportional to estimated volume, clipped to the label's own "
                    "low and high rate; no label in Labels/ authorises a continuous rate")
    for rule in GRADED:
        if rule["threshold_in"] != 6.0:
            continue
        lo_r, hi_r = rule["low_rate"], rule["high_rate"]
        uniform = float(np.sum(hi_r * area))
        key = f"{rule['product']}_p{rule['page']}"
        d = {}
        for p in pipes:
            vals = [r.get("pred_" + p) for r in rows]
            if not all(vals):
                continue
            x = np.array([float(v) for v in vals])
            # map volume onto [lo,hi] linearly between the sample's 10th/90th pct
            a, b = np.percentile(x, [10, 90])
            frac = np.clip((x - a) / (b - a), 0, 1)
            applied = (lo_r + frac * (hi_r - lo_r)) * area
            d["saving_pct_" + p] = float(100 * (1 - applied.sum() / uniform))
        cont[key] = d
    report["B4b_continuous_rate_for_contrast"] = cont

    report["label_rules"] = LABEL_RULES
    json.dump(report, open(os.path.join(OUT, "stageB_application.json"), "w"), indent=1)

    # flat CSV of the headline classification table
    with open(os.path.join(OUT, "stageB_band_classification.csv"), "w", newline="") as fh:
        keys = ["threshold_in", "predictor", "n", "TP", "TN", "FP_over", "FN_under",
                "accuracy", "majority_baseline", "gain_over_baseline",
                "precision", "recall", "f1", "over_rate", "under_rate"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in b2:
            if "accuracy" in r:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in r.items() if k in keys})
    print("wrote results/appl/stageB_application.json, stageB_band_classification.csv")
    return report


if __name__ == "__main__":
    rep = main()
    print("\nB1 prevalence at label thresholds:")
    for r in rep["B1_label_threshold_prevalence"]:
        print("  %.1f in (%.1f cm): high=%2d low=%2d  majority=%.0f%%  crops_high=%d/%d weeds_high=%d/%d"
              % (r["threshold_in"], r["threshold_cm"], r["n_high"], r["n_low"],
                 100 * r["majority_frac"], r["crops_high"], r["crops_n"],
                 r["weeds_high"], r["weeds_n"]))
