"""
Stage A: volume-estimation accuracy of every pipeline against the 3D-scanner
reference, over the complete photo+scan dataset.

Builds  results/appl/stageA_per_image.csv   one row per image, every pipeline
        results/appl/stageA_metrics.csv     one row per pipeline x stratum
        results/appl/stageA_summary.md

Design notes that matter for reading the numbers:

* The reference ("ground truth") is the frozen LiDAR height-field volume,
  ref_heightfield_L, computed by src/mesh_plant_volume.py from the iPhone
  Pro LiDAR mesh.  Units: litres (1 L = 1 dm^3 = 1000 cm^3).
* Every image pipeline returns a volume on an ARBITRARY multiplicative scale
  (the HSV mask over-covers the plant ~11x, the depth anchor sets its own
  origin).  A raw litre value therefore cannot be differenced against the
  reference.  Absolute error is only defined after a scale constant k is
  fitted, and the fit must not see the subject it is scoring, so k is fitted
  LEAVE-ONE-OUT as the geometric mean of ref/raw over the OTHER subjects of
  the same stratum.  This is the estimator already used in
  experiments/holdout_volume_prediction.py.
* Errors in this problem are multiplicative (they scale with plant size), so
  the log domain carries the defensible statistics; litre-domain MAE/RMSE are
  reported too but are dominated by the largest subjects.
"""
import csv, json, math, os
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- pipelines
# name -> (raw column in track1_raw.csv, short description)
PIPES = [
    ("M3D-HSV-SUP",   "raw_M3D-HSV-SUP",   "Metric3D depth + HSV mask + support anchor (pre-registered)"),
    ("M3D-HSV-MED",   "raw_M3D-HSV-MED",   "Metric3D depth + HSV mask + median anchor"),
    ("ZOE-HSV-SUP",   "raw_ZOE-HSV-SUP",   "ZoeDepth + HSV mask + support anchor"),
    ("DAV2I-HSV-SUP", "raw_DAV2I-HSV-SUP", "Depth-Anything-V2 metric indoor + HSV"),
    ("DAV2O-HSV-SUP", "raw_DAV2O-HSV-SUP", "Depth-Anything-V2 metric outdoor + HSV"),
    ("M3D-EXG-SUP",   "raw_M3D-EXG-SUP",   "Metric3D + excess-green index mask"),
    ("M3D-EXGR-SUP",  "raw_M3D-EXGR-SUP",  "Metric3D + ExG-ExR index mask"),
    ("M3D-CIVE-SUP",  "raw_M3D-CIVE-SUP",  "Metric3D + CIVE index mask"),
    ("M3D-SAM2-SUP",  "raw_M3D-SAM2-SUP",  "Metric3D + SAM2 prompted mask"),
    ("DAV2R-HSV-DSC", "raw_DAV2R-HSV-DSC", "relative depth, disparity-scale anchor"),
    ("DAV2R-HSV-DAF", "raw_DAV2R-HSV-DAF", "relative depth, affine-fit anchor"),
    ("AREA-HSV",      "raw_AREA-HSV",      "mask area only, no depth (baseline)"),
    ("ALLO-HSV",      "raw_ALLO-HSV",      "allometric area^1.5, no depth (baseline)"),
    ("AREA-EXG",      "raw_AREA-EXG",      "ExG mask area only, no depth"),
    ("ALLO-EXG",      "raw_ALLO-EXG",      "ExG area^1.5, no depth"),
]

# E2 pre-registered reference-failure exclusions (PREREGISTRATION.md sec.9 D6).
# These were declared against the S5 confirmatory sample only; S4 re-uses some of
# the same label strings ("plant 5") for different physical subjects, so the
# session must be part of the key.
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


def fnum(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- load
rows = list(csv.DictReader(open(os.path.join(ROOT, "results/benchmark/track1_raw.csv"))))

# LiDAR canopy heights / footprint (32 field subjects)
hgt = {}
for r in csv.DictReader(open(os.path.join(ROOT, "results/dataset/depth_snr_backbones.csv"))):
    hgt[r["subject_id"]] = r

# tape record (manual measurement) keyed by label, session S5
tape = {}
for r in csv.DictReader(open(os.path.join(ROOT, "results/dataset/inventory.csv"))):
    key = (r["session"], r["label"].strip().lower())
    tape[key] = r

subjects = []
for r in rows:
    ref = fnum(r["ref_heightfield_L"])
    if ref is None or ref <= 0:
        continue
    lab = r["label"].strip().lower()
    inv = tape.get((r["session"], lab), {})
    h = hgt.get(r["subject_id"], {})
    s = {
        "subject_id": r["subject_id"],
        "session": r["session"],
        "label": r["label"],
        "cls": r["subject_class"],
        "env": r["environment"],
        "tier": r["tier"],
        "ref_L": ref,
        "excl_E2": (r["session"], lab) in E2,
        "lidar_mean_h_cm": fnum(h.get("lidar_mean_h_cm")),
        "lidar_max_h_cm": fnum(h.get("lidar_max_h_cm")),
        "lidar_foot_cm2": fnum(h.get("lidar_footprint_cm2")),
        "tape_h_cm": fnum(inv.get("tape_height_cm")),
        "tape_w_cm": fnum(inv.get("tape_width_cm")),
        "maskok_hsv": r.get("maskok_hsv") == "True",
    }
    for name, col, _ in PIPES:
        s["raw_" + name] = fnum(r.get(col))
    subjects.append(s)

print(f"loaded {len(subjects)} photo+scan subjects")


# ---------------------------------------------------------------- strata
def stratum(members, name):
    return {"name": name, "ids": [s["subject_id"] for s in members]}


def pick(pred):
    return [s for s in subjects if pred(s)]


STRATA = {
    "all":             pick(lambda s: True),
    "all_noE2":        pick(lambda s: not s["excl_E2"]),
    "field_noE2":      pick(lambda s: s["env"] == "field" and not s["excl_E2"]),
    "field_crops":     pick(lambda s: s["env"] == "field" and s["cls"] == "crop" and not s["excl_E2"]),
    "field_weeds":     pick(lambda s: s["env"] == "field" and s["cls"] == "weed" and not s["excl_E2"]),
    "indoor":          pick(lambda s: s["env"] != "field"),
}
for k, v in STRATA.items():
    print(f"  {k:14s} n={len(v)}")


# ---------------------------------------------------------------- calibration
def loo_scale_preds(members, key):
    """Leave-one-out multiplicative calibration.  Returns {subject_id: pred_L}.

    k_i = geomean_{j != i} (ref_j / raw_j);  pred_i = k_i * raw_i
    """
    usable = [s for s in members if s["raw_" + key] is not None and s["raw_" + key] > 0]
    if len(usable) < 3:
        return {}
    lr = {s["subject_id"]: math.log(s["ref_L"] / s["raw_" + key]) for s in usable}
    tot = sum(lr.values())
    n = len(usable)
    out = {}
    for s in usable:
        k = math.exp((tot - lr[s["subject_id"]]) / (n - 1))
        out[s["subject_id"]] = k * s["raw_" + key]
    return out


# ---------------------------------------------------------------- metrics
def metrics(pred, obs):
    """pred, obs: 1-D arrays of positive litre values."""
    pred = np.asarray(pred, float)
    obs = np.asarray(obs, float)
    n = len(obs)
    err = pred - obs
    lr = np.log(pred / obs)               # log accuracy ratio
    out = {"n": n}
    # litre-domain
    out["MAE_L"] = float(np.mean(np.abs(err)))
    out["RMSE_L"] = float(np.sqrt(np.mean(err ** 2)))
    out["bias_L"] = float(np.mean(err))
    out["medAE_L"] = float(np.median(np.abs(err)))
    # relative, bounded / robust
    out["SMAPE_pct"] = float(np.mean(200 * np.abs(err) / (np.abs(pred) + np.abs(obs))))
    out["MAPE_pct"] = float(np.mean(100 * np.abs(err) / obs))
    # log-domain (the defensible core for multiplicative error)
    out["median_fold"] = float(np.exp(np.median(np.abs(lr))))
    out["MSA_pct"] = float(100 * (np.exp(np.median(np.abs(lr))) - 1))   # median symmetric accuracy
    out["geom_bias"] = float(np.exp(np.mean(lr)))                        # multiplicative bias
    out["RMSLE"] = float(np.sqrt(np.mean(lr ** 2)))
    out["within_1.5x"] = float(np.mean(np.abs(lr) < math.log(1.5)))
    out["within_2x"] = float(np.mean(np.abs(lr) < math.log(2.0)))
    # agreement / association
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    out["R2"] = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    lp, lo = np.log(pred), np.log(obs)
    ss_res_l = float(np.sum((lp - lo) ** 2))
    ss_tot_l = float(np.sum((lo - lo.mean()) ** 2))
    out["R2_log"] = 1 - ss_res_l / ss_tot_l if ss_tot_l > 0 else float("nan")
    if n >= 3:
        out["pearson_log"] = float(stats.pearsonr(lp, lo)[0])
        rho, p = stats.spearmanr(pred, obs)
        out["spearman"] = float(rho)
        out["spearman_p"] = float(p)
        # Lin's concordance correlation coefficient, log domain
        sp, so = lp.std(ddof=0), lo.std(ddof=0)
        cov = float(np.mean((lp - lp.mean()) * (lo - lo.mean())))
        denom = sp ** 2 + so ** 2 + (lp.mean() - lo.mean()) ** 2
        out["CCC_log"] = float(2 * cov / denom) if denom > 0 else float("nan")
        # Bland-Altman on log ratio -> multiplicative limits of agreement
        m, sd = float(np.mean(lr)), float(np.std(lr, ddof=1))
        out["BA_mean_ratio"] = float(np.exp(m))
        out["BA_loa_lo"] = float(np.exp(m - 1.96 * sd))
        out["BA_loa_hi"] = float(np.exp(m + 1.96 * sd))
        # Proportional bias.  The size axis is the Bland-Altman MEAN of the two
        # log measurements, not log(obs): regressing the difference on one of
        # the two measurements is biased negative because that measurement
        # appears on both sides of the regression.
        ba_mean = 0.5 * (lp + lo)
        out["BA_trend_rho"] = float(stats.spearmanr(lr, ba_mean)[0])
        out["BA_trend_p"] = float(stats.spearmanr(lr, ba_mean)[1])
        # does |error| grow with plant size?  same axis, same reason
        out["errsize_rho"] = float(stats.spearmanr(np.abs(lr), ba_mean)[0])
        out["errsize_p"] = float(stats.spearmanr(np.abs(lr), ba_mean)[1])
        # size measured by the INDEPENDENT reference only, for the record
        out["errsize_rho_vs_ref"] = float(stats.spearmanr(np.abs(lr), lo)[0])
    return out


# ---------------------------------------------------------------- run
per_image = {s["subject_id"]: dict(s) for s in subjects}
metric_rows = []

for sname, members in STRATA.items():
    for pname, _, _ in PIPES:
        preds = loo_scale_preds(members, pname)
        if len(preds) < 5:
            continue
        ids = sorted(preds)
        p = [preds[i] for i in ids]
        o = [per_image[i]["ref_L"] for i in ids]
        m = metrics(p, o)
        m["pipeline"] = pname
        m["stratum"] = sname
        metric_rows.append(m)
        if sname == "field_noE2":
            for i in ids:
                per_image[i]["pred_" + pname] = preds[i]
            # The three E2 subjects are excluded from the calibration set but are
            # still shown in the per-image table, predicted with the constant
            # fitted on the other field subjects -- a genuine out-of-sample value.
            k = math.exp(float(np.mean([math.log(per_image[i]["ref_L"] / per_image[i]["raw_" + pname])
                                        for i in ids])))
            for s2 in subjects:
                if s2["env"] == "field" and s2["excl_E2"]:
                    raw = s2["raw_" + pname]
                    if raw and raw > 0:
                        per_image[s2["subject_id"]]["pred_" + pname] = k * raw
        if sname == "indoor":
            for i in ids:
                per_image[i].setdefault("pred_" + pname, preds[i])

# reference-vs-reference ceiling: LiDAR volume against the tape envelope volume
tape_rows = [s for s in subjects
             if s["tape_h_cm"] and s["tape_w_cm"] and not s["excl_E2"] and s["env"] == "field"]
ceiling = None
if len(tape_rows) >= 5:
    # tape envelope = half-ellipsoid of revolution: (2/3) pi a^2 h, a = w/2
    tv = [(2.0 / 3.0) * math.pi * (s["tape_w_cm"] / 2.0) ** 2 * s["tape_h_cm"] / 1000.0
          for s in tape_rows]
    lv = [s["ref_L"] for s in tape_rows]
    # calibrate the tape envelope onto the LiDAR scale the same LOO way
    lr = [math.log(l / t) for l, t in zip(lv, tv)]
    tot, n = sum(lr), len(lr)
    tp = [math.exp((tot - lr[i]) / (n - 1)) * tv[i] for i in range(n)]
    ceiling = metrics(tp, lv)
    ceiling["pipeline"] = "REFERENCE-CEILING (tape envelope vs LiDAR)"
    ceiling["stratum"] = "field_noE2"
    metric_rows.append(ceiling)

# ---------------------------------------------------------------- write
cols = ["subject_id", "session", "label", "cls", "env", "tier", "excl_E2", "maskok_hsv",
        "ref_L", "lidar_mean_h_cm", "lidar_max_h_cm", "lidar_foot_cm2",
        "tape_h_cm", "tape_w_cm"]
cols += ["raw_" + p for p, _, _ in PIPES]
cols += ["pred_" + p for p, _, _ in PIPES]
with open(os.path.join(OUT, "stageA_per_image.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for sid in sorted(per_image, key=lambda x: (per_image[x]["session"], x)):
        w.writerow(per_image[sid])

mcols = ["stratum", "pipeline", "n", "MAE_L", "RMSE_L", "medAE_L", "bias_L", "geom_bias",
         "median_fold", "MSA_pct", "SMAPE_pct", "MAPE_pct", "RMSLE",
         "within_1.5x", "within_2x", "R2", "R2_log", "pearson_log", "CCC_log",
         "spearman", "spearman_p", "BA_mean_ratio", "BA_loa_lo", "BA_loa_hi",
         "BA_trend_rho", "BA_trend_p", "errsize_rho", "errsize_p",
         "errsize_rho_vs_ref"]
with open(os.path.join(OUT, "stageA_metrics.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=mcols, extrasaction="ignore")
    w.writeheader()
    for r in metric_rows:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

json.dump({"strata_n": {k: len(v) for k, v in STRATA.items()},
           "metrics": metric_rows},
          open(os.path.join(OUT, "stageA_metrics.json"), "w"), indent=1)

print("\nwrote results/appl/stageA_per_image.csv, stageA_metrics.csv/.json")
