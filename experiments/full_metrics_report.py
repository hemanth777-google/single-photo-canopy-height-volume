"""
Complete metric panel for every pipeline the project has evaluated, per subject
and per stratum, for the meeting report.

Adds to experiments/volume_accuracy_full.py:
  * the two learned (DINOv2) stacks, rebuilt from results/feature_cache
  * agronomy-standard accuracy statistics expressed as percentages
    (normalised root mean squared error, Willmott's index of agreement,
     Nash-Sutcliffe efficiency, ratio of performance to deviation, and
     ratio of performance to interquartile range)
  * bootstrap confidence intervals on the headline statistics
  * Steiger tests of every pipeline against the pre-registered one
  * a crop / weed split of every statistic
  * class-disjoint splits for the learned stacks, where the leakage shows

Writes results/appl/full_metrics.json and full_metrics.csv
"""
import csv, json, math, os, sys
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "appl")
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(20260907)
NBOOT = 4000

# ---------------------------------------------------------------- pipelines
GEOM = [
    ("P1",  "M3D-HSV-SUP",   "raw_M3D-HSV-SUP",   "Metric3D v2", "HSV colour box", "support-surface anchor", "pre-registered pipeline"),
    ("P2",  "M3D-HSV-MED",   "raw_M3D-HSV-MED",   "Metric3D v2", "HSV colour box", "median-depth anchor", ""),
    ("P3",  "ZOE-HSV-SUP",   "raw_ZOE-HSV-SUP",   "ZoeDepth", "HSV colour box", "support-surface anchor", ""),
    ("P4",  "DAV2I-HSV-SUP", "raw_DAV2I-HSV-SUP", "Depth Anything V2 metric, indoor", "HSV colour box", "support-surface anchor", ""),
    ("P5",  "DAV2O-HSV-SUP", "raw_DAV2O-HSV-SUP", "Depth Anything V2 metric, outdoor", "HSV colour box", "support-surface anchor", ""),
    ("P6",  "M3D-EXG-SUP",   "raw_M3D-EXG-SUP",   "Metric3D v2", "excess green index", "support-surface anchor", ""),
    ("P7",  "M3D-EXGR-SUP",  "raw_M3D-EXGR-SUP",  "Metric3D v2", "excess green minus excess red", "support-surface anchor", ""),
    ("P8",  "M3D-CIVE-SUP",  "raw_M3D-CIVE-SUP",  "Metric3D v2", "colour index of vegetation extraction", "support-surface anchor", ""),
    ("P9",  "M3D-SAM2-SUP",  "raw_M3D-SAM2-SUP",  "Metric3D v2", "Segment Anything 2, prompted", "support-surface anchor", ""),
    ("P10", "DAV2R-HSV-DSC", "raw_DAV2R-HSV-DSC", "Depth Anything V2 relative", "HSV colour box", "disparity-scale anchor", ""),
    ("P11", "DAV2R-HSV-DAF", "raw_DAV2R-HSV-DAF", "Depth Anything V2 relative", "HSV colour box", "disparity affine fit", ""),
    ("P12", "AREA-HSV",      "raw_AREA-HSV",      "none", "HSV colour box", "not applicable", "mask area only"),
    ("P13", "ALLO-HSV",      "raw_ALLO-HSV",      "none", "HSV colour box", "not applicable", "area to the power 1.5"),
    ("P14", "AREA-EXG",      "raw_AREA-EXG",      "none", "excess green index", "not applicable", "mask area only"),
    ("P15", "ALLO-EXG",      "raw_ALLO-EXG",      "none", "excess green index", "not applicable", "area to the power 1.5"),
]
# Pipelines that apply the REFERENCE operator to the image (crop to 0.45 m around
# the target, 2 cm height floor, 1 cm grid keeping the tallest point per cell,
# centre-blob isolation). Raw volumes come from experiments/matched_operator_volume.py.
MATCHED = [
    ("P18", "M3D-EXGR-MED-MATCHED", "V|metric3d|exgr|median|matched",
     "Metric3D v2", "excess green minus excess red", "median-depth anchor",
     "reference operator applied to the image"),
    ("P19", "ZOE-EXGR-MED-MATCHED", "V|zoedepth|exgr|median|matched",
     "ZoeDepth", "excess green minus excess red", "median-depth anchor",
     "reference operator applied to the image"),
    ("P20", "M3D-HSV-MED-MATCHED", "V|metric3d|hsv|median|matched",
     "Metric3D v2", "HSV colour box", "median-depth anchor",
     "reference operator applied to the image"),
]

LEARNED = [
    ("P16", "DINO-CLS",  "cls",    "none, learned features", "none", "not applicable", "DINOv2 class token, ridge regression"),
    ("P17", "DINO-MASK", "masked", "none, learned features", "HSV colour box", "not applicable", "DINOv2 masked patch tokens, ridge regression"),
]
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}
INCUMBENT = "M3D-HSV-SUP"


def fnum(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- load
hgt = {r["subject_id"]: r for r in
       csv.DictReader(open(os.path.join(ROOT, "results/dataset/depth_snr_backbones.csv")))}
inv = {(r["session"], r["label"].strip().lower()): r for r in
       csv.DictReader(open(os.path.join(ROOT, "results/dataset/inventory.csv")))}

subjects = []
for r in csv.DictReader(open(os.path.join(ROOT, "results/benchmark/track1_raw.csv"))):
    ref = fnum(r["ref_heightfield_L"])
    if not ref or ref <= 0:
        continue
    lab = r["label"].strip().lower()
    h = hgt.get(r["subject_id"], {})
    iv = inv.get((r["session"], lab), {})
    s = dict(sid=r["subject_id"], session=r["session"], label=r["label"],
             cls=r["subject_class"], env=r["environment"],
             ref=ref, excl=(r["session"], lab) in E2,
             dino_key=r.get("_dino_key", "").strip(),
             maxh=fnum(h.get("lidar_max_h_cm")), meanh=fnum(h.get("lidar_mean_h_cm")),
             foot=fnum(h.get("lidar_footprint_cm2")),
             tape_h=fnum(iv.get("tape_height_cm")), tape_w=fnum(iv.get("tape_width_cm")))
    for _, name, col, *_ in GEOM:
        s["raw_" + name] = fnum(r.get(col))
    subjects.append(s)
# merge the matched-operator volumes in, keyed by subject
mo_path = os.path.join(OUT, "matched_operator_raw.json")
if os.path.exists(mo_path):
    mo = {r["subject_id"]: r for r in json.load(open(mo_path))}
    for s in subjects:
        src = mo.get(s["sid"], {})
        for _, name, col, *_ in MATCHED:
            s["raw_" + name] = fnum(src.get(col))
    GEOM.extend([(pid, name, col, d, sg, a, nt)
                 for pid, name, col, d, sg, a, nt in MATCHED])
    print(f"merged matched-operator volumes for {len(mo)} subjects "
          f"({len(MATCHED)} extra pipelines)")
else:
    print("matched_operator_raw.json not found; skipping those pipelines")

print(f"loaded {len(subjects)} photo+scan subjects")

# DINOv2 features from cache
CACHE = os.path.join(ROOT, "results", "feature_cache")
for s in subjects:
    s["feat"] = {}
    f = os.path.join(CACHE, f"{s['dino_key']}_dinov2.npz")
    if s["dino_key"] and os.path.exists(f):
        z = np.load(f)
        s["feat"] = {k: z[k] for k in z.files}
have = sum(1 for s in subjects if s["feat"])
print(f"DINOv2 features cached for {have}/{len(subjects)} subjects")

STRATA = {
    "field_noE2":  [s for s in subjects if s["env"] == "field" and not s["excl"]],
    "field_crops": [s for s in subjects if s["env"] == "field" and not s["excl"] and s["cls"] == "crop"],
    "field_weeds": [s for s in subjects if s["env"] == "field" and not s["excl"] and s["cls"] == "weed"],
    "indoor":      [s for s in subjects if s["env"] != "field"],
    "all_noE2":    [s for s in subjects if not s["excl"]],
}
for k, v in STRATA.items():
    print(f"  {k:13s} n={len(v)}")


# ---------------------------------------------------------------- predictions
def loo_scale(members, name):
    """Leave-one-out geometric-mean scale calibration for a geometric pipeline."""
    ok = [s for s in members if s.get("raw_" + name) and s["raw_" + name] > 0]
    if len(ok) < 4:
        return {}
    lr = {s["sid"]: math.log(s["ref"] / s["raw_" + name]) for s in ok}
    tot, n = sum(lr.values()), len(ok)
    return {s["sid"]: math.exp((tot - lr[s["sid"]]) / (n - 1)) * s["raw_" + name] for s in ok}


def loo_dino(members, pooling):
    from src.feature_regress import loo_predict
    ok = [s for s in members if pooling in s["feat"]]
    if len(ok) < 6:
        return {}
    X = np.array([s["feat"][pooling] for s in ok], float)
    y = np.log(np.array([s["ref"] for s in ok], float))
    p = loo_predict(X, y)
    return {s["sid"]: float(math.exp(v)) for s, v in zip(ok, p)}


PRED = {}   # (stratum, pipeline) -> {sid: litres}
for st, members in STRATA.items():
    for _, name, *_ in GEOM:
        PRED[(st, name)] = loo_scale(members, name)
    for _, name, pooling, *_ in LEARNED:
        PRED[(st, name)] = loo_dino(members, pooling)
    print(f"  predictions built for {st}")


# ---------------------------------------------------------------- metrics
def boot(vals, fn, n=NBOOT):
    v = np.asarray(vals, float)
    if len(v) < 4:
        return [float("nan")] * 2
    idx = RNG.integers(0, len(v), size=(n, len(v)))
    s = np.array([fn(v[i]) for i in idx])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def panel(pred, obs):
    p, o = np.asarray(pred, float), np.asarray(obs, float)
    n = len(o)
    err = p - o
    lr = np.log(p / o)
    ape = 100 * np.abs(err) / o
    out = {"n": n}
    # absolute, in litres
    out["MAE_L"] = float(np.mean(np.abs(err)))
    out["RMSE_L"] = float(np.sqrt(np.mean(err ** 2)))
    out["bias_L"] = float(np.mean(err))
    # percentage forms
    out["nRMSE_pct"] = float(100 * out["RMSE_L"] / o.mean())
    out["nMAE_pct"] = float(100 * out["MAE_L"] / o.mean())
    out["MAPE_pct"] = float(np.mean(ape))
    out["MdAPE_pct"] = float(np.median(ape))
    out["MPE_pct"] = float(np.mean(100 * err / o))          # signed
    out["SMAPE_pct"] = float(np.mean(200 * np.abs(err) / (np.abs(p) + np.abs(o))))
    # multiplicative
    out["median_fold"] = float(np.exp(np.median(np.abs(lr))))
    out["MSA_pct"] = float(100 * (np.exp(np.median(np.abs(lr))) - 1))
    out["RMSLE"] = float(np.sqrt(np.mean(lr ** 2)))
    out["within_25pct"] = float(100 * np.mean(ape <= 25))
    out["within_50pct"] = float(100 * np.mean(ape <= 50))
    out["within_1p5x_pct"] = float(100 * np.mean(np.abs(lr) < math.log(1.5)))
    out["within_2x_pct"] = float(100 * np.mean(np.abs(lr) < math.log(2.0)))
    out["over_pct"] = float(100 * np.mean(err > 0))
    out["sign_p"] = float(stats.binomtest(int(np.sum(err > 0)), n, 0.5).pvalue)
    # agreement / association
    sse, sst = float(np.sum(err ** 2)), float(np.sum((o - o.mean()) ** 2))
    out["R2_NSE"] = 1 - sse / sst if sst > 0 else float("nan")
    lp, lo = np.log(p), np.log(o)
    sse_l = float(np.sum((lp - lo) ** 2)); sst_l = float(np.sum((lo - lo.mean()) ** 2))
    out["R2_log"] = 1 - sse_l / sst_l if sst_l > 0 else float("nan")
    den = float(np.sum((np.abs(p - o.mean()) + np.abs(o - o.mean())) ** 2))
    out["willmott_d"] = 1 - sse / den if den > 0 else float("nan")
    out["RPD"] = float(o.std(ddof=1) / out["RMSE_L"]) if out["RMSE_L"] > 0 else float("nan")
    iqr = float(np.percentile(o, 75) - np.percentile(o, 25))
    out["RPIQ"] = float(iqr / out["RMSE_L"]) if out["RMSE_L"] > 0 else float("nan")
    if n >= 4:
        rho, pv = stats.spearmanr(p, o)
        out["spearman"] = float(rho); out["spearman_p"] = float(pv)
        z = np.arctanh(np.clip(rho, -.999999, .999999)); se = 1 / math.sqrt(n - 3)
        out["spearman_ci"] = [float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))]
        out["pearson_log"] = float(stats.pearsonr(lp, lo)[0])
        cov = float(np.mean((lp - lp.mean()) * (lo - lo.mean())))
        d = lp.var() + lo.var() + (lp.mean() - lo.mean()) ** 2
        out["CCC_log"] = float(2 * cov / d) if d > 0 else float("nan")
        m, sd = float(lr.mean()), float(lr.std(ddof=1))
        out["LoA_lo"] = float(math.exp(m - 1.96 * sd))
        out["LoA_hi"] = float(math.exp(m + 1.96 * sd))
        ba = 0.5 * (lp + lo)
        out["propbias_rho"] = float(stats.spearmanr(lr, ba)[0])
        out["propbias_p"] = float(stats.spearmanr(lr, ba)[1])
        out["errsize_rho"] = float(stats.spearmanr(np.abs(lr), ba)[0])
        out["errsize_p"] = float(stats.spearmanr(np.abs(lr), ba)[1])
        out["median_fold_ci"] = boot(np.abs(lr), lambda v: math.exp(np.median(v)))
        out["MdAPE_ci"] = boot(ape, np.median)
        out["within_2x_ci"] = boot((np.abs(lr) < math.log(2.0)).astype(float),
                                   lambda v: 100 * v.mean())
    return out


def steiger(r12, r13, r23, n):
    """Compare two dependent correlations sharing variable 1. Returns p."""
    if n < 10 or any(abs(x) >= .999 for x in (r12, r13, r23)):
        return float("nan")
    z1, z2 = np.arctanh(r12), np.arctanh(r13)
    rm2 = (r12 ** 2 + r13 ** 2) / 2
    f = (1 - r23) / (2 * (1 - rm2))
    f = min(f, 1.0)
    h = (1 - f * rm2) / (1 - rm2)
    z = (z1 - z2) * math.sqrt((n - 3) / (2 * (1 - r23) * h))
    return float(2 * (1 - stats.norm.cdf(abs(z))))


ALL = [(pid, name) for pid, name, *_ in GEOM] + [(pid, name) for pid, name, *_ in LEARNED]
rows = []
for st, members in STRATA.items():
    byid = {s["sid"]: s for s in members}
    inc = PRED.get((st, INCUMBENT), {})
    for pid, name in ALL:
        pr = PRED.get((st, name), {})
        ids = sorted(pr)
        if len(ids) < 5:
            continue
        p = [pr[i] for i in ids]
        o = [byid[i]["ref"] for i in ids]
        m = panel(p, o)
        m.update(pipeline=name, pid=pid, stratum=st)
        shared = [i for i in ids if i in inc]
        if name != INCUMBENT and len(shared) >= 10:
            a = np.array([pr[i] for i in shared]); b = np.array([inc[i] for i in shared])
            r = np.array([byid[i]["ref"] for i in shared])
            m["steiger_p_vs_prereg"] = steiger(stats.spearmanr(a, r)[0],
                                               stats.spearmanr(b, r)[0],
                                               stats.spearmanr(a, b)[0], len(shared))
        rows.append(m)
    print(f"  metrics done for {st}")

# ---- class-disjoint splits for the learned stacks -------------------------
disjoint = []
try:
    from src.feature_regress import split_predict
    fld = STRATA["field_noE2"]
    for pid, name, pooling, *_ in LEARNED:
        ok = [s for s in fld if pooling in s["feat"]]
        X = np.array([s["feat"][pooling] for s in ok], float)
        y = np.log(np.array([s["ref"] for s in ok], float))
        cls = np.array([s["cls"] for s in ok])
        for tr_name, te_name in (("crop", "weed"), ("weed", "crop")):
            tr = np.where(cls == tr_name)[0]; te = np.where(cls == te_name)[0]
            if len(tr) < 6 or len(te) < 4:
                continue
            yp, _ = split_predict(X, y, tr, te)
            m = panel(np.exp(yp), np.exp(y[te]))
            m.update(pipeline=name, pid=pid,
                     stratum=f"train {tr_name}s, test {te_name}s")
            disjoint.append(m)
        print(f"  class-disjoint split done for {name}")
except Exception as exc:                              # pragma: no cover
    print("class-disjoint split skipped:", exc)

# ---- capture time, and ONE continuous number per class --------------------
# Hemanth, 2026-09-12: "rank the plants on timing ... rather than naming same as
# plant 1". The scan titles restart at 1 in every batch, so nine crop labels
# collide. Fix: order every subject by when it was CAPTURED and number the crops
# straight through, so the second batch continues where the first stopped.
#
# The clock is the PHOTO timestamp where one exists (results/newdata/manifest.csv,
# batch S5) and the scan start otherwise (inventory). Photo time is the right
# clock: it is the image the pipeline actually measures, and it leaves batch S5's
# own numbering untouched. The scan clock would swap weed 3 and weed 4, which were
# scanned out of order -- see the note in experiments/newdata_manifest.py.
_scan_at, _photo_at = {}, {}
for _r in csv.DictReader(open(os.path.join(ROOT, "results/dataset/inventory.csv"))):
    _scan_at[_r["subject_id"]] = _r.get("scan_started") or ""
try:
    for _r in csv.DictReader(open(os.path.join(ROOT, "results/newdata/manifest.csv"))):
        _t = (_r.get("scan_title") or "").strip().lower()
        if _t and _r.get("photo_shot_at"):
            _photo_at[("S5", _t)] = _r["photo_shot_at"].replace(" ", "T")
except FileNotFoundError:                             # pragma: no cover
    pass

for s_ in subjects:
    s_["captured_at"] = (_photo_at.get((s_["session"], s_["label"].strip().lower()))
                         or _scan_at.get(s_["sid"], "") or "")

# crops and weeds are numbered in their own sequence; the indoor test objects keep
# their descriptive names (they were never "plant N" and never collided)
for _cls, _stem in (("crop", "plant"), ("weed", "weed")):
    _ordered = sorted([x for x in subjects if x["cls"] == _cls],
                      key=lambda x: (x["captured_at"], x["sid"]))
    for _i, _x in enumerate(_ordered, 1):
        _x["seq_no"] = _i
        _x["seq_name"] = f"{_stem} {_i}"
for s_ in subjects:
    s_.setdefault("seq_no", None)
    s_.setdefault("seq_name", s_["label"].strip())

# ---- the raw tape record, ranges and all ----------------------------------
# inventory.csv stores only the midpoints. The single source is the field record
# in experiments/newdata_manifest.py (Hemanth's sheet, 2026-08-24), which keeps a
# LO and HI reading for height and two canopy widths (top view and side view).
# Weeds 4, 5 and 9 were recorded as a RANGE, not a point: carrying lo/hi is what
# stops "0 to 10 cm" being printed as a bare "5 cm".
try:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location(
        "_nm", os.path.join(ROOT, "experiments", "newdata_manifest.py"))
    _nm = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_nm)
    MEASURED = _nm.MEASURED
except Exception as _exc:                             # pragma: no cover
    print("tape record not loaded:", _exc)
    MEASURED = {}

for s in subjects:
    m = MEASURED.get(s["label"].strip().lower()) if s["session"] == "S5" else None
    s["tape_h_lo"], s["tape_h_hi"] = (m[2], m[3]) if m else (None, None)
    s["tape_wtop_lo"], s["tape_wtop_hi"] = (m[4], m[5]) if m else (None, None)
    s["tape_wside_lo"], s["tape_wside_hi"] = (m[6], m[7]) if m else (None, None)
    s["tape_note"] = (m[8] if m else "") or ""
    s["tape_w_side"] = ((m[6] + m[7]) / 2.0
                        if m and m[6] is not None and m[7] is not None else None)

# ---- tape-measure envelope volume, per subject ----------------------------
# The manual measurement: two tape widths and a height, read as a half-ellipsoid
# of revolution, (2/3) pi a^2 h with a = w/2. Same formula as the reference
# ceiling in experiments/volume_accuracy_full.py. It is reported raw, and again
# rescaled onto the scanner's scale by the same leave-one-out constant every
# image pipeline gets, so the three columns can be read side by side.
def _tape_env_L(s):
    if not s.get("tape_h") or not s.get("tape_w"):
        return None
    return (2.0 / 3.0) * math.pi * (s["tape_w"] / 2.0) ** 2 * s["tape_h"] / 1000.0


TAPE_ENV = {s["sid"]: _tape_env_L(s) for s in subjects}
_tr = [s for s in subjects
       if TAPE_ENV[s["sid"]] and s["env"] == "field" and not s["excl"] and s["ref"]]
TAPE_CAL = {}
if len(_tr) >= 5:
    _lr = [math.log(s["ref"] / TAPE_ENV[s["sid"]]) for s in _tr]
    _tot, _n = sum(_lr), len(_lr)
    for _i, _s in enumerate(_tr):
        TAPE_CAL[_s["sid"]] = math.exp((_tot - _lr[_i]) / (_n - 1)) * TAPE_ENV[_s["sid"]]
    _kall = math.exp(_tot / _n)
    for s in subjects:                       # excluded / indoor subjects, if measured
        if TAPE_ENV[s["sid"]] and s["sid"] not in TAPE_CAL:
            TAPE_CAL[s["sid"]] = _kall * TAPE_ENV[s["sid"]]

# ---- per-image predictions for the report tables --------------------------
per_image = []
for s in subjects:
    st = "indoor" if s["env"] != "field" else "field_noE2"
    # subject_id is the ONLY unique key: the label "plant 3" occurs in both S4 and
    # S5 and nine labels collide that way, so display names carry the batch.
    row = dict(subject_id=s["sid"], subject=s["label"], session=s["session"],
               seq_no=s["seq_no"], name=s["seq_name"], captured_at=s["captured_at"],
               display=f'{s["seq_name"]}  [{s["sid"]}]',
               cls=s["cls"], env=s["env"],
               excluded=s["excl"], reference_L=s["ref"],
               scanner_max_h_cm=s["maxh"], scanner_mean_h_cm=s["meanh"],
               scanner_footprint_cm2=s["foot"],
               tape_h_cm=s["tape_h"], tape_h_lo_cm=s["tape_h_lo"],
               tape_h_hi_cm=s["tape_h_hi"],
               tape_w_top_cm=s["tape_w"], tape_w_top_lo_cm=s["tape_wtop_lo"],
               tape_w_top_hi_cm=s["tape_wtop_hi"],
               tape_w_side_cm=s["tape_w_side"],
               tape_note=s["tape_note"],
               tape_envelope_L=TAPE_ENV.get(s["sid"]),
               tape_calibrated_L=TAPE_CAL.get(s["sid"]))
    for pid, name in ALL:
        v = PRED.get((st, name), {}).get(s["sid"])
        if v is None and s["excl"]:
            # E2 subjects: predict with the constant fitted on the others
            pr = PRED.get(("field_noE2", name), {})
            raw = s.get("raw_" + name)
            if pr and raw and raw > 0:
                base = STRATA["field_noE2"]
                k = math.exp(float(np.mean([math.log(x["ref"] / x["raw_" + name])
                                            for x in base
                                            if x.get("raw_" + name) and x["raw_" + name] > 0])))
                v = k * raw
        row[pid] = v
    per_image.append(row)

json.dump({"pipelines": [dict(pid=p, name=n, depth=d, segmentation=sg, anchor=a, note=nt)
                         for p, n, _, d, sg, a, nt in GEOM]
                        + [dict(pid=p, name=n, depth=d, segmentation=sg, anchor=a, note=nt)
                           for p, n, _, d, sg, a, nt in LEARNED],
           "strata_n": {k: len(v) for k, v in STRATA.items()},
           "metrics": rows, "class_disjoint": disjoint, "per_image": per_image},
          open(os.path.join(OUT, "full_metrics.json"), "w"), indent=1, default=float)

keys = ["stratum", "pid", "pipeline", "n", "median_fold", "MdAPE_pct", "MAPE_pct",
        "nRMSE_pct", "nMAE_pct", "MPE_pct", "SMAPE_pct", "MAE_L", "RMSE_L", "bias_L",
        "within_25pct", "within_50pct", "within_1p5x_pct", "within_2x_pct", "over_pct",
        "sign_p", "R2_NSE", "R2_log", "willmott_d", "RPD", "RPIQ", "CCC_log",
        "pearson_log", "spearman", "spearman_p", "LoA_lo", "LoA_hi",
        "propbias_rho", "propbias_p", "errsize_rho", "errsize_p", "steiger_p_vs_prereg"]
with open(os.path.join(OUT, "full_metrics.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
    w.writeheader()
    for r in rows + disjoint:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

print(f"\nwrote results/appl/full_metrics.json and full_metrics.csv "
      f"({len(rows)} stratum-pipeline rows, {len(disjoint)} disjoint-split rows)")
