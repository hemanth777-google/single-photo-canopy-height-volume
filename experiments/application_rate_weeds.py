"""
Stage B, part 2.  Two corrections to the whole-sample analysis:

1. A postemergence herbicide is applied to WEEDS, not to the crop.  A saving
   computed over the crop rows is agronomically meaningless, so the decision
   analysis is repeated on the weed subset only.
2. The herbicide saved by a vision-guided sprayer has two separable sources:
      (a) SPOT vs BROADCAST  - spraying only where a weed is, which needs
          detection only and no volume at all;
      (b) RATE BANDING       - giving the low label rate to small weeds, which
          is the only part that needs the volume estimate.
   These are computed separately so the volume channel is not credited with
   the detection channel's saving.

Writes results/appl/stageB_weeds.json
"""
import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
RNG = np.random.default_rng(20260906)
IN_CM = 2.54
THRESH_CM = 6.0 * IN_CM          # the glyphosate annual-weed threshold

# frame geometry, to turn a plant footprint into a fraction of sprayed ground
geo = {}
for r in csv.DictReader(open(os.path.join(ROOT, "results/benchmark/track1_raw.csv"))):
    try:
        w, h = (int(x) for x in r["px"].lower().split("x"))
        H = float(r["H_m"]); fx = float(r["fx_px"])
        geo[r["subject_id"]] = (w * H / fx * 100.0) * (h * H / fx * 100.0)   # cm^2 of ground
    except Exception:
        pass

rows = []
for r in csv.DictReader(open(os.path.join(OUT, "stageA_per_image.csv"))):
    if r["env"] != "field" or r["excl_E2"] == "True" or r["cls"] != "weed":
        continue
    if not r["lidar_max_h_cm"]:
        continue
    d = dict(r)
    d["ref_L"] = float(r["ref_L"])
    d["h"] = float(r["lidar_max_h_cm"])
    d["foot"] = float(r["lidar_foot_cm2"])
    d["frame_cm2"] = geo.get(r["subject_id"])
    rows.append(d)

n = len(rows)
H = np.array([r["h"] for r in rows])
foot = np.array([r["foot"] for r in rows])
frame = np.array([r["frame_cm2"] for r in rows], float)
true_hi = H > THRESH_CM
pipes = sorted({c[5:] for c in rows[0] if c.startswith("pred_")
                and all(r.get(c) for r in rows)})

rep = {"n_weeds": n,
       "threshold_cm": THRESH_CM,
       "n_above": int(true_hi.sum()), "n_below": int((~true_hi).sum()),
       "majority_baseline": float(max(true_hi.mean(), 1 - true_hi.mean())),
       "weed_heights_cm": sorted(round(x, 1) for x in H),
       "weed_volumes_L": sorted(round(r["ref_L"], 2) for r in rows)}


def boot_ci(v, fn, n_b=8000):
    v = np.asarray(v, float)
    idx = RNG.integers(0, len(v), size=(n_b, len(v)))
    s = np.array([fn(v[i]) for i in idx])
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


# ---- (a) spot vs broadcast: needs detection only -------------------------
cov = foot / frame
rep["spot_vs_broadcast"] = {
    "weed_ground_cover_frac_median": float(np.median(cov)),
    "weed_ground_cover_frac_mean": float(np.mean(cov)),
    "saving_if_perfect_spot_spray_pct": float(100 * (1 - np.mean(cov))),
    "saving_ci95": [100 * (1 - x) for x in boot_ci(cov, np.mean)[::-1]],
    "note": ("upper bound: assumes a sprayer can confine spray to the weed's own "
             "footprint with no overspray, and it needs NO volume estimate - "
             "detection alone. The measured HSV mask over-covers the weed by ~134x "
             "(results/dataset/seg_ceiling.json), so the deployed segmenter cannot "
             "currently realise this."),
}

# ---- (b) rate banding: the part that needs volume ------------------------
band = {}
for name, src in [("GROUND-TRUTH VOLUME (ceiling)", "ref_L")] + [(p, "pred_" + p) for p in pipes]:
    vals = [r.get(src) for r in rows]
    if not all(vals):
        continue
    x = np.array([float(v) for v in vals])
    pred_hi = np.zeros(n, bool)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        cand = np.unique(x[m])
        accs = [np.mean((x[m] > c) == true_hi[m]) for c in cand]
        pred_hi[i] = x[i] > cand[int(np.argmax(accs))]
    tp = int(np.sum(pred_hi & true_hi)); tn = int(np.sum(~pred_hi & ~true_hi))
    fp = int(np.sum(pred_hi & ~true_hi)); fn = int(np.sum(~pred_hi & true_hi))
    acc = (tp + tn) / n
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    # herbicide, spot-sprayed on the weed footprint, glyphosate p.41 1 vs 2 qt/ac
    lo_r, hi_r = 1.0, 2.0
    uniform = float(np.sum(hi_r * foot))
    ideal = float(np.sum(np.where(true_hi, hi_r, lo_r) * foot))
    applied = float(np.sum(np.where(pred_hi, hi_r, lo_r) * foot))
    band[name] = dict(
        n=n, TP=tp, TN=tn, FP_over=fp, FN_under=fn, accuracy=acc,
        acc_ci95=boot_ci((pred_hi == true_hi).astype(float), np.mean),
        precision=prec, recall=rec,
        f1=(2 * prec * rec / (prec + rec)) if (prec and rec and prec + rec) else float("nan"),
        banding_saving_pct=float(100 * (1 - applied / uniform)),
        max_banding_saving_pct=float(100 * (1 - ideal / uniform)),
        under_applied_plants=fn,
        under_applied_area_frac=float(np.sum(foot[pred_hi < true_hi]) / np.sum(foot)))
rep["rate_banding_weeds_only"] = band

# ---- how the two stack: total vs a broadcast high-rate application -------
best = max((v["banding_saving_pct"] for k, v in band.items()
            if k != "GROUND-TRUTH VOLUME (ceiling)"), default=0.0)
spot = rep["spot_vs_broadcast"]["saving_if_perfect_spot_spray_pct"]
rep["decomposition"] = {
    "broadcast_high_rate": 100.0,
    "after_perfect_spot_spray_pct_of_broadcast": 100 - spot,
    "additional_saving_from_volume_banding_pct_points": float((100 - spot) * best / 100),
    "share_of_total_saving_attributable_to_volume": float(
        ((100 - spot) * best / 100) / max(spot + (100 - spot) * best / 100, 1e-9)),
}

# ---- can estimated volume rank weeds at all? ----------------------------
V = np.array([r["ref_L"] for r in rows])
rk = {}
for p in pipes:
    vals = [r.get("pred_" + p) for r in rows]
    if not all(vals):
        continue
    x = np.array([float(v) for v in vals])
    rho, pv = stats.spearmanr(x, V)
    rk[p] = [float(rho), float(pv)]
rep["weed_rank_correlation_vs_reference"] = rk
rep["weed_volume_vs_height_spearman"] = list(map(float, stats.spearmanr(V, H)))

json.dump(rep, open(os.path.join(OUT, "stageB_weeds.json"), "w"), indent=1)
print(json.dumps({k: rep[k] for k in
                  ["n_weeds", "n_above", "n_below", "majority_baseline",
                   "weed_heights_cm", "weed_volumes_L", "spot_vs_broadcast",
                   "decomposition", "weed_volume_vs_height_spearman"]}, indent=1))
print("\nband decision, weeds only:")
for k, v in sorted(band.items(), key=lambda t: -t[1]["accuracy"]):
    print(f"  {k:<32} acc {v['accuracy']:.3f} [{v['acc_ci95'][0]:.2f},{v['acc_ci95'][1]:.2f}] "
          f"FP {v['FP_over']} FN {v['FN_under']} banding-saving {v['banding_saving_pct']:5.2f}% "
          f"(max {v['max_banding_saving_pct']:.2f}%)")
