"""
Does the volume->litre calibration constant need to be global, crop-specific,
weed-specific, or crop x weed specific?

The dataset records subject_class (crop / weed / ornamental) but NO botanical
species for any subject: crops are labelled "plant 1..11" and weeds "weed 1..11"
(results/dataset/inventory.csv).  Species-level and crop x weed-level questions
are therefore not answerable from this data at all, and only the class level is
tested here.

Writes results/appl/calibration_transfer.json
"""
import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
RNG = np.random.default_rng(20260906)

rows = [r for r in csv.DictReader(open(os.path.join(OUT, "stageA_per_image.csv")))
        if r["env"] == "field" and r["excl_E2"] == "False"]
pipes = sorted({c[4:] for c in rows[0] if c.startswith("raw_")
                and all(r.get(c) for r in rows)})

rep = {"n": len(rows),
       "species_labels_available": False,
       "note": ("inventory.csv carries no botanical species for any subject; the "
                "finest grouping the data supports is crop vs weed")}

out = {}
for p in pipes:
    x = np.array([float(r["raw_" + p]) for r in rows])
    y = np.array([float(r["ref_L"]) for r in rows])
    cls = np.array([r["cls"] for r in rows])
    if np.any(x <= 0):
        continue
    lr = np.log(y / x)
    k_all = float(np.exp(lr.mean()))
    k_crop = float(np.exp(lr[cls == "crop"].mean()))
    k_weed = float(np.exp(lr[cls == "weed"].mean()))
    # is the class difference real, or noise at this n?
    u = stats.mannwhitneyu(lr[cls == "crop"], lr[cls == "weed"])
    # how much does using the WRONG class constant cost, out of sample?
    def fold(k, mask):
        return float(np.exp(np.median(np.abs(np.log(k * x[mask] / y[mask])))))
    res = dict(
        k_global=k_all, k_crop=k_crop, k_weed=k_weed,
        ratio_crop_over_weed=k_crop / k_weed,
        mannwhitney_p=float(u.pvalue),
        fold_crops_with_global=fold(k_all, cls == "crop"),
        fold_crops_with_crop_k=fold(k_crop, cls == "crop"),
        fold_crops_with_weed_k=fold(k_weed, cls == "crop"),
        fold_weeds_with_global=fold(k_all, cls == "weed"),
        fold_weeds_with_weed_k=fold(k_weed, cls == "weed"),
        fold_weeds_with_crop_k=fold(k_crop, cls == "weed"),
    )
    # bootstrap CI on the class ratio
    idx_c = np.where(cls == "crop")[0]; idx_w = np.where(cls == "weed")[0]
    b = []
    for _ in range(6000):
        a = lr[RNG.choice(idx_c, len(idx_c))].mean()
        c = lr[RNG.choice(idx_w, len(idx_w))].mean()
        b.append(math.exp(a - c))
    res["ratio_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    out[p] = res

rep["per_pipeline"] = out
json.dump(rep, open(os.path.join(OUT, "calibration_transfer.json"), "w"), indent=1)

print(f"{'pipeline':<16}{'k_crop/k_weed':>14}{'ci95':>20}{'MWU p':>9}"
      f"{'weeds:own k':>13}{'weeds:global':>13}{'weeds:crop k':>13}")
for p, r in sorted(out.items(), key=lambda t: -t[1]["ratio_crop_over_weed"]):
    print(f"{p:<16}{r['ratio_crop_over_weed']:>14.3f}"
          f"  [{r['ratio_ci95'][0]:.2f},{r['ratio_ci95'][1]:.2f}]".rjust(20)
          + f"{r['mannwhitney_p']:>9.4f}{r['fold_weeds_with_weed_k']:>13.2f}"
            f"{r['fold_weeds_with_global']:>13.2f}{r['fold_weeds_with_crop_k']:>13.2f}")


# ---------------------------------------------------------------------------
# Is the crop/weed constant difference a MORPHOLOGY effect, or just the
# size-dependent (proportional) bias re-expressed?  Crops in this sample are
# large (median 50 L) and weeds small (median 10 L), so class and size are
# confounded.  Fit  log(ref/raw) = a + b*log(ref) + c*[class=weed]  and ask
# whether c survives once b is in the model.
def size_vs_class():
    import numpy as np
    from scipy import stats
    res = {}
    for p in pipes:
        x = np.array([float(r["raw_" + p]) for r in rows])
        y = np.array([float(r["ref_L"]) for r in rows])
        cls = np.array([r["cls"] for r in rows])
        if np.any(x <= 0):
            continue
        lr = np.log(y / x)
        # size axis = Bland-Altman mean of the two log measurements, on the
        # calibrated scale.  Using log(ref) alone would force a negative slope
        # because ref then sits on both sides of the regression.
        k0 = np.exp(lr.mean())
        ly = 0.5 * (np.log(y) + np.log(k0 * x))
        d = (cls == "weed").astype(float)
        X1 = np.column_stack([np.ones_like(ly), d])                 # class only
        X2 = np.column_stack([np.ones_like(ly), ly])                # size only
        X3 = np.column_stack([np.ones_like(ly), ly, d])             # both
        def fit(X):
            beta, *_ = np.linalg.lstsq(X, lr, rcond=None)
            resid = lr - X @ beta
            return beta, float(resid @ resid), X.shape[1]
        b1, s1, k1 = fit(X1); b2, s2, k2 = fit(X2); b3, s3, k3 = fit(X3)
        n = len(lr)
        def F(s_small, k_small, s_big, k_big):
            df1 = k_big - k_small; df2 = n - k_big
            if df1 <= 0 or df2 <= 0 or s_big <= 0:
                return float("nan"), float("nan")
            f = ((s_small - s_big) / df1) / (s_big / df2)
            return float(f), float(1 - stats.f.cdf(f, df1, df2))
        f_class_added, p_class_added = F(s2, k2, s3, k3)   # does class add to size?
        f_size_added, p_size_added = F(s1, k1, s3, k3)     # does size add to class?
        res[p] = dict(
            slope_on_ba_mean=float(b3[1]), class_coef_given_size=float(b3[2]),
            class_coef_alone=float(b1[1]),
            p_class_added_to_size=p_class_added,
            p_size_added_to_class=p_size_added,
            sse_class_only=s1, sse_size_only=s2, sse_both=s3)
    return res


extra = size_vs_class()
rep["class_vs_size_confound"] = extra
json.dump(rep, open(os.path.join(OUT, "calibration_transfer.json"), "w"), indent=1)
print("\nIs the class effect separable from plant size?")
print(f"{'pipeline':<16}{'class coef alone':>18}{'class coef | size':>19}"
      f"{'p(class adds)':>15}{'p(size adds)':>14}")
for p, r in sorted(extra.items(), key=lambda t: t[1]["p_class_added_to_size"]):
    print(f"{p:<16}{r['class_coef_alone']:>18.3f}{r['class_coef_given_size']:>19.3f}"
          f"{r['p_class_added_to_size']:>15.4f}{r['p_size_added_to_class']:>14.4f}")
