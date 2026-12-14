#!/usr/bin/env python3
"""Two-stage relative volume: coarse Small/Medium/High class, then a value.

The question this answers
-------------------------
The pipeline currently outputs one continuous volume per plant. The proposal is
to output a coarse class first (Small / Medium / High) and a continuous value
second. That is only worth doing if the class survives conditions that break the
continuous output. This script measures whether it does, instead of assuming it.

How the class boundaries are set
--------------------------------
Not by picking round numbers. The reference volumes span 4.5 to 21.7 L, a factor
of about 4.8, so the distribution is what has to define the cuts. Two data-driven
rules are computed and compared:

  tertile   33rd and 67th percentile of the reference volumes. Equal-frequency by
            construction, so no class is empty, and it needs no assumption about
            the shape of the distribution.
  log-kmeans 1-D k-means with k=3 on log(volume). Equal-ratio rather than
            equal-count, which suits a quantity that spans multiples and a dose
            that is presumably proportional rather than additive.

At n=5 these are reported side by side rather than one being declared correct;
the honest statement is that the RULE is fixed now and the boundaries will be
refit when the n=25 dataset exists.

Why classification is scored by within-batch quantiles
------------------------------------------------------
The estimator is known to carry a large constant scale offset (about 0.35x of the
LiDAR reference, and that number is itself unstable, see
results/sensitivity_headline.log). Absolute thresholds would therefore be
meaningless. We instead apply the SAME quantile rule to the predicted volumes, so
a plant is Small if it falls in the bottom third of the batch. This is scale
free, which matches what the robot needs: relative dosing within a field.

A consequence worth being explicit about: with n=5 and within-batch quantiles,
the class is a function of the predicted RANK alone. Class accuracy is therefore
a deliberately COARSENED ranking metric. That is the entire hypothesis under
test: coarsening should absorb the rank swaps that happen between plants of
nearly equal size, while still separating a genuinely small plant from a
genuinely large one.

The stress conditions
---------------------
  photometric   the 11 exposure / white balance / gamma / jpeg perturbations from
                segmentation_robustness.py, applied through the real segmentation
  depth noise   smooth multiplicative error injected into the depth map at
                several magnitudes, simulating a weaker depth backbone
  backbone swap Metric3D, self-anchored Metric3D, PlantMDE (background
                suppressed), and canopy area alone
For each condition we record three things: whether the exact ranking survived,
the Small/Medium/High accuracy, and the relative volume error. Those three are
the continuous claim, the coarse claim, and the Stage 2 claim respectively.

Outputs: results/two_stage_volume.{csv,json}
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, ROOT
from reconstruct_volume import segment_plant, load_image
from support_surface_anchor import anchor_and_measure_support
from segmentation_robustness import PERTURBATIONS, METHODS, RES_LONG
from plantmde_masked_eval import plantmde_masked, self_anchored_index

CACHE = Path("results/depth_cache")
RNG = np.random.default_rng(7)
CLASSES = ["Small", "Medium", "High"]


# ---------------------------------------------------------------------------
# Stage 1: where do the class boundaries come from?
# ---------------------------------------------------------------------------

def tertile_edges(values):
    """Equal-frequency cuts at the 33rd and 67th percentile."""
    return [float(np.percentile(values, 100 / 3)), float(np.percentile(values, 200 / 3))]


def log_kmeans_edges(values, k=3, iters=100):
    """1-D k-means on log(value); edges are the midpoints between sorted centres."""
    x = np.log(np.asarray(values, dtype=float))
    c = np.percentile(x, np.linspace(100 / (2 * k), 100 - 100 / (2 * k), k))
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
        new = np.array([x[lab == i].mean() if np.any(lab == i) else c[i] for i in range(k)])
        if np.allclose(new, c):
            break
        c = np.sort(new)
    return [float(np.exp((c[i] + c[i + 1]) / 2)) for i in range(k - 1)]


def assign(values, edges):
    """Class index 0/1/2 from two ascending edges."""
    v = np.asarray(values, dtype=float)
    return np.digitize(v, edges)


# ---------------------------------------------------------------------------
# Prediction machinery
# ---------------------------------------------------------------------------

def load_plants():
    ref = {r["mesh"]: r["plant_L"] for r in json.load(open("results/mesh_plant_volume.json"))}
    out = []
    for photo in sorted(ROOT.glob("*.JPG")):
        stem = photo.stem.replace(" ", "_")
        bgr = load_image(str(photo))
        fx, _, _, _, _ = intrinsics_for(str(photo))
        s = RES_LONG / max(bgr.shape[:2])
        small = cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)))
        depth = cv2.resize(np.load(CACHE / f"{stem}_m3d.npy"), (small.shape[1], small.shape[0]))
        out.append({"name": photo.stem, "stem": stem, "bgr": small, "depth": depth,
                    "fx": fx * s, "scale": s, "fx_full": fx,
                    "bgr_full": bgr, "lidar": ref[PAIRING[photo.name]]})
    return out


def volume_L(depth, mask, fx):
    if mask.sum() < 50:
        return float("nan")
    try:
        r, _, _ = anchor_and_measure_support(depth, mask, RIG_HEIGHT_M, fx, fx)
        return r["volume_cm3"] / 1000.0
    except Exception:
        return float("nan")


def smooth_noise(shape, sigma_frac, strength):
    """Spatially smooth multiplicative field, mean 1: a plausible depth error shape."""
    h, w = shape
    small = RNG.normal(0, 1, (max(4, int(h * sigma_frac)), max(4, int(w * sigma_frac))))
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    field /= (field.std() + 1e-9)
    return 1.0 + strength * field


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(pred, truth, edges_rule):
    """Return (spearman, class accuracy, relative volume error) for one condition.

    Classes on both sides come from the same quantile rule applied within the
    batch, so both are scale free and directly comparable.
    """
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if not np.all(np.isfinite(pred)):
        return float("nan"), float("nan"), float("nan")

    rho = float(spearmanr(pred, truth).correlation)
    cls_pred = assign(pred, edges_rule(pred))
    cls_true = assign(truth, edges_rule(truth))
    acc = float((cls_pred == cls_true).mean())

    # Stage 2: relative volume, each plant expressed as a multiple of the batch
    # median, so the unknown global scale factor cancels on both sides.
    rp = pred / np.median(pred)
    rt = truth / np.median(truth)
    rel_err = float(np.median(np.abs(rp - rt) / rt))
    return rho, acc, rel_err


def main():
    plants = load_plants()
    truth = np.array([p["lidar"] for p in plants])
    names = [p["name"] for p in plants]

    print("=" * 92)
    print("STAGE 1  where the Small / Medium / High boundaries come from")
    print("=" * 92)
    print(f"Reference volumes (L): {', '.join(f'{v:.2f}' for v in np.sort(truth))}")
    print(f"Spread: {truth.max()/truth.min():.1f}x from smallest to largest\n")

    rules = {"tertile": tertile_edges, "log_kmeans": log_kmeans_edges}
    edge_report = {}
    for rname, rfn in rules.items():
        e = rfn(truth)
        cls = assign(truth, e)
        edge_report[rname] = {"edges_L": [round(x, 3) for x in e],
                              "assignment": {n: CLASSES[c] for n, c in zip(names, cls)},
                              "counts": {CLASSES[i]: int((cls == i).sum()) for i in range(3)}}
        print(f"  {rname:<11} edges at {e[0]:.2f} L and {e[1]:.2f} L   "
              f"counts S/M/H = {edge_report[rname]['counts']['Small']}/"
              f"{edge_report[rname]['counts']['Medium']}/{edge_report[rname]['counts']['High']}")
        for n, c in zip(names, cls):
            print(f"      {n:<24} -> {CLASSES[c]}")
    agree = assign(truth, rules['tertile'](truth)) == assign(truth, rules['log_kmeans'](truth))
    print(f"\n  The two rules agree on {agree.sum()}/{len(truth)} plants.")
    print("  At n=5 neither is preferred on evidence. The RULE is fixed now; the")
    print("  boundaries get refit on the n=25 set, which is what PREREGISTRATION.md requires.")

    rule = tertile_edges     # the rule carried forward; equal-frequency, no shape assumption

    # ---------------- backbone comparison ----------------
    print("\n" + "=" * 92)
    print("STAGE 1 vs STAGE 2 under a BACKBONE SWAP")
    print("rho = exact ranking, acc = Small/Medium/High accuracy, rel err = relative volume error")
    print("=" * 92)
    print(f"{'predictor':<38}{'rho':>8}{'S/M/H acc':>12}{'rel err':>10}")
    print("-" * 68)

    # The backbone comparison runs at FULL resolution so it reproduces
    # plantmde_masked_eval.py exactly. The reduced resolution below is only a
    # cost-saving measure for the perturbation grid, and mixing the two here
    # would make the two baselines disagree for a reason that has nothing to do
    # with the backbone.
    rows = []
    preds = {k: [] for k in ("Metric3D + support anchor", "Metric3D + self anchor",
                             "PlantMDE (bg suppressed)", "Canopy area only (no depth)")}
    for p in plants:
        bgr_f, fx_f = p["bgr_full"], p["fx_full"]
        mask_f = segment_plant(bgr_f)
        depth_f = np.load(CACHE / f"{p['stem']}_m3d.npy")
        if depth_f.shape != mask_f.shape:
            depth_f = cv2.resize(depth_f, (mask_f.shape[1], mask_f.shape[0]))
        pmde_f = plantmde_masked(cv2.cvtColor(bgr_f, cv2.COLOR_BGR2RGB), mask_f, p["stem"])
        preds["Metric3D + support anchor"].append(volume_L(depth_f, mask_f, fx_f))
        preds["Metric3D + self anchor"].append(
            self_anchored_index(depth_f, mask_f, fx_f, False))
        preds["PlantMDE (bg suppressed)"].append(
            self_anchored_index(pmde_f, mask_f, fx_f, True))
        preds["Canopy area only (no depth)"].append(float(mask_f.sum()))
        # The perturbation grid below uses the reduced image with scale-aware
        # morphology, so its mask is built by the same rule as every perturbed mask.
        p["mask"] = METHODS["hsv"](p["bgr"], p["scale"])

    for label, v in preds.items():
        rho, acc, rel = score(v, truth, rule)
        rows.append({"condition": "backbone", "setting": label, "spearman": round(rho, 3),
                     "smh_accuracy": round(acc, 3), "rel_vol_err": round(rel, 3)})
        print(f"{label:<38}{rho:>8.3f}{acc:>12.2f}{rel:>10.3f}")

    # ---------------- photometric stress ----------------
    print("\n" + "=" * 92)
    print("PHOTOMETRIC STRESS  (segmentation recomputed under each perturbation)")
    print("=" * 92)
    for seg_name in ("hsv", "exg_chrom", "support_contrast"):
        seg_fn = METHODS[seg_name]
        print(f"\n  segmentation = {seg_name}")
        print(f"  {'perturbation':<24}{'rho':>8}{'S/M/H acc':>12}{'rel err':>10}")
        print("  " + "-" * 54)
        for p_name, p_arg, p_fn in PERTURBATIONS:
            v = [volume_L(p["depth"], seg_fn(p_fn(p["bgr"]), p["scale"]), p["fx"]) for p in plants]
            rho, acc, rel = score(v, truth, rule)
            rows.append({"condition": f"photometric/{seg_name}", "setting": f"{p_name} {p_arg}",
                         "spearman": None if np.isnan(rho) else round(rho, 3),
                         "smh_accuracy": None if np.isnan(acc) else round(acc, 3),
                         "rel_vol_err": None if np.isnan(rel) else round(rel, 3)})
            fmt = lambda x, w, d=3: f"{x:>{w}.{d}f}" if np.isfinite(x) else f"{'fail':>{w}}"
            print(f"  {p_name + ' ' + p_arg:<24}{fmt(rho,8)}{fmt(acc,12,2)}{fmt(rel,10)}")

    # ---------------- depth noise ----------------
    print("\n" + "=" * 92)
    print("DEPTH NOISE  (smooth multiplicative error injected into the depth map)")
    print("=" * 92)
    print(f"{'noise strength':<24}{'rho':>8}{'S/M/H acc':>12}{'rel err':>10}")
    print("-" * 54)
    for strength in (0.02, 0.05, 0.10, 0.20, 0.30):
        rhos, accs, rels = [], [], []
        for _trial in range(20):
            v = [volume_L(p["depth"] * smooth_noise(p["depth"].shape, 0.02, strength),
                          p["mask"], p["fx"]) for p in plants]
            r, a, e = score(v, truth, rule)
            if np.isfinite(r):
                rhos.append(r); accs.append(a); rels.append(e)
        rho, acc, rel = np.mean(rhos), np.mean(accs), np.mean(rels)
        rows.append({"condition": "depth_noise", "setting": f"{strength:.0%} (mean of 20)",
                     "spearman": round(float(rho), 3), "smh_accuracy": round(float(acc), 3),
                     "rel_vol_err": round(float(rel), 3)})
        print(f"{f'{strength:.0%} (20 trials)':<24}{rho:>8.3f}{acc:>12.2f}{rel:>10.3f}")

    # ---------------- verdict ----------------
    stress = [r for r in rows if r["spearman"] is not None and r["condition"] != "backbone"]
    rho_perfect = sum(1 for r in stress if r["spearman"] >= 0.999)
    acc_perfect = sum(1 for r in stress if r["smh_accuracy"] >= 0.999)
    mean_rho = float(np.mean([r["spearman"] for r in stress]))
    mean_acc = float(np.mean([r["smh_accuracy"] for r in stress]))

    print("\n" + "=" * 92)
    print("VERDICT  is the coarse class more robust than the exact ranking?")
    print("=" * 92)
    print(f"  stress conditions counted: {len(stress)}")
    print(f"  exact ranking perfect in      {rho_perfect}/{len(stress)}   (mean rho {mean_rho:.3f})")
    print(f"  Small/Medium/High perfect in  {acc_perfect}/{len(stress)}   (mean acc {mean_acc:.3f})")
    verdict = ("the coarse class is strictly more robust" if acc_perfect > rho_perfect else
               "the coarse class is NOT more robust on this evidence")
    print(f"\n  -> {verdict}")
    print("  Caveat that must travel with this number: n=5, so a single plant is 20% of")
    print("  the accuracy, and with within-batch quantiles the class is a function of rank.")

    summary = {"class_rules": edge_report, "rule_carried_forward": "tertile",
               "n_stress_conditions": len(stress),
               "ranking_perfect": rho_perfect, "smh_perfect": acc_perfect,
               "mean_spearman": round(mean_rho, 3), "mean_smh_accuracy": round(mean_acc, 3),
               "verdict": verdict}
    json.dump({"rows": rows, "summary": summary},
              open("results/two_stage_volume.json", "w"), indent=2)
    with open("results/two_stage_volume.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "setting", "spearman",
                                          "smh_accuracy", "rel_vol_err"])
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/two_stage_volume.{csv,json}")


if __name__ == "__main__":
    main()
