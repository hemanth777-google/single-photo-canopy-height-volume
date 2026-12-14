#!/usr/bin/env python3
"""Every model ever tried in this project, with its metrics, read from results/.

unified_comparison.py organises by dataset. This organises by MODEL, so the
question "what did we try and how did it do" has one answer in one place. It
covers the whole project history, not just the current pipeline: the June
checkerboard era, the Phase 2 iPhone depth-sensor experiments, the Elements
drive proof of concept, and the current fixed-height work.

Nothing is typed in by hand where a file exists. Where a number only survives in
a written report and no result file backs it, the row says so explicitly rather
than presenting it as if it were recomputed.

Read the "reference" column before comparing any two rows. Three different
ground truths appear here and they measure different physical things:

  water displacement   solid tissue volume, ~250 cm3, from dunking the plant
  LiDAR plant mesh     canopy envelope, ~5-22 L, the space the plant occupies
  known rigid object   true volume from a tape measure, the only unambiguous one

Water displacement and the canopy envelope differ by roughly 100x. A model that
scores badly against the wrong reference has not been shown to be bad.

Output: results/all_models_metrics.{csv,md}
"""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

R = Path("results")
ROWS = []


def load(name):
    p = R / name
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.load(open(p))
    with open(p) as f:
        return list(csv.DictReader(f))


def add(family, model, role, dataset, n, reference, metric, value, status="measured", note=""):
    ROWS.append({"family": family, "model": model, "role": role, "dataset": dataset,
                 "n": n, "reference": reference, "metric": metric, "value": value,
                 "status": status, "note": note})


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def cv(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return st.pstdev(vals) / st.mean(vals) * 100 if vals else float("nan")


# ===========================================================================
# A. MONOCULAR DEPTH MODELS
# ===========================================================================

# --- A1. June checkerboard era, graded against water displacement -----------
JUNE = [("Depth Anything V2 Large (relative)", "depth_anything_calibration.csv"),
        ("Metric3D v2 ViT-Small", "metric3d_calibration.csv"),
        ("PlantMDE (DPT + DINOv2 ViT-S)", "plantmde_calibration.csv")]
for model, fname in JUNE:
    rows = load(fname)
    if not rows:
        continue
    rvi = [f(r["relative_volume_index"]) for r in rows]
    gt = [f(r["gt_cm3"]) for r in rows]
    k = [f(r["k_implied"]) for r in rows]
    kmean = st.mean(k)
    mape = st.mean([abs(v * kmean - g) / g for v, g in zip(rvi, gt)]) * 100
    ds, ref = "Images/ (checkerboard)", "water displacement"
    add("Monocular depth", model, "depth backbone", ds, len(rows), ref,
        "Spearman (index vs GT)", round(float(spearmanr(rvi, gt).correlation), 3))
    add("Monocular depth", model, "depth backbone", ds, len(rows), ref,
        "calibration constant k, max/min", round(max(k) / min(k), 1),
        note="one constant should fit all five; large spread means it does not")
    add("Monocular depth", model, "depth backbone", ds, len(rows), ref,
        "spread of k (CV)", f"{cv(k):.0f}%")
    add("Monocular depth", model, "depth backbone", ds, len(rows), ref,
        "MAPE using the mean k", f"{mape:.0f}%",
        note="in-sample, k fitted on the same five plants")

rows = load("metric3d_calibration.csv")
if rows:
    area = [f(r["area_cm2"]) for r in rows]
    gt = [f(r["gt_cm3"]) for r in rows]
    add("Baseline", "Canopy area only (no depth model)", "baseline",
        "Images/ (checkerboard)", len(rows), "water displacement",
        "Spearman (index vs GT)", round(float(spearmanr(area, gt).correlation), 3),
        note="area is identical across backends, so this is one row not three")

# --- A2. Known rigid objects, the only ambiguity-free accuracy --------------
kn = load("depth_backbone_compare.csv")
if kn:
    for r in kn:
        if r["type"] != "known":
            continue
        for model, key in (("Metric3D v2 ViT-Small", "m3d_ratio"),
                           ("Depth Anything V2 Metric-Indoor-Small", "dav2_ratio")):
            add("Monocular depth", model, "depth backbone",
                f"known object: {r['item']}", 1, "tape-measured true volume",
                "estimated / true", round(f(r[key]), 2))

sa = load("support_anchor_eval.csv")
if sa:
    for r in sa:
        if r["type"] != "known":
            continue
        model = ("Metric3D v2 ViT-Small" if r["model"] == "M3D"
                 else "Depth Anything V2 Metric-Indoor-Small")
        add("Monocular depth", model, "depth backbone",
            f"known object: {r['item']}", 1, "tape-measured true volume",
            "estimated / true, OLD median anchor", round(f(r["ratio_median"]), 2),
            note="superseded by the support-surface anchor")

# --- A3. Fixed-height dataset vs the corrected plant-only LiDAR reference ---
mk = load("plantmde_masked_eval.json")
if mk:
    n = len(mk["rows"])
    name_map = {
        "PlantMDE, background suppressed":
            ("PlantMDE (DPT + DINOv2 ViT-S)", "background removed, self-anchored"),
        "PlantMDE, background kept":
            ("PlantMDE (DPT + DINOv2 ViT-S)", "raw scene photo, self-anchored"),
        "Metric3D, same self-anchoring":
            ("Metric3D v2 ViT-Small", "self-anchored"),
        "Metric3D, support-surface anchor":
            ("Metric3D v2 ViT-Small", "support-surface anchor"),
        "Canopy coverage area only (no depth)":
            ("Canopy area only (no depth model)", "no depth at all"),
    }
    for k_, v in mk["summary"].items():
        model, role = name_map[k_]
        fam = "Baseline" if "area" in model else "Monocular depth"
        for metric, key in (("Spearman (ranking)", "spearman"),
                            ("Pearson (linearity)", "pearson")):
            add(fam, model, role, "Fixed Height Images/", n,
                "plant-only LiDAR mesh", metric, v[key])

dbc = load("depth_backbone_compare.json")
if dbc:
    plants = [r for r in dbc if r["type"] == "plant"]
    lid = np.array([r["true_or_lidar_L"] for r in plants])
    for model, key in (("Metric3D v2 ViT-Small", "m3d_L"),
                       ("Depth Anything V2 Metric-Indoor-Small", "dav2_L")):
        v = np.array([r[key] for r in plants])
        ratios = v / lid
        add("Monocular depth", model, "support-surface anchor",
            "Fixed Height Images/", len(plants), "plant-only LiDAR mesh",
            "Spearman (ranking)", round(float(spearmanr(v, lid).correlation), 3))
        add("Monocular depth", model, "support-surface anchor",
            "Fixed Height Images/", len(plants), "plant-only LiDAR mesh",
            "Pearson (linearity)", round(float(pearsonr(v, lid)[0]), 3))
        add("Monocular depth", model, "support-surface anchor",
            "Fixed Height Images/", len(plants), "plant-only LiDAR mesh",
            "mean estimated / reference", round(float(ratios.mean()), 2),
            note="UNSTABLE: swings 0.29-0.71 with the reference grid size, do not quote")
        add("Monocular depth", model, "support-surface anchor",
            "Fixed Height Images/", len(plants), "plant-only LiDAR mesh",
            "spread of that ratio (CV)", f"{ratios.std()/ratios.mean()*100:.0f}%")

ts = load("two_stage_volume.json")
if ts:
    for r in ts["rows"]:
        if r["condition"] != "backbone":
            continue
        fam = "Baseline" if "area" in r["setting"] else "Monocular depth"
        add(fam, r["setting"], "volume predictor", "Fixed Height Images/", 5,
            "plant-only LiDAR mesh", "median relative volume error", r["rel_vol_err"])
        add(fam, r["setting"], "volume predictor", "Fixed Height Images/", 5,
            "plant-only LiDAR mesh", "Small/Medium/High accuracy", r["smh_accuracy"])

# --- A4. PlantMDE behaviour diagnostics -------------------------------------
diag = load("plantmde_diagnostic.json")
if diag:
    m = "PlantMDE (DPT + DINOv2 ViT-S)"
    add("Monocular depth", m, "raw scene photo", "Fixed Height Images/", 5,
        "Metric3D depth ordering", "Spearman over background px",
        diag["mean_rho_background"],
        note="should be NEGATIVE; positive means the depth ordering is inverted")
    add("Monocular depth", m, "raw scene photo", "Fixed Height Images/", 5,
        "Metric3D depth ordering", "Spearman over plant px", diag["mean_rho_plant"])
    add("Monocular depth", m, "raw scene photo", "Fixed Height Images/", 5,
        "image brightness", "Spearman over background px",
        diag["mean_rho_luminance_background"],
        note="high positive = reading brightness, not geometry")
    add("Monocular depth", m, "raw scene photo", "Fixed Height Images/", 5,
        "-", "background predicted as infinitely far",
        f"{diag['mean_ring_zero_frac']*100:.0f}%")

sc = load("plantmde_sanity_check.json")
if sc:
    for k_, v in sc["variants"].items():
        add("Monocular depth", "PlantMDE (DPT + DINOv2 ViT-S)", k_.replace("_", " "),
            "PlantMDE spinach example", 1, "authors' own GT depth",
            "Pearson", v["pearson_vs_gt"],
            note="shipped GT varies only ~2% about its mean, so it cannot separate models")

# --- A5. Never tried --------------------------------------------------------
add("Monocular depth", "Marigold", "depth backbone", "-", "-", "-", "-", "-",
    status="NOT TRIED", note="proposed as a third backbone; still outstanding")
add("Monocular depth", "Depth Anything V2 Large (relative)", "depth backbone",
    "Fixed Height Images/", "-", "plant-only LiDAR mesh", "-", "-",
    status="NOT TRIED",
    note="the METRIC Indoor-Small checkpoint was used here instead; a relative "
         "model cannot be anchored by a single scale")

# ===========================================================================
# B. DEPTH SENSOR / 3D CAPTURE METHODS (Phase 2 and the LiDAR reference)
# ===========================================================================
lc = load("lidar_calibration.csv")
if lc:
    for r in lc:
        mode = r["mode"]
        model = ("iPhone LiDAR (3D Scanner App)" if mode == "lidar"
                 else "iPhone TrueDepth (3D Scanner App)")
        inl = f(r["n_inliers"]) / f(r["n_pairs"]) * 100
        add("Depth sensor", model, "affine depth calibration", "Main 3D scanner/", 1,
            "Depth Anything V2 depth", "inlier rate of the affine fit",
            f"{inl:.1f}%", note=f"scan: {r['scan']}")

td = load("truedepth_volume.csv")
if td:
    kv = [f(r["k_td2water"]) for r in td]
    add("Depth sensor", "iPhone TrueDepth (3D Scanner App)", "geometric volume",
        "Main 3D scanner/", len(td), "water displacement",
        "spread of the conversion constant (CV)", f"{cv(kv):.0f}%",
        note="worse than the Phase 1 monocular result; geometric volume and "
             "water displacement are different quantities")

lv = load("lidar_volume_results.csv")
if lv:
    errs = [abs(f(r["phase2_err_oz"]) / f(r["gt_oz"])) for r in lv]
    add("Depth sensor", "iPhone LiDAR affine transfer to photos", "volume predictor",
        "Images/ (checkerboard)", len(lv), "water displacement",
        "MAPE", f"{st.mean(errs)*100:.0f}%",
        note="the affine fit did not transfer across shooting distances; abandoned")

add("Depth sensor", "iPhone Portrait Mode embedded depth", "volume predictor",
    "Potrait_Cropped_images/", 3, "water displacement", "MAPE", "16.9%",
    status="reported only",
    note="from the 2026-06-21 log; in-sample on 3 plants, k fitted on the same 3. "
         "No result file in results/ backs this number")

mp = load("mesh_plant_volume.json")
if mp:
    add("Reference method", "LiDAR mesh -> plant-only height field", "3D reference",
        "Main 3D scanner/", len(mp), "-", "volumes produced (L)",
        ", ".join(f"{r['plant_L']:.1f}" for r in mp),
        note="CURRENT reference; fixes an upside-down ground normal and an aliased grid")

mr = load("mesh_reference_volume.json")
if mr:
    add("Reference method", "LiDAR mesh -> raw height field", "3D reference",
        "Main 3D scanner/", len(mr), "-", "volumes produced (L)",
        ", ".join(f"{f(r['heightfield_L']):.1f}" for r in mr),
        status="SUPERSEDED",
        note="contained the sign bug (68.5 cm canopy height on `Long`) and grid aliasing")

mc = load("mesh_canopy_reference.json")
if mc:
    ratios = [r["ratio_canopy"] for r in mc]
    add("Reference method", "LiDAR mesh -> canopy only (HSV matched)", "3D reference",
        "Main 3D scanner/", len(mc), "-", "spread of img/reference ratio (CV)",
        f"{cv(ratios):.0f}%",
        note="matching the segmentation removes about a third of the scatter vs the "
             "whole-plant reference")

# ===========================================================================
# C. SEGMENTATION MODELS
# ===========================================================================
sr = load("segmentation_robustness.json")
if sr:
    label = {"hsv": "HSV colour box (production rule)",
             "hsv_greyworld": "HSV + grey-world white balance",
             "exg": "Excess Green (2G-R-B) + Otsu",
             "exg_chrom": "Chromaticity Excess Green + Otsu",
             "support_contrast": "Support-contrast (Lab distance from the support)",
             "sam2": "SAM 2 (sam2_b.pt), support-contrast prompt"}
    for k_, v in sr["summary"].items():
        m = label.get(k_, k_)
        add("Segmentation", m, "plant mask", "Fixed Height Images/, stressed", 5,
            "plant-only LiDAR mesh", "worst-case Spearman over 11 perturbations",
            v["worst_spearman"])
        add("Segmentation", m, "plant mask", "Fixed Height Images/, stressed", 5,
            "plant-only LiDAR mesh", "perturbations with perfect ranking",
            f"{v['n_rho_perfect']}/{v['n_variants']}")
        add("Segmentation", m, "plant mask", "Fixed Height Images/, stressed", 5,
            "own unperturbed mask", "mean mask IoU", v["mean_iou"])
        add("Segmentation", m, "plant mask", "Fixed Height Images/, stressed", 5,
            "own unperturbed mask", "worst mask IoU", v["worst_iou"])

add("Segmentation", "SAM 2 (sam2_b.pt), old central-ellipse prompt", "plant mask",
    "Fixed Height Images/", 5, "HSV mask", "IoU on the two large plants", "0.000",
    status="diagnosed failure",
    note="the prompt seeded on the concrete floor, so SAM 2 segmented the floor. "
         "Not a model failure")
add("Segmentation", "YOLO-guided mask", "plant mask", "field images (batch)", 20,
    "none", "-", "-", status="no GT",
    note="batch_process.py ran it over field photos; no ground truth exists for those "
         "images so no accuracy number can be produced")
add("Segmentation", "Trained detector plt.pt (Elements drive)", "plant mask",
    "Elements 25_multview", 5, "none", "volume produced", "~122 cm3/plant",
    status="plausibility only",
    note="from the 2026-07-07 PoC. Resolved the segmentation blocker there, but no "
         "ground truth on that data, so this is a sanity magnitude, not accuracy")

gate = load("mask_quality_gate.json")
if gate:
    add("Segmentation", "Mask quality gate", "safety check",
        "Fixed Height Images/, stressed", 5, "manual inspection",
        "good masks accepted", gate["summary"]["good_accepted"])
    add("Segmentation", "Mask quality gate", "safety check",
        "Fixed Height Images/, stressed", 5, "manual inspection",
        "known-bad masks caught", gate["summary"]["bad_caught"])

# ===========================================================================
# D. SCALE / ANCHOR METHODS
# ===========================================================================
if sa:
    for anchor, key, spread in (("global median anchor", "ratio_median", "spread_median_cm"),
                                ("support-surface, median", "ratio_sup_med", "spread_sup_cm"),
                                ("support-surface, plane fit", "ratio_sup_plane", "spread_sup_cm")):
        kn_rows = [r for r in sa if r["type"] == "known" and r["model"] == "M3D"]
        vals = [f(r[key]) for r in kn_rows]
        add("Scale / anchor", anchor, "metric anchoring", "known objects", len(kn_rows),
            "tape-measured true volume", "estimated / true (Metric3D)",
            ", ".join(f"{v:.2f}" for v in vals))
        sp = [f(r[spread]) for r in sa if r["type"] == "plant"]
        add("Scale / anchor", anchor, "metric anchoring", "Fixed Height Images/", 5,
            "-", "flatness of the reference surface (cm, p90)",
            f"{min(sp):.1f}-{max(sp):.1f}")

add("Scale / anchor", "In-frame checkerboard", "metric anchoring",
    "Images/ (checkerboard)", 5, "-", "-", "used, then dropped", status="superseded",
    note="replaced by the fixed 100 cm rig height; a robot cannot carry a checkerboard")

dep = load("deployment_sensitivity.json")
if dep:
    for fault in dict.fromkeys(r["fault"] for r in dep):
        sub = [r for r in dep if r["fault"] == fault]
        add("Scale / anchor", "Fixed rig height + calibrated fx", "metric anchoring",
            "Fixed Height Images/, stressed", 5, "plant-only LiDAR mesh",
            f"{fault.split(' (')[0]}: shift in litres",
            f"{max(abs(1 - r['vol_ratio_vs_correct']) for r in sub)*100:.0f}%")
        add("Scale / anchor", "Fixed rig height + calibrated fx", "metric anchoring",
            "Fixed Height Images/, stressed", 5, "plant-only LiDAR mesh",
            f"{fault.split(' (')[0]}: worst Spearman",
            round(min(r["spearman"] for r in sub), 3))

# ===========================================================================
# E. OUTPUT HEADS
# ===========================================================================
if ts:
    s = ts["summary"]
    add("Output head", "Single-stage continuous volume", "output",
        "Fixed Height Images/, stressed", 5, "plant-only LiDAR mesh",
        "stress conditions with perfect ranking",
        f"{s['ranking_perfect']}/{s['n_stress_conditions']}")
    add("Output head", "Two-stage Small/Medium/High then value", "output",
        "Fixed Height Images/, stressed", 5, "plant-only LiDAR mesh",
        "stress conditions with perfect class",
        f"{s['smh_perfect']}/{s['n_stress_conditions']}")
    for rule, d in s["class_rules"].items():
        add("Output head", f"class boundaries: {rule}", "output",
            "Fixed Height Images/", 5, "plant-only LiDAR mesh", "edges (L)",
            " and ".join(f"{e:.2f}" for e in d["edges_L"]),
            note=f"groups S/M/H = {d['counts']['Small']}/{d['counts']['Medium']}/{d['counts']['High']}")


# ===========================================================================
def main():
    fams = list(dict.fromkeys(r["family"] for r in ROWS))
    for fam in fams:
        print("\n" + "=" * 132)
        print(fam.upper())
        print("=" * 132)
        sub = [r for r in ROWS if r["family"] == fam]
        last = None
        for r in sub:
            key = (r["model"], r["role"])
            if key != last:
                print(f"\n  {r['model']}   [{r['role']}]"
                      + ("" if r["status"] == "measured" else f"   <{r['status']}>"))
                last = key
            print(f"      {r['dataset']:<32}n={str(r['n']):<4}"
                  f"{r['reference']:<28}{r['metric']:<44}{str(r['value']):>10}")

    with open(R / "all_models_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "model", "role", "dataset", "n",
                                           "reference", "metric", "value", "status", "note"])
        w.writeheader()
        w.writerows(ROWS)

    with open(R / "all_models_metrics.md", "w") as fh:
        fh.write("# Every model tried, with metrics\n\n")
        fh.write("Generated by `all_models_metrics.py`; values are read from `results/` at "
                 "run time.\n\n**Read the reference column before comparing rows.** Water "
                 "displacement measures solid tissue (~250 cm3); the LiDAR mesh measures the "
                 "canopy envelope (~5-22 L). They differ by ~100x.\n")
        for fam in fams:
            fh.write(f"\n## {fam}\n\n")
            fh.write("| model | role | dataset | n | reference | metric | value | status | note |\n")
            fh.write("|---|---|---|---|---|---|---|---|---|\n")
            for r in [x for x in ROWS if x["family"] == fam]:
                fh.write(f"| {r['model']} | {r['role']} | {r['dataset']} | {r['n']} | "
                         f"{r['reference']} | {r['metric']} | {r['value']} | "
                         f"{r['status']} | {r['note']} |\n")

    print(f"\n\nWrote results/all_models_metrics.csv and .md  ({len(ROWS)} rows, "
          f"{len(set(r['model'] for r in ROWS))} distinct models)")


if __name__ == "__main__":
    main()
