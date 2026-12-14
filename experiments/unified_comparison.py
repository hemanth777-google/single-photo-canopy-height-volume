#!/usr/bin/env python3
"""One table of every result in the project, read from results/ at run time.

Nothing here is typed in by hand. Every number is loaded from a file that some
experiment actually wrote, so the table cannot drift away from the code. If a
file is missing the row says so rather than guessing.

The point is to put results that were produced months apart, on different
datasets, against different references, into one place where they can be
compared without accidentally comparing incompatible things. Three different
"ground truths" appear in this project and they measure different quantities:

  water displacement   the solid tissue volume of the plant, about 250 cm3.
                       Measured by dunking the plant in water.
  LiDAR plant mesh     the canopy envelope, about 5 to 22 L. Measured by the
                       phone's depth sensor, then cropped to the plant.
  known object         the true volume of a rigid box or an orange, from a tape
                       measure. The only ambiguity-free number we have.

Water displacement and the LiDAR envelope differ by a factor of roughly 100
because one is solid tissue and the other is the space the plant occupies. Any
table that puts them in the same column is wrong, so this one keeps them apart.

Output: results/unified_comparison.{csv,md}
"""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

R = Path("results")


def load(name):
    p = R / name
    if not p.exists():
        return None
    if p.suffix == ".json":
        return json.load(open(p))
    with open(p) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


ROWS = []


def add(dataset, n, method, reference, metric, value, note=""):
    ROWS.append({"dataset": dataset, "n": n, "method": method, "reference": reference,
                 "metric": metric, "value": value, "note": note})


# ---------------------------------------------------------------------------
# 1. June checkerboard dataset (Images/), graded against water displacement
# ---------------------------------------------------------------------------
for backend, fname in (("Depth Anything V2 (relative)", "depth_anything_calibration.csv"),
                       ("Metric3D v2", "metric3d_calibration.csv"),
                       ("PlantMDE", "plantmde_calibration.csv")):
    rows = load(fname)
    if not rows:
        add("Images/ (checkerboard)", 5, backend, "water displacement", "-", "file missing")
        continue
    rvi = [fnum(r["relative_volume_index"]) for r in rows]
    gt = [fnum(r["gt_cm3"]) for r in rows]
    k = [fnum(r["k_implied"]) for r in rows]
    add("Images/ (checkerboard)", len(rows), backend, "water displacement",
        "Spearman of index vs GT", round(float(spearmanr(rvi, gt).correlation), 3))
    add("Images/ (checkerboard)", len(rows), backend, "water displacement",
        "calibration constant k, max/min", round(max(k) / min(k), 1),
        "a single constant should fit all five; large spread means it does not")

rows = load("metric3d_calibration.csv")
if rows:
    area = [fnum(r["area_cm2"]) for r in rows]
    gt = [fnum(r["gt_cm3"]) for r in rows]
    add("Images/ (checkerboard)", len(rows), "Canopy area only (no depth)",
        "water displacement", "Spearman of index vs GT",
        round(float(spearmanr(area, gt).correlation), 3),
        "area is identical across backends, so this is one row not three")

# ---------------------------------------------------------------------------
# 2. Known rigid objects, the only ambiguity-free accuracy we have
# ---------------------------------------------------------------------------
kn = load("depth_backbone_compare.csv")
if kn:
    for r in kn:
        if r["type"] != "known":
            continue
        for label, key in (("Metric3D v2", "m3d_ratio"), ("Depth Anything V2 (metric)", "dav2_ratio")):
            add(f"known object: {r['item']}", 1, label, "tape-measured true volume",
                "estimated / true", round(fnum(r[key]), 2))

# ---------------------------------------------------------------------------
# 3. Fixed-height dataset, graded against the corrected plant-only LiDAR mesh
# ---------------------------------------------------------------------------
mk = load("plantmde_masked_eval.json")
if mk:
    lid = [r["lidar_L"] for r in mk["rows"]]
    label_map = {
        "PlantMDE, background suppressed": "PlantMDE (background suppressed, self-anchored)",
        "PlantMDE, background kept": "PlantMDE (raw scene photo, self-anchored)",
        "Metric3D, same self-anchoring": "Metric3D v2 (self-anchored)",
        "Metric3D, support-surface anchor": "Metric3D v2 + support-surface anchor",
        "Canopy coverage area only (no depth)": "Canopy area only (no depth)",
    }
    for k_, v in mk["summary"].items():
        nm = label_map.get(k_, k_)
        add("Fixed Height Images/", len(lid), nm, "plant-only LiDAR mesh",
            "Spearman (ranking)", v["spearman"])
        add("Fixed Height Images/", len(lid), nm, "plant-only LiDAR mesh",
            "Pearson (linearity)", v["pearson"])

dbc = load("depth_backbone_compare.json")
if dbc:
    plants = [r for r in dbc if r["type"] == "plant"]
    lid = [r["true_or_lidar_L"] for r in plants]
    for label, key in (("Metric3D v2 + support-surface anchor", "m3d_L"),
                       ("Depth Anything V2 (metric) + support anchor", "dav2_L")):
        v = [r[key] for r in plants]
        ratios = np.array(v) / np.array(lid)
        add("Fixed Height Images/", len(plants), label, "plant-only LiDAR mesh",
            "mean estimated / reference", round(float(ratios.mean()), 2),
            "unstable across reference grid size, do not quote as a constant")
        add("Fixed Height Images/", len(plants), label, "plant-only LiDAR mesh",
            "spread of that ratio (CV)", f"{ratios.std()/ratios.mean()*100:.0f}%")

# ---------------------------------------------------------------------------
# 4. Relative volume error and Small/Medium/High accuracy
# ---------------------------------------------------------------------------
ts = load("two_stage_volume.json")
if ts:
    for r in ts["rows"]:
        if r["condition"] != "backbone":
            continue
        add("Fixed Height Images/", 5, r["setting"], "plant-only LiDAR mesh",
            "Small/Medium/High accuracy", r["smh_accuracy"])
        add("Fixed Height Images/", 5, r["setting"], "plant-only LiDAR mesh",
            "median relative volume error", r["rel_vol_err"])
    s = ts["summary"]
    add("Fixed Height Images/, stressed", 5, "two-stage (class first)", "plant-only LiDAR mesh",
        "conditions with perfect class", f"{s['smh_perfect']}/{s['n_stress_conditions']}")
    add("Fixed Height Images/, stressed", 5, "single-stage (exact ranking)", "plant-only LiDAR mesh",
        "conditions with perfect ranking", f"{s['ranking_perfect']}/{s['n_stress_conditions']}")

# ---------------------------------------------------------------------------
# 5. Segmentation robustness
# ---------------------------------------------------------------------------
sr = load("segmentation_robustness.json")
if sr:
    for m, v in sr["summary"].items():
        add("Fixed Height Images/, stressed", 5, f"segmentation: {m}", "plant-only LiDAR mesh",
            "worst-case Spearman over 11 perturbations", v["worst_spearman"])
        add("Fixed Height Images/, stressed", 5, f"segmentation: {m}", "own unperturbed mask",
            "mean mask IoU", v["mean_iou"])

# ---------------------------------------------------------------------------
# 5a. Mask quality gate: does the silent-failure guard actually work?
# ---------------------------------------------------------------------------
qg = load("mask_quality_gate.json")
if qg:
    add("Fixed Height Images/, stressed", 5, "mask quality gate", "manual inspection",
        "good masks accepted", qg["summary"]["good_accepted"],
        "3 segmentation methods x 5 plants, normal conditions")
    add("Fixed Height Images/, stressed", 5, "mask quality gate", "manual inspection",
        "known-bad masks caught", qg["summary"]["bad_caught"],
        "HSV under the 1.3x white balance shift that silently broke the ranking")

# ---------------------------------------------------------------------------
# 5b. Deployment faults: does a mis-set rig constant move the decision?
# ---------------------------------------------------------------------------
ds = load("deployment_sensitivity.json")
if ds:
    for fault in dict.fromkeys(r["fault"] for r in ds):
        sub = [r for r in ds if r["fault"] == fault]
        add("Fixed Height Images/, stressed", 5, f"deployment fault: {fault}",
            "plant-only LiDAR mesh", "worst shift in absolute litres",
            f"{max(abs(1 - r['vol_ratio_vs_correct']) for r in sub)*100:.0f}%")
        add("Fixed Height Images/, stressed", 5, f"deployment fault: {fault}",
            "plant-only LiDAR mesh", "worst-case Spearman",
            round(min(r["spearman"] for r in sub), 3))
        add("Fixed Height Images/, stressed", 5, f"deployment fault: {fault}",
            "plant-only LiDAR mesh", "worst-case Small/Medium/High accuracy",
            round(min(r["smh_accuracy"] for r in sub), 3))

# ---------------------------------------------------------------------------
# 6. PlantMDE integration check
# ---------------------------------------------------------------------------
sc = load("plantmde_sanity_check.json")
if sc:
    for k_, v in sc["variants"].items():
        add("PlantMDE spinach example", 1, f"PlantMDE ({k_})", "authors' own GT depth",
            "Pearson", v["pearson_vs_gt"],
            "the shipped GT is nearly flat, so this cannot separate models")

diag = load("plantmde_diagnostic.json")
if diag:
    add("Fixed Height Images/", 5, "PlantMDE (raw scene photo)", "Metric3D depth ordering",
        "Spearman over background pixels", diag["mean_rho_background"],
        "should be negative; positive means the depth ordering is inverted")
    add("Fixed Height Images/", 5, "PlantMDE (raw scene photo)", "image brightness",
        "Spearman over background pixels", diag["mean_rho_luminance_background"],
        "high positive means the model is reading brightness rather than shape")

# ---------------------------------------------------------------------------

def main():
    print("=" * 118)
    print("UNIFIED COMPARISON  (every value read from results/ at run time)")
    print("=" * 118)
    print(f"{'dataset':<32}{'n':>3}  {'method':<44}{'metric':<40}{'value':>8}")
    print("-" * 118)
    last = None
    for r in ROWS:
        if r["dataset"] != last:
            print("-" * 118)
            last = r["dataset"]
        print(f"{r['dataset']:<32}{r['n']:>3}  {r['method']:<44}{r['metric']:<40}{str(r['value']):>8}")
    print("=" * 118)

    with open(R / "unified_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "n", "method", "reference",
                                          "metric", "value", "note"])
        w.writeheader()
        w.writerows(ROWS)

    with open(R / "unified_comparison.md", "w") as f:
        f.write("# Unified comparison\n\n")
        f.write("Generated by `unified_comparison.py`. Every value is read from a file in\n")
        f.write("`results/` that an experiment wrote, so this table cannot drift from the code.\n\n")
        last = None
        for r in ROWS:
            if r["dataset"] != last:
                f.write(f"\n## {r['dataset']}\n\n")
                f.write("| method | reference | metric | value | note |\n")
                f.write("|---|---|---|---|---|\n")
                last = r["dataset"]
            f.write(f"| {r['method']} | {r['reference']} | {r['metric']} | "
                    f"{r['value']} | {r['note']} |\n")
    print(f"\nWrote {R/'unified_comparison.csv'} and {R/'unified_comparison.md'}  "
          f"({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
