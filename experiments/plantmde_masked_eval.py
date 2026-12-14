#!/usr/bin/env python3
"""PlantMDE under its INTENDED protocol: background suppressed before inference.

Why this is a different experiment from plantmde_diagnostic.py
--------------------------------------------------------------
plantmde_diagnostic.py fed raw scene photos to PlantMDE and found the background
inverted (dark board -> zero disparity, bright floor -> nearest). Reading the
authors' notebook (MDE_organ_wise.ipynb, cell 3) shows why: their own protocol
replaces the background with flat grey before inference,

    image[rgb_mask == 0] = [70, 70, 70]

so PlantMDE is a PLANT-REGION model by construction and was never meant to see a
raw scene. Running it on our rig without that step was using it out of spec.

This script runs it in spec, and asks the only question that matters for us:
with the background suppressed, can PlantMDE rank the five plants by volume?

The scale problem, stated honestly
----------------------------------
With the background zeroed there is no support surface left in PlantMDE's output,
so the support-surface anchor cannot be used. PlantMDE is also affine-ambiguous
(d = alpha/z + beta with alpha, beta unknown per image), and with no in-frame
reference object neither constant is recoverable. So METRIC volume from PlantMDE
alone is not obtainable on this rig, and we do not claim it.

What is still testable, and is what the robot actually needs, is RANKING. We
build a self-anchored relative volume index that needs no background:

    d_ref = 5th percentile of disparity INSIDE the plant mask   (the plant base,
            the farthest plant point, which physically rests on the board)
    relief_i = max(d_i - d_ref, 0)
    RVI = sum(relief_i) * (H/fx)^2                              (plant pixels)

The (H/fx)^2 term is the metric pixel footprint at the known rig height, which is
identical for all five photos, so it changes no ranking. RVI is comparable across
images only if PlantMDE's alpha is stable across images; if it is not, the
ranking will break, and that is precisely the finding we want either way.

Baselines run through the identical self-anchoring so the comparison is fair:
  * Metric3D, self-anchored the same way (isolates the anchor from the backbone)
  * Metric3D, support-surface anchored (the current pipeline, for reference)
  * canopy coverage AREA alone (needs no depth at all - the 0721 fallback signal)

We also run PlantMDE with the background KEPT under the same self-anchoring, to
show how much of the failure the background step alone accounts for.

Output: results/plantmde_masked_eval.{csv,json}
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr, pearsonr

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, ROOT
from reconstruct_volume import segment_plant, load_image, get_metric3d_depth
from support_surface_anchor import anchor_and_measure_support

CACHE = Path("results/depth_cache")
CACHE.mkdir(parents=True, exist_ok=True)
GREY = 70          # the authors' background fill value
BASE_PCT = 5       # percentile inside the mask taken as the plant base

_pmde = None


def _backend():
    global _pmde
    if _pmde is None:
        from volume_estimator.depth.plantmde import PlantMDEBackend
        print("  loading PlantMDE (DPT + DINOv2 ViT-S, CPU) ...")
        _pmde = PlantMDEBackend()
    return _pmde


def plantmde_masked(rgb, mask, stem):
    """PlantMDE disparity with the background replaced by flat grey, as intended."""
    p = CACHE / f"{stem}_pmde_masked.npy"
    if p.exists():
        return np.load(p)
    fed = rgb.copy()
    fed[~mask] = GREY
    d = _backend().get_depth(fed).astype(np.float32)
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]))
    np.save(p, d)
    return d


def plantmde_raw(rgb, stem):
    p = CACHE / f"{stem}_pmde.npy"
    if p.exists():
        return np.load(p)
    d = _backend().get_depth(rgb).astype(np.float32)
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]))
    np.save(p, d)
    return d


def m3d_depth(rgb, fx, stem):
    p = CACHE / f"{stem}_m3d.npy"
    if p.exists():
        return np.load(p)
    d = get_metric3d_depth(rgb, fx)
    np.save(p, d)
    return d


def self_anchored_index(field, mask, fx, higher_is_closer, base_pct=BASE_PCT):
    """Relief integrated over the mask, referenced to the mask's own base.

    Uses no background pixel at all, so it works on a background-suppressed map.
    Returns an index in (field units) * m^2.
    """
    v = field[mask].astype(np.float64)
    if not higher_is_closer:
        v = -v                      # make larger = closer for both conventions
    ref = np.percentile(v, base_pct)
    relief = np.clip(v - ref, 0, None)
    px_area = (RIG_HEIGHT_M / fx) ** 2
    return float(relief.sum() * px_area)


def main():
    ref = {r["mesh"]: r["plant_L"] for r in json.load(open("results/mesh_plant_volume.json"))}

    print("=" * 96)
    print("PlantMDE with the background suppressed (the authors' own protocol)")
    print("Self-anchored relief index: reference = 5th percentile of disparity INSIDE the mask,")
    print("so no background pixel is used and PlantMDE is run exactly in spec.")
    print("=" * 96)

    rows = []
    for photo in sorted(ROOT.glob("*.JPG")):
        stem = photo.stem.replace(" ", "_")
        bgr = load_image(str(photo))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mask = segment_plant(bgr)
        fx, fy, _, _, _ = intrinsics_for(str(photo))
        lidar = ref[PAIRING[photo.name]]

        d_mask = plantmde_masked(rgb, mask, stem)
        d_raw = plantmde_raw(rgb, stem)
        m3d = m3d_depth(rgb, fx, stem)
        if m3d.shape != mask.shape:
            m3d = cv2.resize(m3d, (mask.shape[1], mask.shape[0]))

        sup, _, _ = anchor_and_measure_support(m3d, mask, RIG_HEIGHT_M, fx, fy)

        rows.append({
            "plant": photo.stem,
            "lidar_L": round(lidar, 3),
            "pmde_masked_rvi": round(self_anchored_index(d_mask, mask, fx, True), 6),
            "pmde_rawbg_rvi": round(self_anchored_index(d_raw, mask, fx, True), 6),
            "m3d_selfanchor_rvi": round(self_anchored_index(m3d, mask, fx, False), 6),
            "m3d_support_L": round(sup["volume_cm3"] / 1000, 3),
            "area_cm2": round(float(mask.sum()) * (100.0 * RIG_HEIGHT_M / fx) ** 2, 1),
        })
        print(f"  {photo.stem:<24} lidar={lidar:6.2f} L   "
              f"pmde_masked={rows[-1]['pmde_masked_rvi']:.5f}   "
              f"area={rows[-1]['area_cm2']:8.1f} cm2")

    lid = [r["lidar_L"] for r in rows]

    print("\n" + "=" * 96)
    print("Ranking the five plants against the plant-only LiDAR reference")
    print("Spearman = rank agreement (1.000 = all five ordered correctly).")
    print("Pearson  = straight-line agreement after one global scale factor.")
    print("=" * 96)
    print(f"{'method':<40}{'needs bg?':>11}{'Spearman':>11}{'Pearson':>10}")
    print("-" * 72)

    methods = [
        ("PlantMDE, background suppressed", "pmde_masked_rvi", "no"),
        ("PlantMDE, background kept", "pmde_rawbg_rvi", "no"),
        ("Metric3D, same self-anchoring", "m3d_selfanchor_rvi", "no"),
        ("Metric3D, support-surface anchor", "m3d_support_L", "yes"),
        ("Canopy coverage area only (no depth)", "area_cm2", "no"),
    ]
    summary = {}
    for label, key, needs_bg in methods:
        v = [r[key] for r in rows]
        sp = float(spearmanr(v, lid).correlation)
        pe = float(pearsonr(v, lid)[0])
        summary[label] = {"spearman": round(sp, 3), "pearson": round(pe, 3)}
        print(f"{label:<40}{needs_bg:>11}{sp:>11.3f}{pe:>10.3f}")

    print("-" * 72)
    print("\nNote: 'needs bg?' = whether the method depends on background pixels being")
    print("metrically sensible. Methods marked 'no' would still work if the robot's")
    print("background were cluttered soil rather than a clean board.")

    json.dump({"rows": rows, "summary": summary},
              open("results/plantmde_masked_eval.json", "w"), indent=2)
    with open("results/plantmde_masked_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/plantmde_masked_eval.{json,csv}")


if __name__ == "__main__":
    main()
