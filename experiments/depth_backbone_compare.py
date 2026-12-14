#!/usr/bin/env python3
"""Depth-backbone A/B: Depth Anything V2 (Metric, Indoor) vs Metric3D v2.

0721 plan item: "a different depth backbone may beat Metric3D on this scene;
the known-object harness now measures any swap objectively."

Both models run through the SAME calibration-free pipeline:
  metric depth (m) -> anchor to the support surface -> integrate canopy volume.
Grading:
  - known rigid objects (box, orange): est/true is ambiguity-free
  - 5 plants: img volume vs the plant-only LiDAR reference

We use the METRIC DA-V2 checkpoint (not the relative/disparity one already in
volume_estimator) because the anchor needs true depth: a single soil-scale
cannot remove the affine ambiguity of relative disparity, but it can be applied
fairly to any metric depth map -- exactly as it is to Metric3D.

REVISED 2026-08-10. The first run of this A/B was graded on two broken pieces:
  * the global-median anchor, which on this dataset pins H to a depth between the
    board and the floor (see support_surface_anchor.py), and
  * the old LiDAR height-field, which had an upside-down ground normal on `Long`
    and an aliased grid (see mesh_plant_volume.py).
Both are fixed here. Metric3D's numbers are also RECOMPUTED rather than read from
hardcoded constants, so the two backbones are genuinely measured the same way --
the old constants disagreed with a live recompute (box 0.80 quoted vs 0.77).
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr, pearsonr

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, gt_oz, ROOT
from reconstruct_volume import segment_plant, load_image, get_metric3d_depth
from canopy_volume import anchor_and_measure, OZ_TO_CM3
from support_surface_anchor import anchor_and_measure_support
from segment_object import segment_object

DA_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
CACHE = Path("results/depth_cache")
CACHE.mkdir(parents=True, exist_ok=True)
ND = ROOT / "new dataset"

# Known objects. The two cache stems differ because the M3D maps were written by
# an earlier script that keyed on the filename, not the display name.
KNOWN = [
    ("Large box", ND / "Largebox_39cmx27.5cmx21.5cm.jpeg",
     "Largebox_39cmx27.5cmx21.5cm_m3d", "Large_box_dav2", 39 * 27.5 * 21.5 / 1000),
    ("Orange", ND / "orange_8.72 OZ.jpeg",
     "orange_8.72_OZ_m3d", "Orange_dav2", 8.72 * OZ_TO_CM3 / 1000),
]

_pipe = None


def dav2_metric_depth(rgb, cache_key):
    """Metric depth (m), higher=farther. Cached to results/depth_cache/*.npy."""
    cpath = CACHE / f"{cache_key}.npy"
    if cpath.exists():
        return np.load(cpath)
    global _pipe
    if _pipe is None:
        from transformers import pipeline
        print(f"  loading {DA_MODEL} (CPU) ...")
        _pipe = pipeline("depth-estimation", model=DA_MODEL, device=-1)
    from PIL import Image
    out = _pipe(Image.fromarray(rgb))
    d = out.get("predicted_depth", out.get("depth"))
    if hasattr(d, "detach"):
        d = d.detach().squeeze().cpu().numpy()
    d = np.asarray(d, dtype=np.float32).squeeze()
    d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]))
    np.save(cpath, d)
    return d


def m3d_metric_depth(rgb, fx, cache_key):
    cpath = CACHE / f"{cache_key}.npy"
    if cpath.exists():
        return np.load(cpath)
    d = get_metric3d_depth(rgb, fx)
    np.save(cpath, d)
    return d


def measure(path, mask, m3d_key, dav2_key, anchor):
    """Volume in litres from each backbone, measured identically."""
    bgr = load_image(str(path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fx, fy, cx, cy, _ = intrinsics_for(str(path))
    out = {}
    for label, depth in (("m3d", m3d_metric_depth(rgb, fx, m3d_key)),
                         ("dav2", dav2_metric_depth(rgb, dav2_key))):
        if depth.shape != mask.shape:
            depth = cv2.resize(depth, (mask.shape[1], mask.shape[0]))
        if anchor == "support":
            r, _, _ = anchor_and_measure_support(depth, mask, RIG_HEIGHT_M, fx, fy)
            spread = r["support_spread_cm_p90"]
        else:
            r, _, _ = anchor_and_measure(depth, mask, RIG_HEIGHT_M, fx, fy)
            spread = r["soil_fit_spread_cm_p90"]
        out[label] = (r["volume_cm3"] / 1000, spread)
    return out


def load_reference():
    p = Path("results/mesh_plant_volume.json")
    if p.exists():
        return {r["mesh"]: r["plant_L"] for r in json.load(open(p))}, "plant_only"
    p = Path("results/mesh_reference_volume.json")
    return {r["mesh"]: r["heightfield_L"] for r in json.load(open(p))}, "legacy"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=["support", "median"], default="support",
                    help="support = fixed anchor (default); median = reproduce the old run")
    args = ap.parse_args()

    ref, ref_kind = load_reference()
    print(f"anchor={args.anchor}   LiDAR reference={ref_kind}")
    rows = []

    print("\n===== KNOWN OBJECTS (ambiguity-free) =====")
    print(f"{'object':<12}{'true_L':>8}{'M3D_L':>8}{'M3D/tru':>9}"
          f"{'DAv2_L':>9}{'DAv2/tru':>10}{'sprM3D':>8}{'sprDAv2':>9}")
    print("-" * 73)
    for name, path, m3d_key, dav2_key, true_L in KNOWN:
        mask = segment_object(load_image(str(path)), use_sam=True)
        r = measure(path, mask, m3d_key, dav2_key, args.anchor)
        (m_L, m_s), (d_L, d_s) = r["m3d"], r["dav2"]
        rows.append({"item": name, "type": "known", "true_or_lidar_L": round(true_L, 3),
                     "m3d_L": round(m_L, 3), "dav2_L": round(d_L, 3),
                     "m3d_ratio": round(m_L / true_L, 3), "dav2_ratio": round(d_L / true_L, 3),
                     "m3d_spread_cm": m_s, "dav2_spread_cm": d_s})
        print(f"{name:<12}{true_L:>8.3f}{m_L:>8.3f}{m_L/true_L:>9.2f}"
              f"{d_L:>9.3f}{d_L/true_L:>10.2f}{m_s:>8.1f}{d_s:>9.1f}")

    print("\n===== 5 PLANTS (vs plant-only LiDAR reference) =====")
    print(f"{'plant':<24}{'LiDAR_L':>9}{'M3D_L':>8}{'M3D/Li':>8}"
          f"{'DAv2_L':>9}{'DAv2/Li':>9}")
    print("-" * 67)
    m_vals, d_vals, l_vals = [], [], []
    for photo in sorted(ROOT.glob("*.JPG")):
        mask = segment_plant(load_image(str(photo)))
        stem = photo.stem.replace(" ", "_")
        r = measure(photo, mask, f"{stem}_m3d", f"{stem}_dav2", args.anchor)
        (m_L, m_s), (d_L, d_s) = r["m3d"], r["dav2"]
        lidar = ref[PAIRING[photo.name]]
        m_vals.append(m_L); d_vals.append(d_L); l_vals.append(lidar)
        rows.append({"item": photo.name, "type": "plant", "water_gt_oz": gt_oz(photo.name),
                     "true_or_lidar_L": round(lidar, 3),
                     "m3d_L": round(m_L, 3), "dav2_L": round(d_L, 3),
                     "m3d_ratio": round(m_L / lidar, 3), "dav2_ratio": round(d_L / lidar, 3),
                     "m3d_spread_cm": m_s, "dav2_spread_cm": d_s})
        print(f"{photo.stem:<24}{lidar:>9.2f}{m_L:>8.2f}{m_L/lidar:>8.2f}"
              f"{d_L:>9.2f}{d_L/lidar:>9.2f}")

    print(f"\n{'backbone':<10}{'mean':>7}{'median':>8}{'min':>7}{'max':>7}"
          f"{'CV':>7}{'Spearman':>10}{'Pearson':>9}")
    print("-" * 65)
    for label, v in (("Metric3D", m_vals), ("DA-V2", d_vals)):
        ratios = np.array(v) / np.array(l_vals)
        print(f"{label:<10}{ratios.mean():>7.2f}{np.median(ratios):>8.2f}"
              f"{ratios.min():>7.2f}{ratios.max():>7.2f}"
              f"{ratios.std()/ratios.mean()*100:>6.0f}%"
              f"{spearmanr(v, l_vals).correlation:>10.3f}{pearsonr(v, l_vals)[0]:>9.3f}")

    suffix = "" if args.anchor == "support" else "_mediananchor"
    json.dump(rows, open(f"results/depth_backbone_compare{suffix}.json", "w"), indent=2)
    keys = ["item", "type", "true_or_lidar_L", "water_gt_oz", "m3d_L", "dav2_L",
            "m3d_ratio", "dav2_ratio", "m3d_spread_cm", "dav2_spread_cm"]
    with open(f"results/depth_backbone_compare{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    print(f"\nSaved results/depth_backbone_compare{suffix}.{{json,csv}}")


if __name__ == "__main__":
    main()
