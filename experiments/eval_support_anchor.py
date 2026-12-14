#!/usr/bin/env python3
"""Grade the support-surface anchor against the current global-median anchor.

Same harness as depth_backbone_compare.py -- known rigid objects give an
ambiguity-free est/true, the 5 plants are compared to their LiDAR height-field
reference -- but each item is now measured three ways:

    median   : current pipeline (median over ALL background)   [baseline]
    sup-med  : median over the detected support surface only
    sup-plane: plane fit through the support surface (absorbs tilt)

Runs on cached depth maps only, so both backbones are graded with no inference.
"""
import json
import csv
import statistics as st
from pathlib import Path

import cv2
import numpy as np

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, gt_oz, ROOT
from reconstruct_volume import segment_plant, load_image
from canopy_volume import anchor_and_measure, OZ_TO_CM3
from segment_object import segment_object
from support_surface_anchor import anchor_and_measure_support

CACHE = Path("results/depth_cache")
ND = ROOT / "new dataset"

KNOWN = [("Large box", ND / "Largebox_39cmx27.5cmx21.5cm.jpeg",
          "Largebox_39cmx27.5cmx21.5cm_m3d", "Large_box_dav2", 39 * 27.5 * 21.5 / 1000),
         ("Orange", ND / "orange_8.72 OZ.jpeg",
          "orange_8.72_OZ_m3d", "Orange_dav2", 8.72 * OZ_TO_CM3 / 1000)]


def load_depth(key, shape):
    f = CACHE / f"{key}.npy"
    if not f.exists():
        return None
    d = np.load(f)
    if d.shape != shape:
        d = cv2.resize(d, (shape[1], shape[0]))
    return d


def three_ways(depth, mask, fx, fy):
    """(volume_L, spread_cm) for each of the three anchors."""
    base, _, _ = anchor_and_measure(depth, mask, RIG_HEIGHT_M, fx, fy)
    smed, _, _ = anchor_and_measure_support(depth, mask, RIG_HEIGHT_M, fx, fy, use_plane=False)
    spln, _, _ = anchor_and_measure_support(depth, mask, RIG_HEIGHT_M, fx, fy, use_plane=True)
    return {
        "median":    (base["volume_cm3"] / 1000, base["soil_fit_spread_cm_p90"]),
        "sup_med":   (smed["volume_cm3"] / 1000, smed["support_spread_cm_p90"]),
        "sup_plane": (spln["volume_cm3"] / 1000, spln["support_spread_cm_p90"]),
        "_info": spln["support_info"],
    }


def main():
    ref = {r["mesh"]: r for r in json.load(open("results/mesh_reference_volume.json"))}
    rows = []

    print("\n===== KNOWN OBJECTS  (est/true -- ambiguity free) =====")
    print(f"{'object':<12}{'model':<6}{'true_L':>8}"
          f"{'median':>9}{'sup-med':>9}{'sup-pln':>9}   |"
          f"{'sprd_med':>9}{'sprd_sup':>9}")
    print("-" * 82)
    for name, path, m3d_key, dav2_key, true_L in KNOWN:
        bgr = load_image(str(path))
        fx, fy, cx, cy, _ = intrinsics_for(str(path))
        mask = segment_object(bgr, use_sam=True)
        for label, key in (("M3D", m3d_key), ("DAv2", dav2_key)):
            depth = load_depth(key, mask.shape)
            if depth is None:
                continue
            r = three_ways(depth, mask, fx, fy)
            rows.append({"item": name, "type": "known", "model": label,
                         "true_or_lidar_L": round(true_L, 3),
                         "median_L": round(r["median"][0], 3),
                         "sup_med_L": round(r["sup_med"][0], 3),
                         "sup_plane_L": round(r["sup_plane"][0], 3),
                         "ratio_median": round(r["median"][0] / true_L, 3),
                         "ratio_sup_med": round(r["sup_med"][0] / true_L, 3),
                         "ratio_sup_plane": round(r["sup_plane"][0] / true_L, 3),
                         "spread_median_cm": r["median"][1],
                         "spread_sup_cm": r["sup_plane"][1],
                         "support_method": r["_info"]["method"]})
            print(f"{name:<12}{label:<6}{true_L:>8.3f}"
                  f"{r['median'][0]/true_L:>9.2f}{r['sup_med'][0]/true_L:>9.2f}"
                  f"{r['sup_plane'][0]/true_L:>9.2f}   |"
                  f"{r['median'][1]:>9.1f}{r['sup_plane'][1]:>9.1f}")

    print("\n===== 5 PLANTS  (img/LiDAR height-field) =====")
    print(f"{'plant':<24}{'model':<6}{'LiDAR_L':>8}"
          f"{'median':>9}{'sup-med':>9}{'sup-pln':>9}   |"
          f"{'sprd_med':>9}{'sprd_sup':>9}")
    print("-" * 90)
    acc = {k: {"median": [], "sup_med": [], "sup_plane": []} for k in ("M3D", "DAv2")}
    for photo in sorted(ROOT.glob("*.JPG")):
        bgr = load_image(str(photo))
        fx, fy, cx, cy, _ = intrinsics_for(str(photo))
        mask = segment_plant(bgr)
        lidar = ref[PAIRING[photo.name]]["heightfield_L"]
        stem = photo.stem.replace(" ", "_")
        for label, key in (("M3D", f"{stem}_m3d"), ("DAv2", f"{stem}_dav2")):
            depth = load_depth(key, mask.shape)
            if depth is None:
                continue
            r = three_ways(depth, mask, fx, fy)
            for k in ("median", "sup_med", "sup_plane"):
                acc[label][k].append(r[k][0] / lidar)
            rows.append({"item": photo.name, "type": "plant", "model": label,
                         "water_gt_oz": gt_oz(photo.name),
                         "true_or_lidar_L": round(lidar, 3),
                         "median_L": round(r["median"][0], 3),
                         "sup_med_L": round(r["sup_med"][0], 3),
                         "sup_plane_L": round(r["sup_plane"][0], 3),
                         "ratio_median": round(r["median"][0] / lidar, 3),
                         "ratio_sup_med": round(r["sup_med"][0] / lidar, 3),
                         "ratio_sup_plane": round(r["sup_plane"][0] / lidar, 3),
                         "spread_median_cm": r["median"][1],
                         "spread_sup_cm": r["sup_plane"][1],
                         "support_method": r["_info"]["method"]})
            print(f"{photo.stem:<24}{label:<6}{lidar:>8.2f}"
                  f"{r['median'][0]/lidar:>9.2f}{r['sup_med'][0]/lidar:>9.2f}"
                  f"{r['sup_plane'][0]/lidar:>9.2f}   |"
                  f"{r['median'][1]:>9.1f}{r['sup_plane'][1]:>9.1f}")

    print("\n===== SUMMARY: img/LiDAR ratio over the 5 plants =====")
    print(f"{'model':<6}{'anchor':<11}{'mean':>7}{'median':>8}{'min':>7}{'max':>7}"
          f"{'spread(max/min)':>17}")
    print("-" * 63)
    for label in ("M3D", "DAv2"):
        for k in ("median", "sup_med", "sup_plane"):
            v = acc[label][k]
            if not v:
                continue
            print(f"{label:<6}{k:<11}{st.mean(v):>7.2f}{st.median(v):>8.2f}"
                  f"{min(v):>7.2f}{max(v):>7.2f}{max(v)/min(v):>17.2f}")

    json.dump(rows, open("results/support_anchor_eval.json", "w"), indent=2)
    keys = ["item", "type", "model", "water_gt_oz", "true_or_lidar_L",
            "median_L", "sup_med_L", "sup_plane_L",
            "ratio_median", "ratio_sup_med", "ratio_sup_plane",
            "spread_median_cm", "spread_sup_cm", "support_method"]
    with open("results/support_anchor_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})
    print("\nSaved results/support_anchor_eval.{json,csv}")


if __name__ == "__main__":
    main()
