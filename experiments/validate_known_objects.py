#!/usr/bin/env python3
"""Absolute-accuracy check: run the FULL single-image pipeline on rigid objects
whose true volume we know exactly, so the estimate can be graded with no
ambiguity (unlike a plant, where the 3D 'truth' is itself a proxy).

  large box  39x27.5x21.5 cm  -> 23.06 L true (solid box: height-field == LxWxH)
  orange     8.72 oz          ->  0.258 L true (sphere: height-field ~1.25x true)

Uses the calibrated per-image intrinsics and SAM2 segmentation.
"""
import cv2, numpy as np
from pathlib import Path
from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M
from canopy_volume import anchor_and_measure
from reconstruct_volume import get_metric3d_depth, load_image
from segment_object import segment_object

ND = Path("Fixed Height Images/new dataset")
OZ = 29.5735
OBJS = [
    {"file": "Largebox_39cmx27.5cmx21.5cm.jpeg", "name": "Large box",
     "true_L": 39*27.5*21.5/1000, "shape": "box  (expect ~1.0x true)"},
    {"file": "orange_8.72 OZ.jpeg", "name": "Orange",
     "true_L": 8.72*OZ/1000, "shape": "sphere (expect ~1.25x true)"},
]

print(f"{'object':<12}{'true_L':>9}{'est_L':>9}{'est/true':>10}   note")
print("-"*60)
for o in OBJS:
    p = ND / o["file"]
    bgr = load_image(str(p))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = segment_object(bgr, use_sam=True)
    fx, fy, cx, cy, ok = intrinsics_for(str(p))
    depth = get_metric3d_depth(rgb, fx)
    res, _, _ = anchor_and_measure(depth, mask, RIG_HEIGHT_M, fx, fy)
    est_L = res["volume_cm3"] / 1000
    print(f"{o['name']:<12}{o['true_L']:>9.3f}{est_L:>9.3f}{est_L/o['true_L']:>10.2f}   {o['shape']}")
    print(f"             mask_px={int(mask.sum()):,}  h_mean={res['canopy_height_mean_cm']}cm "
          f"h_max={res['canopy_height_max_cm']}cm  soil_spread={res['soil_fit_spread_cm_p90']}cm  fx={fx:.0f}")
