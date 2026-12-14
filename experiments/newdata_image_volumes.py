#!/usr/bin/env python3
"""STEP 3 of the confirmatory analysis: image volumes for the 19 retained subjects.

Runs ONLY after `newdata_reference.py` has computed, audited and frozen the
reference (PREREGISTRATION §6 steps 1-2, frozen hash recorded in §9 D6). Nothing
in this file reads the reference; the scoring is a separate step, so the volumes
cannot be tuned while looking at how well they score.

THE METHOD MATRIX. The paper's question is not "does our pipeline work" but
"which pipeline is right for single-image plant volume", so every axis that has
ever been contested in this project is varied here, and each level is one that
already has evidence behind it:

  depth backbone   metric3d  -- the integrated default
                   dav2      -- Depth Anything V2. The 0810 A/B ended in a wash
                                once the anchor was fixed, so S2 requires both.
  segmentation     hsv             -- frozen default, reproduces published numbers
                   support_contrast-- colour-agnostic; survives the 1.3x white
                                      balance shift that takes HSV to rho 0.000
                   sam2            -- learned, class-agnostic
  anchor           support   -- fits the support surface (the 0810 fix)
                   median    -- the pre-0810 global-median anchor, kept so the
                                bug's effect is measurable rather than asserted
  comparator       area      -- depth-free canopy coverage area (S7). Volume has
                               to beat or match this or the depth step is not
                               earning its place.

PER-SUBJECT CORRECTIONS, both known exactly and both decided before any score:

  camera height   `Plant 4` was shot at 122 cm, everything else at 100 cm.
                  Volume goes as H^3, so it is run at its own H rather than
                  pooled at 1.0 m, which would inflate it 1.816x.
  focal length    A cropped frame keeps the pixel angular size of the original,
                  so its true fx is the UNCROPPED one. `intrinsics_for`-style
                  scaling by the image long edge would under-read fx by
                  native/actual and, since V is proportional to 1/fx^2, inflate
                  volume by (native/actual)^2. Corrected here.

Writes results/newdata/image_volumes.{json,csv}. Depth is cached, so re-runs are
seconds rather than minutes.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from canopy_volume import anchor_and_measure
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX
from reconstruct_volume import get_metric3d_depth
from segment_plant_sam import segment_plant_checked
from support_surface_anchor import anchor_and_measure_support

MANIFEST = Path("results/newdata/manifest.json")
REFERENCE = Path("results/newdata/reference.json")
OUT = Path("results/newdata")
CACHE = Path("results/depth_cache")

LONG_PX = 1920
NATIVE_LONG = 8064.0        # iPhone 16 Pro Max 48 MP long edge
NATIVE_SIZES = {(6048, 8064), (8064, 6048), (5712, 4284), (4284, 5712)}

# §3.3 E2, decided from mesh + tape before any image volume existed (§9 D6).
EXCLUDE = {"plant 5", "weed 3", "weed 5"}

SEGS = ["hsv", "support_contrast", "sam2"]
BACKBONES = ["metric3d", "dav2"]
ANCHORS = ["support", "median"]

_pipe = None


def load_photo(s: dict):
    """EXIF-oriented RGB at LONG_PX, with the fx that frame actually implies."""
    im = ImageOps.exif_transpose(Image.open(s["photo_assembled"])).convert("RGB")
    w, h = im.size
    sc = LONG_PX / max(w, h)
    im = im.resize((round(w * sc), round(h * sc)), Image.LANCZOS)
    rgb = np.asarray(im)

    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX
    cropped = (s["photo_w"], s["photo_h"]) not in NATIVE_SIZES
    if cropped:
        fx *= NATIVE_LONG / max(s["photo_w"], s["photo_h"])
    return rgb, float(fx), cropped


def dav2_depth(rgb, key):
    global _pipe
    f = CACHE / f"{key}_dav2.npy"
    if f.exists():
        return np.load(f)
    if _pipe is None:
        from transformers import pipeline
        _pipe = pipeline("depth-estimation",
                         model="depth-anything/Depth-Anything-V2-metric-indoor-small-hf",
                         device=-1)
    out = _pipe(Image.fromarray(rgb))
    d = out.get("predicted_depth", out.get("depth"))
    if hasattr(d, "detach"):
        d = d.detach().squeeze().cpu().numpy()
    d = cv2.resize(np.asarray(d, np.float32).squeeze(), (rgb.shape[1], rgb.shape[0]))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, d)
    return d


def m3d_depth(rgb, fx, key):
    f = CACHE / f"{key}_m3d.npy"
    if f.exists():
        return np.load(f)
    d = get_metric3d_depth(rgb, fx)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, d)
    return d


def main() -> None:
    subs = [s for s in json.loads(MANIFEST.read_text())["subjects"]
            if s["id"] not in EXCLUDE]
    print(f"{len(subs)} subjects after E2 exclusions {sorted(EXCLUDE)}\n")

    rows = []
    for s in subs:
        t0 = time.time()
        key = s["id"].replace(" ", "_")
        rgb, fx, cropped = load_photo(s)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = s["h_cm"] / 100.0

        masks = {}
        for m in SEGS:
            try:
                mask, info = segment_plant_checked(bgr, method=m, return_info=True)
                masks[m] = (mask.astype(bool), info)
            except Exception as e:
                print(f"  {s['id']} seg={m} FAILED: {e}")

        depths = {}
        for b in BACKBONES:
            try:
                depths[b] = (m3d_depth(rgb, fx, key) if b == "metric3d"
                             else dav2_depth(rgb, key))
            except Exception as e:
                print(f"  {s['id']} backbone={b} FAILED: {e}")

        row = {
            "id": s["id"], "type": s["type"], "H_m": H, "fx_px": round(fx, 1),
            "cropped_frame": cropped, "px": f"{rgb.shape[1]}x{rgb.shape[0]}",
        }
        for m, (mask, info) in masks.items():
            row[f"maskfrac_{m}"] = round(float(mask.mean()), 4)
            row[f"maskok_{m}"] = bool(info["ok"])
            # S7 comparator: canopy coverage area on the ground plane, no depth.
            px_cm = H * 100.0 / fx
            row[f"area_{m}_cm2"] = round(float(mask.sum()) * px_cm ** 2, 1)

        for m, (mask, _) in masks.items():
            for b, depth in depths.items():
                for a in ANCHORS:
                    col = f"vol_{b}_{m}_{a}_L"
                    try:
                        fn = (anchor_and_measure_support if a == "support"
                              else anchor_and_measure)
                        res, _, _ = fn(depth, mask, H, fx, fx)
                        row[col] = round(res["volume_cm3"] / 1000.0, 4)
                        if b == "metric3d" and m == "hsv" and a == "support":
                            row["support_spread_cm"] = res.get("support_spread_cm_p90")
                            row["canopy_h_mean_cm"] = res.get("canopy_height_mean_cm")
                    except Exception as e:
                        row[col] = None
                        row[f"err_{b}_{m}_{a}"] = str(e)[:80]

        rows.append(row)
        ok = sum(1 for m in SEGS if row.get(f"maskok_{m}"))
        print(f"  {s['id']:10} fx={fx:>7.1f} H={H:.2f}m  masks ok {ok}/{len(SEGS)}  "
              f"primary={row.get('vol_metric3d_hsv_support_L')} L  "
              f"({time.time()-t0:.1f}s)")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "image_volumes.json").write_text(json.dumps(
        {"n": len(rows), "excluded": sorted(EXCLUDE),
         "segs": SEGS, "backbones": BACKBONES, "anchors": ANCHORS,
         "subjects": rows}, indent=2))
    cols = sorted({k for r in rows for k in r})
    cols = ["id", "type"] + [c for c in cols if c not in ("id", "type")]
    with (OUT / "image_volumes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {OUT/'image_volumes.json'}, {OUT/'image_volumes.csv'}")
    print(f"   {len(rows)} subjects x "
          f"{len(SEGS)*len(BACKBONES)*len(ANCHORS)} volume variants + area comparator")


if __name__ == "__main__":
    main()
