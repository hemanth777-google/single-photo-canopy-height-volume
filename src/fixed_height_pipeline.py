#!/usr/bin/env python3
"""ONE end-to-end pipeline for the fixed-height (100 cm top-down) dataset.

For each plant it joins the three independent measurements now available:

  1. Single top-down RGB  -> canopy volume        (the deployable estimator)
  2. LiDAR Advanced mesh  -> reference volume      (the 3D ground truth)
  3. Filename water GT oz -> displaced solid vol   (the physical anchor)

and prints one comparison table. (1) is what the robot will actually have; (2)
and (3) are only for validation and exist here because this dataset was captured
with all three per plant.

The photo<->scan PAIRING below is provisional (inferred from capture time) --
edit PAIRING once confirmed. Everything else is derived from the data.
"""

import re
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from canopy_volume import anchor_and_measure, OZ_TO_CM3
from reconstruct_volume import get_metric3d_depth, segment_plant, load_image
from support_surface_anchor import anchor_and_measure_support

ROOT = Path("Fixed Height Images")

# --- Calibrated intrinsics --------------------------------------------------
# The EXIF 35mm-equivalent for the main camera is a ROUNDED 24 mm, giving
# fx = 24/36 * 5712 = 3808 px. A calibration on 2026-07-14 (cardboard box +
# orange of known volume, cross-checked against ARKit's own intrinsics from the
# LiDAR scans) showed this is ~8% too low: ARKit gives fx=1384 px @1920 ->
# 4118 px @5712, and the orange (known volume) independently implied ~4198.
# We adopt the ARKit-calibrated value and SCALE it to each image's resolution.
MAIN_CAM_FX_AT_5712 = 4118.0   # calibrated iPhone 16 Pro Max main (24mm) camera
MAIN_CAM_LONG_PX    = 5712
MAIN_CAM_FL_MM      = 6.765    # PHYSICAL focal length that identifies the main
                              # lens (the 35mm-equiv rounds 24 vs 23 and is not
                              # a reliable discriminator; the ultrawide/front
                              # lens is ~2.2 mm, cleanly separable).
RIG_HEIGHT_M = 1.0  # camera->table distance, confirmed 100 cm (2026-07-14)

# Provisional photo -> LiDAR scan folder mapping (by capture time). CONFIRM ME.
PAIRING = {
    "Long 8 OZ .JPG":          "2026_07_12_18_41_31",
    "Small Fake 2 8 OZ.JPG":   "2026_07_12_18_42_37",
    "Small fake 1 8 OZ.JPG":   "2026_07_12_18_43_40",
    "Small combined 16 OZ.JPG":"2026_07_12_18_44_37",
    "Red Mandevilla 9 OZ.JPG": "2026_07_12_18_22_52",
}

GT_RE = re.compile(r"([\d.]+)\s*OZ", re.IGNORECASE)


def gt_oz(name: str):
    m = GT_RE.search(name)
    return float(m.group(1)) if m else None


def _exif_focal(path):
    """Return (width, height, physical_FocalLength_mm, FL_35mm_equiv)."""
    im = Image.open(path)
    w, h = im.size
    ex = im.getexif()
    sub = {}
    try:
        sub = ex.get_ifd(0x8769)
    except Exception:
        pass
    fl_mm = sub.get(0x920A, ex.get(0x920A))       # FocalLength
    fl35  = sub.get(0xA405, ex.get(0xA405))       # FocalLengthIn35mmFilm
    return w, h, (float(fl_mm) if fl_mm else None), (float(fl35) if fl35 else None)


def intrinsics_for(path):
    """Per-image calibrated intrinsics (fx, fy, cx, cy, is_calibrated).

    Uses the ARKit-calibrated main-camera focal length, scaled to this image's
    resolution (principal point = image centre; square pixels so fy = fx).

    GUARD: only the main 1x lens (physical FL ~6.765 mm) is calibrated. Any
    other lens (ultrawide/front ~2.2 mm) does NOT get the calibration -- we fall
    back to its raw EXIF focal length and warn loudly. This is what caught the
    small box being shot on a different lens, whose volume would otherwise be
    wrong by ~2.2x.
    """
    w, h, fl_mm, fl35 = _exif_focal(path)
    long_px = max(w, h)
    cx, cy = w / 2.0, h / 2.0
    if fl_mm is not None and abs(fl_mm - MAIN_CAM_FL_MM) <= 0.3:
        fx = MAIN_CAM_FX_AT_5712 * long_px / MAIN_CAM_LONG_PX
        return fx, fx, cx, cy, True
    fx = (fl35 / 36.0 * long_px) if fl35 else MAIN_CAM_FX_AT_5712 * long_px / MAIN_CAM_LONG_PX
    print(f"  !! WARNING {Path(path).name}: physical FL={fl_mm} mm is NOT the "
          f"calibrated main lens (6.765 mm). Using uncalibrated fx={fx:.0f}; "
          f"reshoot on the main 1x camera for a valid volume.")
    return fx, fx, cx, cy, False


DEPTH_CACHE = Path("results/depth_cache")


def cached_metric3d_depth(rgb, fx, stem):
    """Metric3D depth, memoised to results/depth_cache/<stem>_m3d.npy."""
    DEPTH_CACHE.mkdir(parents=True, exist_ok=True)
    f = DEPTH_CACHE / f"{stem}_m3d.npy"
    if f.exists():
        return np.load(f)
    d = get_metric3d_depth(rgb, fx)
    np.save(f, d)
    return d


def image_volume(path: Path, anchor: str = "support", seg: str = "hsv", check: bool = True):
    """Single top-down image -> canopy volume.

    anchor="support" (default) references the surface the plant stands on. The
    legacy "median" anchor referenced the median of ALL background, which on this
    dataset straddles the board and the floor and lands in the gap between them --
    inflating every canopy height by the board offset (see support_surface_anchor).
    Kept switchable so the old numbers stay reproducible.

    seg="hsv" (default) is the original colour rule, kept as the default so every
    published number stays reproducible. seg="support_contrast" is the colour
    agnostic rule from segment_plant_sam: it learns the support surface's own
    colour and takes what differs from it, so it never asks whether a pixel is
    green. In the photometric sweep (segmentation_robustness.py) it held the plant
    ranking in 9 of 11 perturbations with a worst case of 0.900, against HSV's 8 of
    11 with a worst case of 0.000, and it is the only rule that survives the 1.3x
    white balance shift intact. seg="sam2" prompts SAM 2 from that same rule, and
    measured no better than the rule alone.

    check=True runs the mask through mask_quality() and records the verdict in
    res["mask_ok"]. A caller should refuse to report a volume when that is False,
    because the failure mode this guards is silent: under the white balance shift
    the old pipeline printed a confident volume from a mask that had swallowed the
    board.
    """
    bgr = load_image(str(path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fx, fy, cx, cy, calibrated = intrinsics_for(str(path))

    if seg == "hsv" and not check:
        mask = segment_plant(bgr)
        info = {"method": "hsv", "ok": None, "reasons": []}
    else:
        from segment_plant_sam import segment_plant_checked
        mask, info = segment_plant_checked(bgr, method=seg, return_info=True)

    depth = cached_metric3d_depth(rgb, fx, path.stem.replace(" ", "_"))

    if anchor == "support":
        res, _, _ = anchor_and_measure_support(depth, mask, RIG_HEIGHT_M, fx, fy)
        res["spread_cm"] = res["support_spread_cm_p90"]
    else:
        res, _, _ = anchor_and_measure(depth, mask, RIG_HEIGHT_M, fx, fy)
        res["spread_cm"] = res["soil_fit_spread_cm_p90"]
    res["fx"] = round(fx, 1)
    res["calibrated"] = calibrated
    res["segmentation"] = info["method"]
    res["mask_ok"] = info["ok"]
    res["mask_warnings"] = info["reasons"]
    return res


def load_reference():
    """Per-scan reference volume (L), preferring the plant-only rebuild.

    results/mesh_plant_volume.json fixes two bugs in the original reference: an
    upside-down ground normal on the `Long` scan, and a grid finer than the mesh
    could populate. See mesh_plant_volume.py. Falls back to the original file so
    this still runs if the rebuild has not been generated.
    """
    new = Path("results/mesh_plant_volume.json")
    if new.exists():
        return {r["mesh"]: r["plant_L"] for r in json.load(open(new))}, "plant_only"
    old = Path("results/mesh_reference_volume.json")
    if old.exists():
        return {r["mesh"]: r["heightfield_L"] for r in json.load(open(old))}, "legacy_heightfield"
    return {}, "none"


def main():
    ref, ref_kind = load_reference()
    print(f"LiDAR reference: {ref_kind}")

    rows = []
    for photo in sorted(ROOT.glob("*.JPG")):
        g = gt_oz(photo.name)
        print(f"\n=== {photo.name}  (GT {g} oz) ===")
        res = image_volume(photo)
        scan = PAIRING.get(photo.name)
        rows.append({
            "plant": photo.name,
            "water_gt_oz": g,
            "water_gt_cm3": round(g * OZ_TO_CM3, 1) if g else None,
            "img_vol_L": round(res["volume_cm3"] / 1000, 3),
            "img_height_mean_cm": res["canopy_height_mean_cm"],
            "img_spread_cm": res["spread_cm"],
            "anchor": res["anchor"],
            "scan": scan,
            "lidar_plant_L": ref.get(scan),
        })
        print(f"  img_vol={rows[-1]['img_vol_L']} L  "
              f"lidar={rows[-1]['lidar_plant_L']} L  "
              f"spread={res['spread_cm']} cm")

    print("\n\n" + "=" * 84)
    hdr = (f"{'plant':<26}{'wGT_oz':>7}{'img_L':>8}{'lidar_L':>9}"
           f"{'img/lidar':>10}{'h_mean':>8}{'spread':>8}")
    print(hdr); print("-" * len(hdr))
    ratios, imgs, lids = [], [], []
    for r in rows:
        ratio = (r["img_vol_L"] / r["lidar_plant_L"]) if r["lidar_plant_L"] else None
        if ratio:
            ratios.append(ratio); imgs.append(r["img_vol_L"]); lids.append(r["lidar_plant_L"])
        print(f"{r['plant']:<26}{r['water_gt_oz'] or 0:>7.1f}"
              f"{r['img_vol_L']:>8.2f}{r['lidar_plant_L'] or 0:>9.2f}"
              f"{(ratio or 0):>10.2f}{r['img_height_mean_cm']:>8.1f}"
              f"{r['img_spread_cm']:>8.1f}")
    if ratios:
        import statistics as st
        from scipy.stats import spearmanr, pearsonr
        cv = st.pstdev(ratios) / st.mean(ratios) * 100
        print(f"\nimg/lidar ratio: mean={st.mean(ratios):.2f} "
              f"median={st.median(ratios):.2f} "
              f"range=[{min(ratios):.2f},{max(ratios):.2f}]  CV={cv:.0f}%")
        # Ranking and linearity are what dosing needs; the constant offset cancels.
        print(f"Spearman={spearmanr(imgs, lids).correlation:.3f}  "
              f"Pearson={pearsonr(imgs, lids)[0]:.3f}   (n={len(ratios)})")

    Path("results").mkdir(exist_ok=True)
    with open("results/fixed_height_pipeline.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open("results/fixed_height_pipeline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("\nSaved results/fixed_height_pipeline.{json,csv}")


if __name__ == "__main__":
    main()
