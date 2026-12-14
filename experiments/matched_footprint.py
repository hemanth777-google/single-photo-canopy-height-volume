#!/usr/bin/env python3
"""Measure the SAME physical footprint on both sides of the comparison.

EXPLORATORY. The field result over-estimates by 1.87x while the indoor result
under-estimates by 0.35x -- a 5.3x calibration gap that makes the two strata
non-poolable. The masks say why: field maskfrac 0.62 (HSV swallows the
neighbouring plants, which in a field are the same species and touching) vs
indoor 0.04 (one plant on a board).

But the reference does not have that problem: `mesh_plant_volume` /
`realworld_dataset` crop the LiDAR cloud to CROP_R = 0.45 m around the plant
centre. So the two sides are integrating different regions of the world -- the
image takes everything green in a ~1.4 m wide frame, the reference takes a
0.9 m diameter disk. That is a units mismatch, not a model error.

Fix: apply the SAME crop to the image. After anchoring we have metric depth per
pixel, so a pixel's true horizontal distance from the optical axis is

    r = |((u-cx)/fx, (v-cy)/fy)| * depth

and we keep r < CROP_R. This is geometry, not tuning -- there is one constant
and it is inherited from the reference, not fitted. It is also what a sprayer
actually does: dose the footprint under the nozzle.

Two crop centres are compared, since the optical axis need not hit the plant:
  axis    -- optical axis (the operator aimed the camera at the plant)
  centroid-- the mask's own centre of mass

Writes results/realworld/matched_footprint.{json,csv}.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import spearmanr, pearsonr

from reconstruct_volume import get_metric3d_depth
from support_surface_anchor import anchor_and_measure_support
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX, PAIRING

Image.MAX_IMAGE_PIXELS = None

OUT = Path("results/realworld")
CACHE = Path("results/depth_cache")
INDOOR = Path("Fixed Height Images")
LONG_PX = 1920
H_M = 1.0
CROP_R = 0.45          # inherited from the LiDAR reference, NOT fitted


def load_photo(path: Path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = LONG_PX / max(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    rgb = np.asarray(im)
    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX
    return rgb, float(fx)


def radial_volume(height_map, depth_c, mask, fx, fy, cx, cy, R):
    """Volume inside a metric radius R of (cx, cy), measured on the ground."""
    h, w = depth_c.shape
    vv, uu = np.mgrid[0:h, 0:w]
    X = (uu - cx) * depth_c / fx
    Y = (vv - cy) * depth_c / fy
    keep = mask & (np.hypot(X, Y) < R)
    if keep.sum() == 0:
        return 0.0, 0.0
    footprint = (depth_c / fx) * (depth_c / fy)
    vol = float(np.sum(height_map[keep] * footprint[keep])) * 1e6
    return vol / 1000.0, float(keep.sum()) / mask.sum()


def process(path: Path, stem: str):
    from segment_plant_sam import segment_plant_checked
    rgb, fx = load_photo(path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask, info = segment_plant_checked(bgr, method="hsv", return_info=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"n15_{stem}_m3d.npy"
    if not f.exists():
        f = CACHE / f"rwphoto_{stem}_m3d.npy"
    depth = np.load(f) if f.exists() else get_metric3d_depth(rgb, fx)
    if not f.exists():
        np.save(CACHE / f"n15_{stem}_m3d.npy", depth)

    res, hmap, depth_c = anchor_and_measure_support(depth, mask, H_M, fx, fx)
    h, w = depth_c.shape
    cx, cy = w / 2.0, h / 2.0

    v_full = res["volume_cm3"] / 1000.0
    v_axis, keep_axis = radial_volume(hmap, depth_c, mask, fx, fx, cx, cy, CROP_R)
    ys, xs = np.nonzero(mask)
    mcx, mcy = (xs.mean(), ys.mean()) if len(xs) else (cx, cy)
    v_cent, keep_cent = radial_volume(hmap, depth_c, mask, fx, fx, mcx, mcy, CROP_R)

    return {"vol_full_L": round(v_full, 3),
            "vol_axis_L": round(v_axis, 3), "kept_axis": round(keep_axis, 3),
            "vol_centroid_L": round(v_cent, 3), "kept_centroid": round(keep_cent, 3),
            "mask_frac": round(float(mask.mean()), 3), "mask_ok": info["ok"]}


def main():
    rows = []
    photos = {r["plant"]: r for r in json.load(open(OUT / "photos.json"))["rows"]}
    for i in sorted(photos):
        r = photos[i]
        p = Path("Real World data") / r["photo"]
        m = process(p, p.stem)
        rows.append({"set": "field", "id": f"P{i}", "lidar_L": r["lidar_plant_L"],
                     "ground_ok": r["lidar_ground_ok"], **m})
        print(f"field  P{i:<3} full={m['vol_full_L']:>7.2f} axis={m['vol_axis_L']:>7.2f} "
              f"centroid={m['vol_centroid_L']:>7.2f}  lidar={r['lidar_plant_L']:>6.2f} "
              f"kept={m['kept_axis']:.2f}")

    ref = {x["mesh"]: x["plant_L"] for x in json.load(open("results/mesh_plant_volume.json"))}
    for photo in sorted(INDOOR.glob("*.JPG")):
        scan = PAIRING.get(photo.name)
        if scan is None or scan not in ref:
            continue
        m = process(photo, photo.stem.replace(" ", "_"))
        rows.append({"set": "indoor", "id": photo.stem.strip(), "lidar_L": ref[scan],
                     "ground_ok": True, **m})
        print(f"indoor {photo.stem.strip():<22} full={m['vol_full_L']:>7.2f} "
              f"axis={m['vol_axis_L']:>7.2f} centroid={m['vol_centroid_L']:>7.2f}  "
              f"lidar={ref[scan]:>6.2f} kept={m['kept_axis']:.2f}")

    def score(sub, key, label):
        v = np.array([r[key] for r in sub]); l = np.array([r["lidar_L"] for r in sub])
        if len(sub) < 3 or v.sum() == 0:
            return None
        rho, p = spearmanr(v, l)
        rat = v / l
        return {"set": label, "variant": key, "n": len(sub),
                "spearman": round(float(rho), 3), "p": round(float(p), 4),
                "pearson": round(float(pearsonr(v, l)[0]), 3),
                "mean_ratio": round(float(rat.mean()), 3),
                "cv_pct": round(float(np.std(rat) / rat.mean() * 100))}

    field_ok = [r for r in rows if r["set"] == "field" and r["ground_ok"]]
    indoor = [r for r in rows if r["set"] == "indoor"]
    pooled = field_ok + indoor

    out = []
    print(f"\n{'variant':<16}{'stratum':<22}{'n':>3}{'Spearman':>10}{'p':>9}"
          f"{'Pearson':>9}{'ratio':>8}{'CV':>6}")
    print("-" * 84)
    for key, kname in [("vol_full_L", "whole frame"),
                       ("vol_axis_L", "0.45 m @ axis"),
                       ("vol_centroid_L", "0.45 m @ centroid")]:
        for sub, sname in [(field_ok, "field (7)"), (indoor, "indoor (5)"),
                           (pooled, "pooled (12)")]:
            s = score(sub, key, sname)
            if s:
                s["crop"] = kname
                out.append(s)
                print(f"{kname:<16}{sname:<22}{s['n']:>3}{s['spearman']:>10.3f}"
                      f"{s['p']:>9.4f}{s['pearson']:>9.3f}{s['mean_ratio']:>8.2f}"
                      f"{s['cv_pct']:>5}%")
        print()

    def gap(key):
        f = np.mean([r[key] / r["lidar_L"] for r in field_ok])
        i = np.mean([r[key] / r["lidar_L"] for r in indoor])
        return f / i
    print("field/indoor CALIBRATION GAP (1.0 = the two strata agree):")
    for key, kname in [("vol_full_L", "whole frame"), ("vol_axis_L", "0.45 m @ axis"),
                       ("vol_centroid_L", "0.45 m @ centroid")]:
        print(f"  {kname:<20} {gap(key):>5.2f}x")

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "scores": out,
               "calibration_gap": {k: round(float(gap(k)), 3) for k in
                                   ["vol_full_L", "vol_axis_L", "vol_centroid_L"]}},
              open(OUT / "matched_footprint.json", "w"), indent=2)
    with open(OUT / "matched_footprint.csv", "w") as fh:
        keys = list(rows[0].keys())
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]) for k in keys) + "\n")
    print(f"\nSaved -> {OUT}/matched_footprint.json, matched_footprint.csv")


if __name__ == "__main__":
    main()
