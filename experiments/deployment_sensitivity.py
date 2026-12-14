#!/usr/bin/env python3
"""What happens when the rig is not exactly the rig we calibrated on.

Every volume in this project rests on two hand-supplied constants:

    RIG_HEIGHT_M = 1.0            camera to board, tape measured once
    fx = 4118 px at 5712 px wide  focal length, calibrated once against ARKit

A robot in a field will not reproduce either exactly. The boom flexes, the
ground is not level, and a replacement camera has its own focal length. Volume
depends on both quadratically, so a small error in either is a large error in
litres. The question this script answers is not "how big is the error" (that is
arithmetic) but "does the error move the RANKING and the Small/Medium/High
class", because those are what the dosing decision actually uses.

Three deployment faults are simulated:

  wrong rig height   the anchor is told H is 0.8 to 1.2 m while the photo is
                     unchanged. This is a boom that is not where we think it is.
  wrong focal length fx is scaled by 0.85 to 1.15, covering the 8% EXIF error
                     that was actually found on this camera in July, and then
                     some. This is a different or mis-reported lens.
  camera roll        the image is rotated in plane by up to 30 degrees. A
                     top-down camera that is not aligned with the rows. This is
                     an honest partial test: it changes framing and resampling
                     but not parallax, so it does not simulate an oblique view.

A fault applied EQUALLY to every plant should cancel out of a relative measure.
That is the central claim of the whole relative-dosing approach, and it has never
been tested, only argued. So the interesting outcome is not the litre error but
whether rho and the class survive.

Output: results/deployment_sensitivity.{csv,json}
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from fixed_height_pipeline import intrinsics_for, PAIRING, ROOT
from reconstruct_volume import segment_plant, load_image
from support_surface_anchor import anchor_and_measure_support
from segmentation_robustness import METHODS, RES_LONG
from two_stage_volume import tertile_edges, assign, CLASSES

CACHE = Path("results/depth_cache")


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
        out.append({"name": photo.stem, "bgr": small, "depth": depth,
                    "fx": fx * s, "scale": s, "lidar": ref[PAIRING[photo.name]]})
    return out


def vol(depth, mask, fx, H):
    if mask.sum() < 50:
        return float("nan")
    try:
        r, _, _ = anchor_and_measure_support(depth, mask, H, fx, fx)
        return r["volume_cm3"] / 1000.0
    except Exception:
        return float("nan")


def rotate(img, deg):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    flags = cv2.INTER_NEAREST if img.dtype != np.uint8 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def report(rows, truth, label, values, unit=""):
    cls_true = assign(truth, tertile_edges(truth))
    print(f"\n{label}")
    print(f"  {'setting':<16}{'mean vol (L)':>14}{'vs correct':>12}{'Spearman':>11}{'S/M/H acc':>12}")
    print("  " + "-" * 65)
    base = None
    for setting, v in values:
        v = np.asarray(v, dtype=float)
        if not np.all(np.isfinite(v)):
            print(f"  {setting:<16}{'failed':>14}")
            continue
        if base is None:
            base = v.mean()
        rho = float(spearmanr(v, truth).correlation)
        acc = float((assign(v, tertile_edges(v)) == cls_true).mean())
        rows.append({"fault": label, "setting": str(setting), "mean_vol_L": round(float(v.mean()), 3),
                     "vol_ratio_vs_correct": round(float(v.mean() / base), 3),
                     "spearman": round(rho, 3), "smh_accuracy": round(acc, 3)})
        print(f"  {str(setting) + unit:<16}{v.mean():>14.2f}{v.mean()/base:>12.2f}"
              f"{rho:>11.3f}{acc:>12.2f}")


def main():
    plants = load_plants()
    truth = np.array([p["lidar"] for p in plants])
    for p in plants:
        p["mask"] = METHODS["hsv"](p["bgr"], p["scale"])

    print("=" * 80)
    print("DEPLOYMENT SENSITIVITY  (n=5, plant-only LiDAR reference)")
    print("'vs correct' is how far the average litre value moves. 'Spearman' and")
    print("'S/M/H acc' are what the dosing decision actually depends on.")
    print("=" * 80)

    rows = []

    report(rows, truth, "wrong rig height (true rig is 1.0 m)",
           [(H, [vol(p["depth"], p["mask"], p["fx"], H) for p in plants])
            for H in (1.0, 0.8, 0.9, 1.1, 1.2)], " m")

    report(rows, truth, "wrong focal length (fx scaled)",
           [(f, [vol(p["depth"], p["mask"], p["fx"] * f, 1.0) for p in plants])
            for f in (1.0, 0.85, 0.92, 1.08, 1.15)], "x")

    rot_vals = []
    for deg in (0, 5, 10, 20, 30):
        vs = []
        for p in plants:
            b = rotate(p["bgr"], deg)
            d = rotate(p["depth"], deg)
            vs.append(vol(d, METHODS["hsv"](b, p["scale"]), p["fx"], 1.0))
        rot_vals.append((deg, vs))
    report(rows, truth, "camera roll (in-plane rotation)", rot_vals, " deg")

    print("\n" + "=" * 80)
    print("READING")
    print("=" * 80)
    for fault in dict.fromkeys(r["fault"] for r in rows):
        sub = [r for r in rows if r["fault"] == fault]
        worst_v = max(abs(1 - r["vol_ratio_vs_correct"]) for r in sub)
        worst_rho = min(r["spearman"] for r in sub)
        worst_acc = min(r["smh_accuracy"] for r in sub)
        print(f"  {fault}")
        print(f"    litre value moves by up to {worst_v*100:.0f}%, "
              f"but Spearman stays >= {worst_rho:.3f} and class accuracy >= {worst_acc:.2f}")

    json.dump(rows, open("results/deployment_sensitivity.json", "w"), indent=2)
    with open("results/deployment_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/deployment_sensitivity.{csv,json}")


if __name__ == "__main__":
    main()
