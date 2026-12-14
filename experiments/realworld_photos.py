#!/usr/bin/env python3
"""The 10 uploaded top-down field photos, at the stated ~100 cm rig height.

EXPLORATORY. Hemanth confirmed (2026-08-17) the `Plant_*.dng/jpg` photos were
taken at approximately 100 cm camera height, which is the frozen pipeline's
RIG_HEIGHT_M. Volume goes as H^3, so "approximately" is not free -- but a
CONSTANT height error is a common factor that cancels in the RANKING, which is
the quantity dosing needs. That is the distinction this script measures:

  * absolute volume at H = 1.0 m, against the plant-only LiDAR reference
  * an H sweep (0.85-1.15 m) to price the word "approximately", separating the
    effect on absolute litres from the effect on ranking

This differs from `realworld_scaling.py`, where the heights genuinely VARIED per
plant (0.66-1.01 m handheld scan frames) and so did not cancel -- there, the
wrong assumption flipped Spearman to -0.900.

ProRAW .dng is read through PIL, which decodes the embedded full-resolution RGB
preview; that is the demosaiced image the pipeline wants. Images are downscaled
to a 1920 px long side (Metric3D is trained near that scale) and fx is scaled
with them, exactly as `intrinsics_for` does.

`fixed_height_pipeline.py` is frozen (PREREGISTRATION §10) so this calls the
underlying functions rather than editing it.

Writes results/realworld/photos.{json,csv}.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from reconstruct_volume import get_metric3d_depth
from support_surface_anchor import anchor_and_measure_support
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX

Image.MAX_IMAGE_PIXELS = None

PHOTOS = Path("Real World data")
OUT = Path("results/realworld")
CACHE = Path("results/depth_cache")
LONG_PX = 1920          # working resolution
STATED_H = 1.0          # Hemanth: "approx 100 cm"
H_SWEEP = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]


def load_photo(path: Path):
    """EXIF-oriented RGB, downscaled to LONG_PX, with the matching fx."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = LONG_PX / max(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    rgb = np.asarray(im)
    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX
    return rgb, float(fx)


def depth_for(rgb, fx, stem):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"rwphoto_{stem}_m3d.npy"
    if f.exists():
        return np.load(f)
    d = get_metric3d_depth(rgb, fx)
    np.save(f, d)
    return d


def find_photo(idx: int):
    for ext in (".dng", ".jpg", ".JPG", ".DNG"):
        p = PHOTOS / f"Plant_{idx}{ext}"
        if p.exists():
            return p
    return None


def main():
    ds = {r["plant"]: r for r in json.load(open(OUT / "dataset.json"))}
    from segment_plant_sam import segment_plant_checked

    rows = []
    for i in sorted(ds):
        p = find_photo(i)
        if p is None:
            continue
        rgb, fx = load_photo(p)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mask, info = segment_plant_checked(bgr, method="hsv", return_info=True)
        depth = depth_for(rgb, fx, p.stem)

        sweep = {}
        for H in H_SWEEP:
            r, _, _ = anchor_and_measure_support(depth, mask, H, fx, fx)
            sweep[f"{H:.2f}"] = round(r["volume_cm3"] / 1000, 3)
        base, _, _ = anchor_and_measure_support(depth, mask, STATED_H, fx, fx)

        d = ds[i]
        rows.append({
            "plant": i, "photo": p.name, "px": f"{rgb.shape[1]}x{rgb.shape[0]}",
            "fx_px": round(fx, 1),
            "vol_L": round(base["volume_cm3"] / 1000, 3),
            "h_mean_cm": base["canopy_height_mean_cm"],
            "support_spread_cm": base["support_spread_cm_p90"],
            "mask_frac": round(float(mask.mean()), 3),
            "mask_ok": info["ok"], "mask_warnings": info["reasons"],
            "lidar_plant_L": d.get("lidar_plant_L"),
            "lidar_ground_ok": d["usable"] or d["reject_reason"] == "no near-nadir frame",
            "sweep_L": sweep,
        })
        print(f"P{i:>2} {p.name:<14} {rgb.shape[1]}x{rgb.shape[0]} fx={fx:.0f}  "
              f"vol={rows[-1]['vol_L']:>7.2f} L  lidar={d.get('lidar_plant_L'):>6.2f} L  "
              f"maskfrac={rows[-1]['mask_frac']:.2f} mask_ok={info['ok']}")

    from scipy.stats import spearmanr, pearsonr

    def score(sub, label):
        v = [r["vol_L"] for r in sub]
        l = [r["lidar_plant_L"] for r in sub]
        rho = spearmanr(v, l).correlation
        pr = pearsonr(v, l)[0]
        rat = np.array(v) / np.array(l)
        print(f"  {label:<34} n={len(sub):<3} Spearman={rho:>6.3f} Pearson={pr:>6.3f} "
              f"ratio={rat.mean():>5.2f} CV={np.std(rat)/rat.mean()*100:>3.0f}%")
        return {"set": label, "n": len(sub), "spearman": round(float(rho), 3),
                "pearson": round(float(pr), 3),
                "mean_ratio": round(float(rat.mean()), 3),
                "cv_pct": round(float(np.std(rat) / rat.mean() * 100))}

    clean = [r for r in rows if r["lidar_ground_ok"]]
    print(f"\nimage volume @ H={STATED_H} m vs plant-only LiDAR:")
    scores = [score(rows, "all 10 plants"),
              score(clean, "7 with a trustworthy ground plane")]

    # Price the word "approximately": a CONSTANT H error is a common factor.
    print(f"\nH sweep {H_SWEEP[0]}-{H_SWEEP[-1]} m applied to every plant equally:")
    sweep_rows = []
    for H in H_SWEEP:
        k = f"{H:.2f}"
        v = [r["sweep_L"][k] for r in clean]
        l = [r["lidar_plant_L"] for r in clean]
        rho = spearmanr(v, l).correlation
        rat = np.mean(np.array(v) / np.array(l))
        rel = np.mean(v) / np.mean([r["sweep_L"]["1.00"] for r in clean])
        print(f"  H={H:.2f} m   mean vol {np.mean(v):>7.2f} L ({rel:>5.2f}x of H=1.0)   "
              f"Spearman={rho:>6.3f}   ratio={rat:.2f}")
        sweep_rows.append({"H": H, "mean_vol_L": round(float(np.mean(v)), 3),
                           "rel_to_1m": round(float(rel), 3),
                           "spearman": round(float(rho), 3)})

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "scores": scores, "h_sweep": sweep_rows},
              open(OUT / "photos.json", "w"), indent=2)
    with open(OUT / "photos.csv", "w") as fh:
        keys = [k for k in rows[0] if k != "sweep_L"]
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]).replace(",", ";") for k in keys) + "\n")
    print(f"\nSaved -> {OUT}/photos.json, photos.csv")


if __name__ == "__main__":
    main()
