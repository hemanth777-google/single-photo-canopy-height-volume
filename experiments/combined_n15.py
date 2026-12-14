#!/usr/bin/env python3
"""n = 15: the 10 field plants + the 5 indoor plants, one identical code path.

EXPLORATORY. Reaching n=15 (the pre-registration's minimum, PREREGISTRATION §7)
by pooling two sets that were captured under the SAME protocol:

  field  (2026-08-15, Real World data/) 10 outdoor soybean-like plants,
         top-down, stated ~100 cm rig, iPhone 16 Pro Max main lens
  indoor (2026-07-12, Fixed Height Images/) 5 potted ornamentals, top-down,
         tape-measured 100 cm rig, same camera and lens

Both are scored against the same reference (plant-only LiDAR height-field,
CROP_R=0.45 m, CELL=0.01 m, MIN_H=0.02 m) and both go through the same image
path here, at the same working resolution, so resolution is not a confound.
That last point matters: the published indoor volumes were computed at full
5712 px and the field photos at 1920 px, so this recomputes the indoor five at
1920 px rather than pooling numbers from different pipelines.

Reported three ways -- pooled, and each stratum alone -- because pooling two
capture sessions is exactly the move a reviewer will question.

`fixed_height_pipeline.py` is frozen (PREREGISTRATION §10); this calls the
underlying functions instead of editing it.

Writes results/realworld/combined_n15.{json,csv}.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from reconstruct_volume import get_metric3d_depth
from support_surface_anchor import anchor_and_measure_support
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX, PAIRING

Image.MAX_IMAGE_PIXELS = None

OUT = Path("results/realworld")
CACHE = Path("results/depth_cache")
INDOOR = Path("Fixed Height Images")
LONG_PX = 1920
H_M = 1.0


def load_photo(path: Path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = LONG_PX / max(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    rgb = np.asarray(im)
    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX
    return rgb, float(fx)


def measure(path: Path, stem: str):
    from segment_plant_sam import segment_plant_checked
    rgb, fx = load_photo(path)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask, info = segment_plant_checked(bgr, method="hsv", return_info=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"n15_{stem}_m3d.npy"
    depth = np.load(f) if f.exists() else get_metric3d_depth(rgb, fx)
    if not f.exists():
        np.save(f, depth)
    r, _, _ = anchor_and_measure_support(depth, mask, H_M, fx, fx)
    return {"vol_L": round(r["volume_cm3"] / 1000, 3), "fx_px": round(fx, 1),
            "h_mean_cm": r["canopy_height_mean_cm"],
            "mask_frac": round(float(mask.mean()), 3), "mask_ok": info["ok"]}


def main():
    rows = []

    # ---- field set (reference + ground-plane QC already computed) ----
    photos = json.load(open(OUT / "photos.json"))["rows"]
    for r in photos:
        rows.append({"set": "field", "id": f"P{r['plant']}", "photo": r["photo"],
                     "vol_L": r["vol_L"], "mask_frac": r["mask_frac"],
                     "mask_ok": r["mask_ok"], "lidar_L": r["lidar_plant_L"],
                     "ground_ok": r["lidar_ground_ok"]})

    # ---- indoor set, recomputed at the same resolution ----
    ref = {r["mesh"]: r["plant_L"] for r in json.load(open("results/mesh_plant_volume.json"))}
    for photo in sorted(INDOOR.glob("*.JPG")):
        scan = PAIRING.get(photo.name)
        if scan is None or scan not in ref:
            continue
        m = measure(photo, photo.stem.replace(" ", "_"))
        rows.append({"set": "indoor", "id": photo.stem.strip(), "photo": photo.name,
                     "vol_L": m["vol_L"], "mask_frac": m["mask_frac"],
                     "mask_ok": m["mask_ok"], "lidar_L": ref[scan], "ground_ok": True})
        print(f"indoor {photo.name:<26} vol={m['vol_L']:>7.2f} L  "
              f"lidar={ref[scan]:>6.2f} L  maskfrac={m['mask_frac']:.2f} ok={m['mask_ok']}")

    from scipy.stats import spearmanr, pearsonr

    def score(sub, label):
        if len(sub) < 3:
            return None
        v = np.array([r["vol_L"] for r in sub]); l = np.array([r["lidar_L"] for r in sub])
        rho, p = spearmanr(v, l)
        rat = v / l
        print(f"  {label:<40} n={len(sub):<3} Spearman={rho:>6.3f} (p={p:.4f}) "
              f"Pearson={pearsonr(v, l)[0]:>6.3f}  ratio={rat.mean():>5.2f} "
              f"CV={np.std(rat)/rat.mean()*100:>3.0f}%")
        return {"set": label, "n": len(sub), "spearman": round(float(rho), 3),
                "p": round(float(p), 4), "pearson": round(float(pearsonr(v, l)[0]), 3),
                "mean_ratio": round(float(rat.mean()), 3),
                "cv_pct": round(float(np.std(rat) / rat.mean() * 100))}

    field = [r for r in rows if r["set"] == "field"]
    indoor = [r for r in rows if r["set"] == "indoor"]
    fld_ok = [r for r in field if r["ground_ok"]]

    print(f"\nvs plant-only LiDAR reference, image volume at H={H_M} m:")
    scores = [
        score(rows, "POOLED n=15 (all field + indoor)"),
        score(fld_ok + indoor, "POOLED n=12 (trustworthy ground only)"),
        score(field, "field only, all 10"),
        score(fld_ok, "field only, trustworthy ground (7)"),
        score(indoor, "indoor only (5)"),
    ]

    print("\nNOTE the two strata sit on different volume scales "
          f"(field {np.mean([r['lidar_L'] for r in field]):.0f} L vs "
          f"indoor {np.mean([r['lidar_L'] for r in indoor]):.0f} L mean LiDAR), "
          "so pooling\ninflates Spearman by separating the groups. The per-stratum "
          "rows above are the honest ones.")

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "scores": [s for s in scores if s]},
              open(OUT / "combined_n15.json", "w"), indent=2)
    with open(OUT / "combined_n15.csv", "w") as fh:
        keys = list(rows[0].keys())
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(str(r[k]).replace(",", ";") for k in keys) + "\n")
    print(f"\nSaved -> {OUT}/combined_n15.json, combined_n15.csv")


if __name__ == "__main__":
    main()
