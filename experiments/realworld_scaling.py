#!/usr/bin/env python3
"""Does knowing the TRUE camera height change the answer? Measure it.

EXPLORATORY. Not part of the frozen pre-registration: this is new field data
with a capture geometry the protocol does not cover, and it is scored here to
learn how much the rig-height assumption costs -- not to test H1.

The frozen pipeline hardcodes RIG_HEIGHT_M = 1.0 because the indoor rig was
tape-measured at 100 cm. These 10 field plants were shot handheld, and ARKit
says the true camera height ranges 0.66-1.01 m. Volume should scale as H^3
(canopy heights scale with H, and each pixel's ground footprint scales with H^2),
so a wrong H is a large multiplicative error.

`fixed_height_pipeline.py` is frozen (PREREGISTRATION §10), so this calls the
underlying functions directly and passes the true per-frame H and ARKit fx
instead of editing it.

Writes results/realworld/scaling.{json,csv}.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from reconstruct_volume import get_metric3d_depth, load_image
from support_surface_anchor import anchor_and_measure_support

OUT = Path("results/realworld")
CACHE = Path("results/depth_cache")
ASSUMED_H = 1.0     # what the frozen pipeline would have assumed


def depth_for(bgr, fx, stem):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"rw_{stem}_m3d.npy"
    if f.exists():
        return np.load(f)
    d = get_metric3d_depth(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), fx)
    np.save(f, d)
    return d


def measure(bgr, mask, depth, H, fx):
    res, _, _ = anchor_and_measure_support(depth, mask, H, fx, fx)
    return res


def main():
    ds = json.load(open(OUT / "dataset.json"))
    sel = [r for r in ds if r["selected"]]

    rows = []
    for r in sel:
        b = r["best_frames"][0]
        bgr = load_image(b["jpg"])
        fx = b["fx_px"]
        stem = f"{r['scan']}_{b['frame']}"

        from segment_plant_sam import segment_plant_checked
        mask, info = segment_plant_checked(bgr, method="hsv", return_info=True)
        depth = depth_for(bgr, fx, stem)

        true_h = b["cam_height_m"]
        r_true = measure(bgr, mask, depth, true_h, fx)
        r_assm = measure(bgr, mask, depth, ASSUMED_H, fx)

        rows.append({
            "plant": r["plant"], "scan": r["scan"], "frame": b["frame"],
            "jpg": b["jpg"], "fx_px": fx,
            "true_H_m": true_h, "assumed_H_m": ASSUMED_H,
            "mask_frac": round(float(mask.mean()), 3),
            "mask_ok": info["ok"], "mask_warnings": info["reasons"],
            "vol_trueH_L": round(r_true["volume_cm3"] / 1000, 3),
            "vol_assumedH_L": round(r_assm["volume_cm3"] / 1000, 3),
            "h_mean_trueH_cm": r_true["canopy_height_mean_cm"],
            "h_mean_assumedH_cm": r_assm["canopy_height_mean_cm"],
            "support_spread_cm": r_true["support_spread_cm_p90"],
            "lidar_plant_L": r["lidar_plant_L"],
            "lidar_mean_h_cm": r["mean_h_cm"],
        })
        print(f"P{r['plant']:>2} H_true={true_h:.3f}  vol_true={rows[-1]['vol_trueH_L']:>7.2f} L"
              f"  vol_assumed={rows[-1]['vol_assumedH_L']:>7.2f} L"
              f"  lidar={r['lidar_plant_L']:>6.2f} L  maskfrac={rows[-1]['mask_frac']:.2f}"
              f"  mask_ok={info['ok']}")

    from scipy.stats import spearmanr, pearsonr
    vt = [x["vol_trueH_L"] for x in rows]
    va = [x["vol_assumedH_L"] for x in rows]
    ld = [x["lidar_plant_L"] for x in rows]

    def score(v, label):
        rho = spearmanr(v, ld).correlation
        r = pearsonr(v, ld)[0]
        ratios = [a / b for a, b in zip(v, ld)]
        cv = float(np.std(ratios) / np.mean(ratios) * 100)
        print(f"  {label:<22} Spearman={rho:>6.3f}  Pearson={r:>6.3f}  "
              f"mean ratio={np.mean(ratios):.3f}  CV={cv:.0f}%")
        return {"label": label, "spearman": round(float(rho), 3),
                "pearson": round(float(r), 3),
                "mean_ratio": round(float(np.mean(ratios)), 3), "cv_pct": round(cv)}

    print(f"\nvs plant-only LiDAR reference (n={len(rows)}):")
    s = [score(vt, "true camera height"), score(va, "assumed H = 1.0 m")]

    infl = [a / t for a, t in zip(va, vt)]
    print(f"\nAssuming H=1.0 m inflates volume by {min(infl):.2f}x - {max(infl):.2f}x "
          f"(median {np.median(infl):.2f}x)")
    print(f"Predicted from H^3 scaling: "
          f"{min((ASSUMED_H/x['true_H_m'])**3 for x in rows):.2f}x - "
          f"{max((ASSUMED_H/x['true_H_m'])**3 for x in rows):.2f}x")

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "scores": s,
               "inflation_from_assuming_1m": [round(float(i), 3) for i in infl]},
              open(OUT / "scaling.json", "w"), indent=2)
    with open(OUT / "scaling.csv", "w") as fh:
        fh.write(",".join(rows[0].keys()) + "\n")
        for x in rows:
            fh.write(",".join(str(x[k]).replace(",", ";") for k in rows[0]) + "\n")
    print(f"\nSaved -> {OUT}/scaling.json, scaling.csv")


if __name__ == "__main__":
    main()
