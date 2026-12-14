#!/usr/bin/env python3
"""Image volumes for EVERY photo+scan subject, through ONE code path.

WHY. The confirmatory test ran at n=19 and every comparison in it was
inconclusive: 95% CIs were 0.63-0.93 wide, wider than the entire spread the
method matrix produced. Nothing can be settled at that precision. But n=19 was
not the data available -- it was one session. Across sessions there are 37
subjects with BOTH a top-down photo and a LiDAR scan (S2 indoor 5, S4 field 10,
S5 field 22). They have never been run through a single code path at a single
resolution, so they have never been poolable.

This runs all of them identically: 1920 px long edge, fx scaled from the
calibrated MAIN_CAM_FX_AT_5712 with the crop correction applied, Metric3D depth,
and both anchors. Per-subject camera height is taken from the inventory, so
Plant 4's 122 cm is handled rather than pooled (V goes as H^3).

⚠️ THIS IS EXPLORATORY AND MUST BE LABELLED SO. The pre-registered confirmatory
test is done and it failed; PREREGISTRATION §3.1 requires newly acquired,
never-previously-photographed subjects, and S2/S4 are neither. Pooling here buys
PRECISION for method comparison, not a second shot at H1. Strata are reported
separately as well as pooled, because S2 and S5 were already shown to disagree
on calibration by 5.3x.

Writes results/dataset/image_volumes_all.{json,csv}.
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

Image.MAX_IMAGE_PIXELS = None
CACHE = Path("results/depth_cache")
OUT = Path("results/dataset")
LONG_PX = 1920
NATIVE_LONG = 8064.0
NATIVE_SIZES = {(6048, 8064), (8064, 6048), (5712, 4284), (4284, 5712)}
SEGS = ["hsv", "support_contrast"]
ANCHORS = ["support", "median"]
BACKBONES = ["metric3d", "dav2"]
_pipe = None


def cache_key(r: dict) -> str:
    """Reuse S5's existing cache (same pipeline, same fx handling). Everything
    else gets a fresh key so a differently-preprocessed old entry cannot leak in."""
    if r["session"] == "S5":
        return r["label"].lower().replace(" ", "_")
    return f"uni_{r['subject_id']}"


def load_photo(path: str):
    im0 = Image.open(path)
    w0, h0 = im0.size
    im = ImageOps.exif_transpose(im0).convert("RGB")
    w, h = im.size
    sc = LONG_PX / max(w, h)
    rgb = np.asarray(im.resize((round(w * sc), round(h * sc)), Image.LANCZOS))
    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX
    cropped = (w0, h0) not in NATIVE_SIZES
    if cropped:
        fx *= NATIVE_LONG / max(w0, h0)
    return rgb, float(fx), cropped


def dav2_depth(rgb, key):
    """Depth Anything V2 (metric-indoor-small). The 2026-08-10 A/B ended in a wash
    once the anchor was fixed, so both backbones are carried, not just the default."""
    global _pipe
    f = CACHE / f"{key}_dav2.npy"
    if f.exists():
        d = np.load(f)
        if d.shape == rgb.shape[:2]:
            return d, True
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
    return d, False


def depth_of(rgb, fx, key):
    f = CACHE / f"{key}_m3d.npy"
    if f.exists():
        d = np.load(f)
        if d.shape == rgb.shape[:2]:
            return d, True
    d = get_metric3d_depth(rgb, fx)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, d)
    return d, False


def main() -> None:
    inv = json.load(open("results/dataset/inventory.json"))
    subs = [r for r in inv
            if r.get("photo") and r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    print(f"{len(subs)} photo+scan plant subjects\n")

    rows = []
    for r in subs:
        t0 = time.time()
        try:
            rgb, fx, cropped = load_photo(r["photo"])
        except Exception as e:
            print(f"  {r['subject_id']}: photo load FAILED {e}")
            continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        depths = {}
        depths["metric3d"] = depth_of(rgb, fx, cache_key(r))
        try:
            depths["dav2"] = dav2_depth(rgb, cache_key(r))
        except Exception as e:
            print(f"  {r['subject_id']}: dav2 FAILED {e}")
        depth, hit = depths["metric3d"]

        row = {"subject_id": r["subject_id"], "session": r["session"],
               "subject_class": r["subject_class"], "environment": r["environment"],
               "label": r["label"], "tier": r["tier"], "H_m": H,
               "fx_px": round(fx, 1), "cropped_frame": cropped,
               "px": f"{rgb.shape[1]}x{rgb.shape[0]}", "depth_cached": hit}

        for m in SEGS:
            try:
                mask, info = segment_plant_checked(bgr, method=m, return_info=True)
                mask = mask.astype(bool)
            except Exception as e:
                row[f"err_seg_{m}"] = str(e)[:70]
                continue
            row[f"maskfrac_{m}"] = round(float(mask.mean()), 4)
            row[f"maskok_{m}"] = bool(info["ok"])
            px_cm = H * 100.0 / fx
            row[f"area_{m}_cm2"] = round(float(mask.sum()) * px_cm ** 2, 1)
            for bname, (dep, _h) in depths.items():
                for a in ANCHORS:
                    # backwards-compatible column name for the metric3d default
                    col = (f"vol_{m}_{a}_L" if bname == "metric3d"
                           else f"vol_dav2_{m}_{a}_L")
                    try:
                        fn = (anchor_and_measure_support if a == "support"
                              else anchor_and_measure)
                        res, _, _ = fn(dep, mask, H, fx, fx)
                        row[col] = round(res["volume_cm3"] / 1000.0, 4)
                        if bname == "metric3d" and m == "hsv" and a == "support":
                            row["support_spread_cm"] = res.get("support_spread_cm_p90")
                            row["canopy_h_mean_cm"] = res.get("canopy_height_mean_cm")
                    except Exception as e:
                        row[col] = None
                        row[f"err_{bname}_{m}_{a}"] = str(e)[:70]
        rows.append(row)
        print(f"  {row['subject_id']:8s} {r['session']} {r['label'][:20]:22s} "
              f"fx={fx:7.1f} H={H:.2f} cache={'hit' if hit else 'MISS'} "
              f"hsv_sup={row.get('vol_hsv_support_L')} ({time.time()-t0:.0f}s)")

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "image_volumes_all.json", "w"), indent=1)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT / "image_volumes_all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} subjects -> {OUT}/image_volumes_all.{{json,csv}}")


if __name__ == "__main__":
    main()
