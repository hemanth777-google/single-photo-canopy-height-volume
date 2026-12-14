#!/usr/bin/env python3
"""Make the image side measure the SAME quantity the reference measures.

WHY. The reference (src/mesh_plant_volume.py, frozen) does four things to the
LiDAR cloud before it reports a volume:

  1. crops to CROP_R = 0.45 m around the plant centre,
  2. drops everything below MIN_H = 2 cm,
  3. rasterises to a 1 cm grid and keeps the TALLEST point per cell,
  4. keeps only the connected blob containing the centre.

The image side does none of them. It sums a per-pixel height field over every
green pixel anywhere in a ~1.4 m frame. So the two sides integrate different
regions of the world with different operators, and the measured 11x (crops) to
134x (weeds) mask over-coverage is partly a units mismatch rather than a model
error. experiments/matched_footprint.py applied step 1 alone, on the older
19-subject set; steps 2 to 4 have never been applied to an image.

This script ports the whole reference operator onto the image, and ablates it so
each step's contribution is separable. Nothing here is fitted to the reference:
CROP_R, MIN_H and the cell size are inherited constants, and the centre is either
the optical axis or the mask's own centroid, both available to a robot.

Writes results/appl/matched_operator.{json,csv}
"""
from __future__ import annotations

import csv, itertools, json, math, os, sys, time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"
OUT.mkdir(parents=True, exist_ok=True)

import depth_backends as db                     # noqa: E402
import segmenters as sg                         # noqa: E402
from canopy_volume import anchor_and_measure    # noqa: E402
from support_surface_anchor import anchor_and_measure_support  # noqa: E402
from unified_image_volumes import cache_key, load_photo        # noqa: E402

CELL_M = 0.01          # inherited from the reference
CROP_R_REF = 0.45      # inherited from the reference
MIN_H_REF = 0.02       # inherited from the reference
M3_TO_L = 1000.0
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


# ---------------------------------------------------------------- the operator
def matched_volume(height_map, depth_c, mask, fx, fy, *,
                   crop_r=CROP_R_REF, min_h=MIN_H_REF, grid=True,
                   isolate=True, centre="axis"):
    """Reference operator applied to an image-derived height field.

    height_map : per-pixel height above the ground plane, metres
    depth_c    : anchored metric depth, metres
    mask       : boolean vegetation mask
    Returns volume in litres, plus a few diagnostics.
    """
    h, w = depth_c.shape
    v, u = np.mgrid[0:h, 0:w]
    cx, cy = w / 2.0, h / 2.0
    # horizontal ground coordinates relative to the optical axis, metres
    X = (u - cx) * depth_c / fx
    Z = (v - cy) * depth_c / fy

    sel = mask & np.isfinite(height_map) & np.isfinite(X) & np.isfinite(Z)
    if min_h is not None:
        sel &= height_map > min_h
    if not sel.any():
        return 0.0, {"n_px": 0, "note": "empty after height floor"}

    px, pz, ph = X[sel], Z[sel], height_map[sel]

    if centre == "centroid":
        c = np.array([float(px.mean()), float(pz.mean())])
    else:
        c = np.array([0.0, 0.0])

    if crop_r is not None:
        keep = (px - c[0]) ** 2 + (pz - c[1]) ** 2 < crop_r ** 2
        if keep.sum() < 20:
            return 0.0, {"n_px": int(keep.sum()), "note": "empty after crop"}
        px, pz, ph = px[keep], pz[keep], ph[keep]

    if not grid:
        # frozen behaviour: sum per-pixel height x per-pixel ground footprint
        fp = (depth_c[sel] / fx) * (depth_c[sel] / fy)
        if crop_r is not None:
            fp = fp[keep]
        return float(np.sum(ph * fp)) * M3_TO_L, {"n_px": int(ph.size), "cells": 0}

    lo = np.array([px.min(), pz.min()])
    nx = int(np.ceil((px.max() - lo[0]) / CELL_M)) + 1
    nz = int(np.ceil((pz.max() - lo[1]) / CELL_M)) + 1
    if nx * nz > 4_000_000:
        return 0.0, {"n_px": int(ph.size), "note": "grid too large"}
    ix = np.clip(((px - lo[0]) / CELL_M).astype(int), 0, nx - 1)
    iz = np.clip(((pz - lo[1]) / CELL_M).astype(int), 0, nz - 1)

    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)        # tallest point per cell
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    if occ.sum() < 5:
        return 0.0, {"n_px": int(ph.size), "note": "too few cells"}

    if isolate:
        lab, n = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
        ci = int(np.clip((c[0] - lo[0]) / CELL_M, 0, nx - 1))
        cj = int(np.clip((c[1] - lo[1]) / CELL_M, 0, nz - 1))
        keep_lab = int(lab[ci, cj])
        how = "centre_blob"
        if keep_lab == 0:
            sizes = ndimage.sum(occ, lab, range(1, n + 1))
            keep_lab = 1 + int(np.argmax(sizes))
            how = "largest_blob"
        plant = occ & (lab == keep_lab)
    else:
        plant, how = occ, "all_cells"

    hs = np.clip(top[plant], 0, None)
    vol = float(hs.sum() * CELL_M ** 2) * M3_TO_L
    return vol, {"n_px": int(ph.size), "cells": int(plant.sum()), "select": how,
                 "footprint_cm2": round(float(plant.sum() * CELL_M ** 2) * 1e4, 1),
                 "mean_h_cm": round(float(hs.mean()) * 100, 2) if hs.size else 0.0}


# ---------------------------------------------------------------- variants
DEPTHS = ["metric3d", "zoedepth", "dav2_indoor"]
SEGS = ["hsv", "exgr"]
ANCHORS = ["median", "support"]

# the ablation: each row turns one part of the reference operator on or off
ABLATION = [
    # name                     crop_r  min_h  grid  isolate centre
    ("frozen",                 None,   None,  False, False, "axis"),
    ("crop",                   0.45,   None,  False, False, "axis"),
    ("crop+floor",             0.45,   0.02,  False, False, "axis"),
    ("crop+floor+grid",        0.45,   0.02,  True,  False, "axis"),
    ("matched",                0.45,   0.02,  True,  True,  "axis"),
    ("matched centroid",       0.45,   0.02,  True,  True,  "centroid"),
    ("matched r=0.30",         0.30,   0.02,  True,  True,  "axis"),
    ("matched r=0.60",         0.60,   0.02,  True,  True,  "axis"),
    ("matched no floor",       0.45,   None,  True,  True,  "axis"),
    ("grid+isolate no crop",   None,   0.02,  True,  True,  "axis"),
]


def main(limit=None):
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    subs = [r for r in inv
            if r.get("photo") and r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    if limit:
        subs = subs[:limit]
    print(f"{len(subs)} subjects | {len(ABLATION)} operator variants "
          f"| {len(DEPTHS)} depths x {len(SEGS)} masks x {len(ANCHORS)} anchors",
          flush=True)

    rows = []
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        t0 = time.time()
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception as e:
            print(f"  {sid}: photo FAILED {e}", flush=True)
            continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        key = cache_key(r)
        lab = r["label"].strip().lower()

        row = {"subject_id": sid, "session": r["session"], "label": r["label"],
               "cls": r["subject_class"], "env": r["environment"],
               "excl": (r["session"], lab) in E2, "ref_L": float(ref),
               "H_m": H, "fx": round(fx, 1)}

        masks = {}
        for m in SEGS:
            try:
                masks[m] = sg.segment(bgr, m)[0]
            except Exception as e:
                print(f"  {sid}: seg {m} failed {e}", flush=True)

        for dname in DEPTHS:
            try:
                d, kind, _ = db.get_depth(rgb, fx, key, dname)
            except Exception as e:
                print(f"  {sid}: depth {dname} failed {e}", flush=True)
                continue
            if kind != "metric_m":
                continue
            for mname, mask in masks.items():
                for aname in ANCHORS:
                    try:
                        fn = (anchor_and_measure if aname == "median"
                              else anchor_and_measure_support)
                        _, hmap, dcorr = fn(d, mask, H, fx, fx)
                    except Exception:
                        continue
                    for vname, cr, mh, grid, iso, ctr in ABLATION:
                        try:
                            vol, info = matched_volume(
                                hmap, dcorr, mask, fx, fx, crop_r=cr, min_h=mh,
                                grid=grid, isolate=iso, centre=ctr)
                        except Exception as e:
                            row[f"err|{dname}|{mname}|{aname}|{vname}"] = str(e)[:50]
                            continue
                        row[f"V|{dname}|{mname}|{aname}|{vname}"] = round(vol, 4)
                        if vname == "matched" and dname == "metric3d" and mname == "hsv":
                            row[f"cells_{aname}"] = info.get("cells")
                            row[f"foot_cm2_{aname}"] = info.get("footprint_cm2")
                            row[f"meanh_cm_{aname}"] = info.get("mean_h_cm")
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:12s} ref={float(ref):7.2f} L  "
              f"{time.time()-t0:5.1f}s", flush=True)

    cols = sorted({k for r in rows for k in r})
    head = [c for c in ("subject_id", "session", "label", "cls", "env", "excl",
                        "ref_L", "H_m", "fx") if c in cols]
    rest = [c for c in cols if c not in head]
    with open(OUT / "matched_operator_raw.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=head + rest, extrasaction="ignore")
        wtr.writeheader()
        wtr.writerows(rows)
    json.dump(rows, open(OUT / "matched_operator_raw.json", "w"), indent=1)
    print(f"\nwrote results/appl/matched_operator_raw.csv ({len(rows)} subjects)")
    return rows


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
