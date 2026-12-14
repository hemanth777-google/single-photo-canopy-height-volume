#!/usr/bin/env python3
"""TRACK 1 of the pipeline benchmark: every single-image stack, one code path.

WHAT WAS WRONG WITH THE OLD COMPARISON
--------------------------------------
The 2026-08-29 result compared two "pipelines" that were byte-identical except
for one function call (Metric3D vs Depth Anything V2) and found them
indistinguishable (paired Wilcoxon p = 0.615). That is a backbone ablation. It
cannot tell you whether the ARCHITECTURE is wrong, because every arm shares the
same architecture: colour segmentation -> monocular metric depth -> plane anchor
-> height-field integration. If that chain is the problem, swapping the depth
model inside it can never reveal it.

WHAT THIS DOES INSTEAD
----------------------
Seventeen stacks that differ at every stage, grouped into families that encode
genuinely different hypotheses about how to get volume out of a photograph:

  mono_metric  colour mask -> METRIC depth -> 1-DOF ground anchor -> height field
               (Metric3D, DAv2-indoor, DAv2-OUTDOOR-large, ZoeDepth)
               The incumbent family. The new large outdoor model matters: the
               indoor metric head was always the wrong prior for a field scene,
               and this one has 25x the parameters.
               ⚠ Apple Depth Pro was implemented and then EXCLUDED for compute,
               not for quality. Its architecture fixes the input at 1536x1536
               (patch_size 384 at scale ratio 0.25) and refuses smaller inputs,
               and its multi-scale ViT ensemble costs >20 min per image on this
               CPU-only machine -- over 12 h for one table row. `depth_backends`
               still supports it; re-enable on a GPU box.

  mono_rel     colour mask -> RELATIVE depth -> affine ground fit -> height field
               A different scale story. See geometry_ops: a single fronto-parallel
               ground plane cannot identify affine scale, so both the scale-only
               assumption and the planarity-constrained fit are run and the gap
               between them is itself a measurement.

  seg_variant  the depth stage is held at Metric3D and the SEGMENTER is swapped
               for the vegetation indices agriculture actually uses (ExG, ExG-ExR)
               and for SAM 2. Isolates segmentation with everything else fixed.

  depth_free   no geometry stage at all: mask area, and allometric area^(3/2).
               These are the baselines every depth pipeline must beat to justify
               its depth stage. The 2026-08-26 decomposition already hinted a
               perfect segmenter is worth ~nothing; this asks the harder question
               of whether the DEPTH is worth anything.

  learned      DINOv2 features -> ridge on log volume. Route 2 of the field
               diagnosis: never build a metric depth map, so never inherit its
               noise floor. Scored leave-one-out AND across disjoint splits,
               because at n = 32 a context cue would otherwise carry it.

Every stack is scored later by experiments/benchmark_metrics.py against the same
LiDAR height-field reference, after the same leave-one-out scale calibration, so
raw unit differences between families cannot flatter anyone.

EXPLORATORY. The pre-registered confirmatory test is finished and it failed; the
§10 exemption is spent. Nothing here reopens H1. This is method comparison, and
it is labelled as such everywhere it is reported.

Writes results/benchmark/track1_raw.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

import depth_backends as db
import geometry_ops as go
import segmenters as sg
from canopy_volume import anchor_and_measure
from support_surface_anchor import anchor_and_measure_support
from unified_image_volumes import cache_key, load_photo

OUT = Path("results/benchmark")

# ---------------------------------------------------------------------------
# the registry: one row per stack, stages named explicitly
# ---------------------------------------------------------------------------
PIPELINES = [
    # id                family        seg      geometry        anchor              operator
    ("M3D-HSV-SUP",     "mono_metric", "hsv",  "metric3d",     "support",          "heightfield"),
    ("M3D-HSV-MED",     "mono_metric", "hsv",  "metric3d",     "median",           "heightfield"),
    ("DAV2I-HSV-SUP",   "mono_metric", "hsv",  "dav2_indoor",  "support",          "heightfield"),
    ("DAV2O-HSV-SUP",   "mono_metric", "hsv",  "dav2_outdoor", "support",          "heightfield"),
    ("ZOE-HSV-SUP",     "mono_metric", "hsv",  "zoedepth",     "support",          "heightfield"),
    ("DAV2R-HSV-DSC",   "mono_rel",    "hsv",  "dav2_rel",     "disparity_scale",  "heightfield"),
    ("DAV2R-HSV-DAF",   "mono_rel",    "hsv",  "dav2_rel",     "disparity_affine", "heightfield"),
    ("M3D-EXG-SUP",     "seg_variant", "exg",  "metric3d",     "support",          "heightfield"),
    ("M3D-EXGR-SUP",    "seg_variant", "exgr", "metric3d",     "support",          "heightfield"),
    ("M3D-SAM2-SUP",    "seg_variant", "sam2", "metric3d",     "support",          "heightfield"),
    ("M3D-CIVE-SUP",    "seg_variant", "cive", "metric3d",     "support",          "heightfield"),
    ("AREA-HSV",        "depth_free",  "hsv",  "none",         "none",             "area"),
    ("ALLO-HSV",        "depth_free",  "hsv",  "none",         "none",             "area^1.5"),
    ("AREA-EXG",        "depth_free",  "exg",  "none",         "none",             "area"),
    ("ALLO-EXG",        "depth_free",  "exg",  "none",         "none",             "area^1.5"),
    ("DINO-CLS",        "learned",     "none", "dinov2",       "none",             "ridge"),
    ("DINO-MASK",       "learned",     "hsv",  "dinov2",       "none",             "ridge"),
]

SEGS_NEEDED = sorted({p[2] for p in PIPELINES} - {"none"})
DEPTHS_NEEDED = sorted({p[3] for p in PIPELINES} - {"none", "dinov2"})


def run_anchor(kind, depth, mask, H, fx, anchor):
    """Dispatch to the anchor that is LEGITIMATE for this kind of depth map."""
    if anchor in ("support", "median"):
        if kind != "metric_m":
            raise ValueError(f"anchor {anchor!r} assumes metric depth, got {kind!r}")
        fn = anchor_and_measure_support if anchor == "support" else anchor_and_measure
        res, _, _ = fn(depth, mask, H, fx, fx)
        return res
    if anchor == "disparity_scale":
        return go.anchor_disparity_scale(depth, mask, H, fx, fx)[0]
    if anchor == "disparity_affine":
        return go.anchor_disparity_affine(depth, mask, H, fx, fx)[0]
    raise ValueError(f"unknown anchor {anchor!r}")


def main(limit=None) -> None:
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}

    subs = [r for r in inv
            if r.get("photo") and r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    if limit:
        subs = subs[:limit]
    print(f"{len(subs)} photo+scan subjects | "
          f"{len(PIPELINES)} pipelines | segs={SEGS_NEEDED} depths={DEPTHS_NEEDED}\n",
          flush=True)

    rows = []
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        t0 = time.time()
        try:
            rgb, fx, cropped = load_photo(r["photo"])
        except Exception as e:
            print(f"  {sid}: photo load FAILED {e}", flush=True)
            continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        key = cache_key(r)

        row = {
            "subject_id": sid, "session": r["session"], "label": r["label"],
            "subject_class": r["subject_class"], "environment": r["environment"],
            "tier": r["tier"], "H_m": H, "fx_px": round(fx, 1),
            "cropped_frame": cropped, "px": f"{rgb.shape[1]}x{rgb.shape[0]}",
            "ref_heightfield_L": ops.get(sid, {}).get("heightfield_L"),
            "ref_tilt_deg": ops.get(sid, {}).get("tilt_deg"),
        }

        # --- segmentation -----------------------------------------------------
        masks = {}
        for m in SEGS_NEEDED:
            try:
                mk, info = sg.segment(bgr, m)
                masks[m] = mk
                row[f"maskfrac_{m}"] = round(float(mk.mean()), 5)
                row[f"maskok_{m}"] = bool(info.get("ok"))
            except Exception as e:
                row[f"err_seg_{m}"] = f"{type(e).__name__}:{str(e)[:60]}"

        # --- depth ------------------------------------------------------------
        depths = {}
        for b in DEPTHS_NEEDED:
            try:
                d, kind, hit = db.get_depth(rgb, fx, key, b)
                depths[b] = (d, kind)
                row[f"depth_{b}_cached"] = hit
            except Exception as e:
                row[f"err_depth_{b}"] = f"{type(e).__name__}:{str(e)[:60]}"

        # --- DINOv2 features (stored separately; regression happens in metrics)
        try:
            import feature_regress as fr
            feats = fr.extract(rgb, masks.get("hsv"), key)
            row["dino_ok"] = True
            row["_dino_key"] = key
            del feats
        except Exception as e:
            row["dino_ok"] = False
            row["err_dino"] = f"{type(e).__name__}:{str(e)[:60]}"

        # --- run every stack --------------------------------------------------
        for pid, fam, seg, geom, anchor, op in PIPELINES:
            col = f"raw_{pid}"
            if geom == "dinov2":
                continue                      # fitted in benchmark_metrics.py
            try:
                if seg not in masks:
                    row[col] = None
                    continue
                mask = masks[seg]
                if not mask.any():
                    row[col] = None
                    row[f"err_{pid}"] = "empty_mask"
                    continue
                if geom == "none":
                    fn = go.area_volume if op == "area" else go.allometric_volume
                    res = fn(mask, H, fx, fx)
                else:
                    if geom not in depths:
                        row[col] = None
                        continue
                    d, kind = depths[geom]
                    res = run_anchor(kind, d, mask, H, fx, anchor)
                row[col] = round(res["volume_cm3"] / 1000.0, 6)
                if pid == "DAV2R-HSV-DAF":
                    row["daf_degenerate"] = res.get("affine_degenerate")
                    row["daf_tilt_deg"] = res.get("ground_tilt_deg")
                if anchor == "support" and seg == "hsv":
                    row[f"spread_{geom}"] = res.get("support_spread_cm_p90")
                    row[f"meanh_{geom}"] = res.get("canopy_height_mean_cm")
            except Exception as e:
                row[col] = None
                row[f"err_{pid}"] = f"{type(e).__name__}:{str(e)[:60]}"

        rows.append(row)
        done = sum(1 for p in PIPELINES if row.get(f"raw_{p[0]}") is not None)
        print(f"  [{n:2d}/{len(subs)}] {sid:8s} {r['session']} {r['label'][:18]:20s} "
              f"ref={row['ref_heightfield_L']} ok={done}/{len(PIPELINES)-2} "
              f"({time.time()-t0:.0f}s)", flush=True)

        OUT.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(OUT / "track1_raw.json", "w"), indent=1)

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT / "track1_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    json.dump([dict(zip(["id", "family", "segmenter", "geometry", "anchor", "operator"], p))
               for p in PIPELINES], open(OUT / "pipelines.json", "w"), indent=1)
    print(f"\n{len(rows)} subjects -> {OUT}/track1_raw.{{json,csv}}", flush=True)


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
