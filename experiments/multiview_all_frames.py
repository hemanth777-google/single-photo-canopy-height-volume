#!/usr/bin/env python3
"""Run the pipeline on EVERY usable scan frame, not just the one hero photo.

WHY. Every result so far rests on ONE photograph per plant. That conflates two
different failures: the method being wrong, and the method being unstable. A
single photo cannot separate them. But each 3D Scanner App scan carries 23-172
RGB frames, every one with its TRUE ARKit camera pose and TRUE per-frame
intrinsics -- so each frame is an independent test image of the same plant with
a known camera height. 4596 frames exist across the 45 scans.

This gives two things nothing in the project has had:

  REPEATABILITY  the spread of predicted volume across independent views of the
                 SAME plant. This needs no ground truth at all -- it is a
                 property of the method. If one plant photographed from five
                 near-nadir viewpoints yields five very different volumes, the
                 single-photo results are noise-limited regardless of reference.

  MULTI-VIEW     whether averaging a few views predicts the LiDAR reference
                 better than one photo does, and how many views it takes.

CAMERA HEIGHT IS PER FRAME AND TRUE. The 2026-08-17 analysis showed that running
handheld frames at the frozen RIG_HEIGHT_M = 1.0 collapses the ranking to -0.900
because the real heights varied 0.66-1.01 m. Here each frame is run at ITS OWN
height above that plant's own ground plane, and at its own fx from the frame's
intrinsics matrix, so that failure mode is removed by construction rather than
assumed away.

Frames are selected for being near-nadir (the deployment geometry) and spread
across the orbit so the views are as independent as the capture allows.

EXPLORATORY.  Writes results/dataset/multiview_frames.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

from canopy_volume import anchor_and_measure
from mesh_plant_volume import ground_offset
from reconstruct_volume import get_metric3d_depth
from segment_plant_sam import segment_plant_checked
from support_surface_anchor import anchor_and_measure_support

CACHE = Path("results/depth_cache/mv")
OUT = Path("results/dataset")
MAX_TILT_DEG = 25.0      # near-nadir; the deployment geometry
N_FRAMES = 5             # per scan
H_MIN, H_MAX = 0.35, 2.5  # metres above that plant's ground plane


def frame_geometry(fj: Path, y0: float):
    """True camera height above the plant's ground plane, and tilt from nadir."""
    try:
        j = json.load(open(fj))
        M = np.array(j["cameraPoseARFrame"], float).reshape(4, 4)
        K = j["intrinsics"]
    except Exception:
        return None
    C, d = M[:3, 3], -M[:3, 2]          # ARKit cameras look down their own -Z
    n = np.linalg.norm(d)
    if n < 1e-9:
        return None
    d = d / n
    tilt = float(np.degrees(np.arccos(np.clip(-d[1], -1, 1))))   # 0 = straight down
    return {"H_m": float(C[1] - y0), "tilt_deg": tilt,
            "fx": float(K[0]), "fy": float(K[4])}


def pick(scan: Path, y0: float):
    """Near-nadir frames, spread evenly over the orbit."""
    cands = []
    for fj in sorted(scan.glob("frame_*.json")):
        g = frame_geometry(fj, y0)
        if g is None or not (H_MIN <= g["H_m"] <= H_MAX) or g["tilt_deg"] > MAX_TILT_DEG:
            continue
        if not fj.with_suffix(".jpg").exists():
            continue
        cands.append({**g, "jpg": fj.with_suffix(".jpg"), "stem": fj.stem})
    if not cands:
        return []
    cands.sort(key=lambda c: c["stem"])
    if len(cands) <= N_FRAMES:
        return cands
    idx = np.linspace(0, len(cands) - 1, N_FRAMES).round().astype(int)
    return [cands[i] for i in sorted(set(idx))]


def depth_of(rgb, fx, key):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{key}.npy"
    if f.exists():
        d = np.load(f)
        if d.shape == rgb.shape[:2]:
            return d
    d = get_metric3d_depth(rgb, fx)
    np.save(f, d)
    return d


def main() -> None:
    inv = json.load(open("results/dataset/inventory.json"))
    subs = [r for r in inv if r.get("scan_dir") and r.get("mesh")
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    print(f"{len(subs)} scanned plant/weed subjects\n")

    rows = []
    for r in subs:
        scan = Path(r["scan_dir"])
        obj = scan / "export_refined.obj"
        if not obj.exists():
            obj = scan / "export.obj"
        try:
            v = np.asarray(trimesh.load(obj, force="mesh").vertices)
            y0, tilt_g, _ = ground_offset(v)
        except Exception as e:
            print(f"  {r['subject_id']}: ground failed {e}")
            continue
        frames = pick(scan, y0)
        if not frames:
            print(f"  {r['subject_id']:8s} no near-nadir frame within "
                  f"{MAX_TILT_DEG:.0f}deg / {H_MIN}-{H_MAX} m")
            continue
        t0 = time.time()
        for fr in frames:
            try:
                rgb = np.asarray(Image.open(fr["jpg"]).convert("RGB"))
            except Exception:
                continue
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            try:
                mask, info = segment_plant_checked(bgr, method="hsv", return_info=True)
                mask = mask.astype(bool)
            except Exception as e:
                continue
            key = f"{r['subject_id']}_{fr['stem']}"
            try:
                dep = depth_of(rgb, fr["fx"], key)
            except Exception as e:
                print(f"    depth failed {key}: {e}")
                continue
            rec = {"subject_id": r["subject_id"], "session": r["session"],
                   "subject_class": r["subject_class"], "label": r["label"],
                   "frame": fr["stem"], "H_m": round(fr["H_m"], 4),
                   "tilt_deg": round(fr["tilt_deg"], 2), "fx": round(fr["fx"], 1),
                   "maskfrac": round(float(mask.mean()), 4),
                   "maskok": bool(info["ok"])}
            for a, fn in (("support", anchor_and_measure_support),
                          ("median", anchor_and_measure)):
                try:
                    res, _, _ = fn(dep, mask, fr["H_m"], fr["fx"], fr["fy"])
                    rec[f"vol_{a}_L"] = round(res["volume_cm3"] / 1000.0, 4)
                except Exception:
                    rec[f"vol_{a}_L"] = None
            rows.append(rec)
        got = [x for x in rows if x["subject_id"] == r["subject_id"]]
        vs = [x["vol_support_L"] for x in got if x.get("vol_support_L")]
        cv = (float(np.std(vs, ddof=1) / np.mean(vs)) if len(vs) > 1 else float("nan"))
        print(f"  {r['subject_id']:8s} {r['label'][:20]:22s} {len(got)} frames  "
              f"H {min(f['H_m'] for f in frames):.2f}-{max(f['H_m'] for f in frames):.2f} m  "
              f"CV={cv:.2f}  ({time.time()-t0:.0f}s)")

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "multiview_frames.json", "w"), indent=1)
    if rows:
        cols = list(rows[0])
        with open(OUT / "multiview_frames.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print(f"\n{len(rows)} frames over "
          f"{len({r['subject_id'] for r in rows})} subjects "
          f"-> {OUT}/multiview_frames.{{json,csv}}")


if __name__ == "__main__":
    main()
