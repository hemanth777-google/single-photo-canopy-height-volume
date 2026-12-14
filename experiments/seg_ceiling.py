#!/usr/bin/env python3
"""Is segmentation the thing blocking a field volume pipeline? Direct test.

THE IDEA. The LiDAR plant blob lives in ARKit world coordinates and every scan
frame carries its own camera pose and intrinsics, so the blob can be PROJECTED
into the image. That yields a per-pixel mask of the target plant derived from
geometry, not colour -- the first field segmentation ground truth this project
has had. Visual check: results/dataset/_proj_check.png.

WHAT IT BUYS. Two numbers that have never been measurable:

  1. HOW BAD IS HSV, really. IoU of the colour mask against the projected mask,
     per plant and per weed. Until now segmentation failure was only visible
     through the mask-quality gate, which says a mask is wrong but not by how
     much or in which direction.

  2. THE SEGMENTATION CEILING. Run the identical volume pipeline twice on the
     same frame, changing ONLY the mask: HSV versus projected-truth. If the
     projected mask fixes the volume, segmentation is the blocker and the work
     to do is a learned instance segmenter. If it does not, the limit is depth
     or the reference, and a better segmenter would be wasted effort.

The projected mask is a SEED, not a perfect boundary -- the mesh is sparse, so
it under-covers the true canopy and is morphologically closed to bridge sampling
gaps. It is therefore a lower bound on achievable segmentation, which makes the
ceiling test conservative: a real segmenter could do better than this, not worse.

NOTE this cannot be the deployed method -- a robot has no LiDAR at inference.
It is an oracle used to locate the bottleneck, and a source of training targets.

Writes results/dataset/seg_ceiling.{json,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from canopy_volume import anchor_and_measure
from mesh_plant_volume import CROP_R, MIN_H, camera_focus_point, ground_offset
from segment_plant_sam import segment_plant_checked
from support_surface_anchor import anchor_and_measure_support

CACHE = Path("results/depth_cache/mv")
CLOSE = 25          # px, bridges gaps between sparsely sampled mesh vertices


def plant_blob(d: Path):
    obj = d / "export_refined.obj"
    if not obj.exists():
        obj = d / "export.obj"
    v = np.asarray(trimesh.load(obj, force="mesh").vertices)
    y0, _, _ = ground_offset(v)
    h = v[:, 1] - y0
    xz = v[:, [0, 2]]
    f, _ = camera_focus_point(d, y0)
    c = f[[0, 2]] if f is not None else xz[h > MIN_H].mean(0)
    return v[(np.linalg.norm(xz - c, axis=1) < CROP_R) & (h > MIN_H)]


def projected_mask(P, fj: Path, W: int, H: int):
    j = json.load(open(fj))
    M = np.array(j["cameraPoseARFrame"], float).reshape(4, 4)
    K = np.array(j["intrinsics"], float).reshape(3, 3)
    Rt = np.linalg.inv(M)
    Pc = (Rt[:3, :3] @ P.T).T + Rt[:3, 3]
    X = Pc[Pc[:, 2] < 0].copy()
    if len(X) < 20:
        return None
    X[:, 1] *= -1
    X[:, 2] *= -1
    uv = (K @ X.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    uv = uv[ok]
    if len(uv) < 20:
        return None
    m = np.zeros((H, W), bool)
    m[uv[:, 1].astype(int), uv[:, 0].astype(int)] = True
    m = ndimage.binary_closing(m, np.ones((CLOSE, CLOSE)))
    return ndimage.binary_fill_holes(m)


def main() -> None:
    frames = json.load(open("results/dataset/multiview_frames.json"))
    inv = {r["subject_id"]: r for r in
           json.load(open("results/dataset/inventory.json"))}
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}

    by: dict = {}
    for f in frames:
        by.setdefault(f["subject_id"], []).append(f)

    rows = []
    for sid, fs in sorted(by.items()):
        r = inv.get(sid)
        if not r or not r.get("scan_dir"):
            continue
        d = Path(r["scan_dir"])
        try:
            P = plant_blob(d)
        except Exception as e:
            print(f"  {sid}: blob failed {e}")
            continue
        for f in fs:
            jpg = d / f"{f['frame']}.jpg"
            if not jpg.exists():
                continue
            rgb = np.asarray(Image.open(jpg).convert("RGB"))
            H, W = rgb.shape[:2]
            gt = projected_mask(P, d / f"{f['frame']}.json", W, H)
            if gt is None or gt.sum() < 500:
                continue
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            try:
                hsv, info = segment_plant_checked(bgr, method="hsv", return_info=True)
                hsv = hsv.astype(bool)
            except Exception:
                continue
            dep_f = CACHE / f"{sid}_{f['frame']}.npy"
            if not dep_f.exists():
                continue
            dep = np.load(dep_f)
            if dep.shape != (H, W):
                continue

            inter = float((hsv & gt).sum())
            union = float((hsv | gt).sum())
            rec = {
                "subject_id": sid, "session": r["session"],
                "subject_class": r["subject_class"], "label": r["label"],
                "frame": f["frame"], "H_m": f["H_m"],
                "gt_frac": round(float(gt.mean()), 4),
                "hsv_frac": round(float(hsv.mean()), 4),
                "iou": round(inter / union, 4) if union else 0.0,
                "recall": round(inter / float(gt.sum()), 4),
                "precision": round(inter / float(hsv.sum()), 4) if hsv.sum() else 0.0,
                "hsv_over_gt_area": round(float(hsv.sum()) / float(gt.sum()), 3),
                "ref_L": ops.get(sid, {}).get("heightfield_L"),
            }
            for tag, mk in (("hsv", hsv), ("gt", gt)):
                for a, fn in (("support", anchor_and_measure_support),
                              ("median", anchor_and_measure)):
                    try:
                        res, _, _ = fn(dep, mk, f["H_m"], f["fx"], f["fx"])
                        rec[f"vol_{tag}_{a}_L"] = round(res["volume_cm3"] / 1000, 3)
                    except Exception:
                        rec[f"vol_{tag}_{a}_L"] = None
            rows.append(rec)
        got = [x for x in rows if x["subject_id"] == sid]
        if got:
            print(f"  {sid:8s} {r['label'][:18]:20s} {len(got)} fr  "
                  f"IoU={np.mean([g['iou'] for g in got]):.3f}  "
                  f"HSV/GT area={np.mean([g['hsv_over_gt_area'] for g in got]):.1f}x")

    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    json.dump(rows, open("results/dataset/seg_ceiling.json", "w"), indent=1)
    if rows:
        with open("results/dataset/seg_ceiling.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"\n{len(rows)} frames over {len({r['subject_id'] for r in rows})} subjects")


if __name__ == "__main__":
    main()
