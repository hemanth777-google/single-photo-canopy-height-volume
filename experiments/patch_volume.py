#!/usr/bin/env python3
"""Vegetation volume in a fixed ground PATCH -- no instance segmentation.

WHY THE PROBLEM IS BEING RESTATED. Nine attempts to isolate one plant from its
neighbours in a field image have now failed: centre connected-blob, a 0.45 m
radial crop, support-contrast, and five SAM2 prompting schemes (single centre
point, multi-point, point+negative, centre box, HSV-derived box). Measured
against LiDAR-projected ground truth the best of them reaches IoU 0.089 on crops
and 0.007 on weeds, against a target that occupies 3.1 % of the frame. In a
field, neighbouring plants of one species touch and overlap; the instance
boundary is often not present in a top-down image at all.

But a sprayer does not spray a plant. It sprays a FOOTPRINT. What the dose
should depend on is how much plant material sits inside that footprint, which is
a question about an area of ground, not about an individual. That reformulation
deletes the part that has proved unsolvable, and it is what the hardware
physically does.

It also uses the segmenter where it is strong. Against projected truth the HSV
mask has recall 0.95-0.97: it finds vegetation reliably and merely cannot say
which plant the vegetation belongs to. Patch measurement never asks.

BOTH SIDES MEASURE THE IDENTICAL PHYSICAL PATCH. For each frame the image-centre
ray is intersected with that scan's ground plane, giving a world point. A square
window of side S centred there defines the patch. Then:

  image side     each pixel's viewing ray is intersected with the same ground
                 plane -- pure geometry, no depth network -- and pixels whose
                 ground intersection falls inside the window form the patch
                 mask. Vegetation within it is integrated by the unmodified
                 frozen pipeline.
  reference side mesh vertices whose (x, z) fall inside the SAME world window
                 and rise above MIN_H are integrated as a 1 cm height field.

So this is a paired measurement of one physical patch by two instruments, not a
comparison of two different notions of "the plant". Unit of analysis is the
frame, so n is 157 rather than 32.

A side effect worth stating: the patch has a FIXED ground area, so the H^3
camera-height leak that inflated the whole-frame scan-frame result cannot
operate here. That is checked explicitly rather than assumed.

Writes results/dataset/patch_volume.{json,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

from canopy_volume import anchor_and_measure
from mesh_plant_volume import MIN_H, ground_offset
from segment_plant_sam import segment_plant_checked
from support_surface_anchor import anchor_and_measure_support

CACHE = Path("results/depth_cache/mv")
SIDES_CM = [20, 30, 40, 60]
CELL = 0.01


def ground_hit(M, K, W, H, y0, us=None, vs=None):
    """Intersect pixel rays with the plane y = y0. Returns world (x, z) per pixel."""
    R, C = M[:3, :3], M[:3, 3]
    if us is None:
        us, vs = np.meshgrid(np.arange(W), np.arange(H))
    x = (us - K[0, 2]) / K[0, 0]
    y = (vs - K[1, 2]) / K[1, 1]
    # camera looks down -Z with +Y up; image +v is down
    d = np.stack([x, -y, -np.ones_like(x)], -1)
    dw = d @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (y0 - C[1]) / dw[..., 1]
    t = np.where((t > 0) & np.isfinite(t), t, np.nan)
    return C[0] + t * dw[..., 0], C[2] + t * dw[..., 2]


def ref_patch_L(v, y0, cx, cz, side_m):
    h = v[:, 1] - y0
    inw = ((np.abs(v[:, 0] - cx) <= side_m / 2) &
           (np.abs(v[:, 2] - cz) <= side_m / 2) & (h > MIN_H))
    if inw.sum() < 10:
        return 0.0, 0
    p, ph = v[inw][:, [0, 2]], h[inw]
    lo = p.min(0)
    nx, nz = (np.ceil((p.max(0) - lo) / CELL).astype(int) + 1)
    ix = np.clip(((p[:, 0] - lo[0]) / CELL).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 1] - lo[1]) / CELL).astype(int), 0, nz - 1)
    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    return float(np.clip(top[occ], 0, None).sum() * CELL * CELL) * 1000, int(occ.sum())


def main() -> None:
    frames = json.load(open("results/dataset/multiview_frames.json"))
    inv = {r["subject_id"]: r for r in
           json.load(open("results/dataset/inventory.json"))}
    by: dict = {}
    for f in frames:
        by.setdefault(f["subject_id"], []).append(f)

    rows = []
    for sid, fs in sorted(by.items()):
        r = inv.get(sid)
        if not r or r["session"] not in ("S4", "S5"):
            continue
        d = Path(r["scan_dir"])
        obj = d / "export_refined.obj"
        if not obj.exists():
            obj = d / "export.obj"
        try:
            v = np.asarray(trimesh.load(obj, force="mesh").vertices)
            y0, _, _ = ground_offset(v)
        except Exception:
            continue
        for f in fs:
            jpg = d / f"{f['frame']}.jpg"
            dep_f = CACHE / f"{sid}_{f['frame']}.npy"
            if not jpg.exists() or not dep_f.exists():
                continue
            j = json.load(open(d / f"{f['frame']}.json"))
            M = np.array(j["cameraPoseARFrame"], float).reshape(4, 4)
            K = np.array(j["intrinsics"], float).reshape(3, 3)
            rgb = np.asarray(Image.open(jpg).convert("RGB"))
            H, W = rgb.shape[:2]
            dep = np.load(dep_f)
            if dep.shape != (H, W):
                continue
            # patch centre = where the image-centre ray meets the ground
            cx, cz = ground_hit(M, K, W, H, y0,
                                np.array([[W / 2]]), np.array([[H / 2]]))
            if not np.isfinite(cx[0, 0]):
                continue
            cx, cz = float(cx[0, 0]), float(cz[0, 0])
            gx, gz = ground_hit(M, K, W, H, y0)
            try:
                veg = segment_plant_checked(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                            method="hsv").astype(bool)
            except Exception:
                continue
            rec = {"subject_id": sid, "session": r["session"],
                   "subject_class": r["subject_class"], "label": r["label"],
                   "frame": f["frame"], "H_m": f["H_m"], "tilt_deg": f["tilt_deg"]}
            for S in SIDES_CM:
                s_m = S / 100.0
                win = (np.abs(gx - cx) <= s_m / 2) & (np.abs(gz - cz) <= s_m / 2)
                win = np.nan_to_num(win, nan=False).astype(bool)
                m = veg & win
                refL, cells = ref_patch_L(v, y0, cx, cz, s_m)
                rec[f"ref_{S}_L"] = round(refL, 4)
                rec[f"cells_{S}"] = cells
                rec[f"winpx_{S}"] = int(win.sum())
                rec[f"vegfrac_{S}"] = round(float(m.sum() / max(win.sum(), 1)), 4)
                for a, fn in (("support", anchor_and_measure_support),
                              ("median", anchor_and_measure)):
                    try:
                        res, _, _ = fn(dep, m, f["H_m"], f["fx"], f["fx"])
                        rec[f"img_{S}_{a}_L"] = round(res["volume_cm3"] / 1000, 4)
                    except Exception:
                        rec[f"img_{S}_{a}_L"] = None
            rows.append(rec)
        got = [x for x in rows if x["subject_id"] == sid]
        if got:
            print(f"  {sid:8s} {r['subject_class']:5s} {len(got)} fr  "
                  f"ref30={np.mean([g['ref_30_L'] for g in got]):7.2f} L  "
                  f"img30={np.mean([g['img_30_support_L'] or 0 for g in got]):7.2f} L  "
                  f"veg={np.mean([g['vegfrac_30'] for g in got]):.2f}")

    json.dump(rows, open("results/dataset/patch_volume.json", "w"), indent=1)
    if rows:
        cols = []
        for r0 in rows:
            for k in r0:
                if k not in cols:
                    cols.append(k)
        with open("results/dataset/patch_volume.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print(f"\n{len(rows)} frames")


if __name__ == "__main__":
    main()
