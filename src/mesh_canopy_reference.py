#!/usr/bin/env python3
"""Canopy-only LiDAR reference -- matches the image pipeline's segmentation.

mesh_plant_volume.py measures everything above the floor inside the plant blob:
canopy, stems AND pot. The image pipeline measures only what `segment_plant`
accepts (green + red HSV). Comparing those two is apples-to-oranges, and part of
the img/LiDAR offset is just that mismatch.

`textured_output.obj` carries a texture, so mesh vertices can be coloured and the
SAME HSV rule applied to them. That makes the reference measure the same physical
thing the image does.

Effect (5 plants, Metric3D, support anchor):
    reference = whole plant blob   ->  mean ratio 0.35, CV 38%
    reference = canopy only        ->  mean ratio 0.41, CV 25%
So matching the segmentation removes about a third of the scatter. It does NOT
close the offset -- ~0.4 remains, consistent with the ~0.7x relief compression
already measured on rigid known objects plus residual top-surface-only loss.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage

from mesh_plant_volume import ground_offset, camera_focus_point, MIN_H, CELL_M, CROP_R

ROOT = Path("Fixed Height Images")


def hsv_plant_vertices(rgb):
    """Same thresholds as reconstruct_volume.segment_plant, applied to vertices."""
    h = cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.uint8),
                     cv2.COLOR_RGB2HSV).reshape(-1, 3)
    green = (h[:, 0] >= 25) & (h[:, 0] <= 95) & (h[:, 1] >= 30) & (h[:, 2] >= 30)
    red_lo = (h[:, 0] <= 12) & (h[:, 1] >= 70) & (h[:, 2] >= 50)
    red_hi = (h[:, 0] >= 165) & (h[:, 1] >= 70) & (h[:, 2] >= 50)
    return green | red_lo | red_hi


def _heightfield(xz, h, sel):
    """Litres under the top surface of the largest connected blob in `sel`."""
    p, ph = xz[sel], h[sel]
    if len(p) < 30:
        return 0.0, 0.0
    lo = p.min(axis=0)
    nx, nz = (np.ceil((p.max(axis=0) - lo) / CELL_M).astype(int) + 1)
    ix = np.clip(((p[:, 0] - lo[0]) / CELL_M).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 1] - lo[1]) / CELL_M).astype(int), 0, nz - 1)
    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    lab, n = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
    if n == 0:
        return 0.0, 0.0
    keep = 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1))))
    blob = occ & (lab == keep)
    vol_L = float(np.clip(top[blob], 0, None).sum() * CELL_M ** 2) * 1000
    return vol_L, float(blob.sum() * CELL_M ** 2) * 1e4


def analyse(scan_dir):
    mesh = trimesh.load(scan_dir / "textured_output.obj", force="mesh")
    v = np.asarray(mesh.vertices)
    col = np.asarray(mesh.visual.to_color().vertex_colors)[:, :3]

    y0, tilt, inl = ground_offset(v)
    h = v[:, 1] - y0
    xz = v[:, [0, 2]]
    focus, n_hits = camera_focus_point(scan_dir, y0)
    centre = focus[[0, 2]] if focus is not None else xz[h > MIN_H].mean(axis=0)

    near = (np.linalg.norm(xz - centre, axis=1) < CROP_R) & (h > MIN_H)
    is_plant = hsv_plant_vertices(col)

    all_L, all_foot = _heightfield(xz, h, near)
    can_L, can_foot = _heightfield(xz, h, near & is_plant)
    return {
        "mesh": scan_dir.name,
        "allmesh_L": round(all_L, 3),
        "canopy_L": round(can_L, 3),
        "canopy_footprint_cm2": round(can_foot, 1),
        "green_frac_of_blob": round(float((near & is_plant).sum() / max(near.sum(), 1)), 3),
        "n_focus_hits": n_hits,
    }


def main():
    img = {r["scan"]: r["img_vol_L"]
           for r in json.load(open("results/fixed_height_pipeline.json"))}
    rows = [analyse(d) for d in sorted(ROOT.glob("2026*")) if d.is_dir()]

    print(f"{'scan':<22}{'allmesh_L':>11}{'canopy_L':>10}{'green%':>8}"
          f"{'img_L':>8}{'img/all':>9}{'img/canopy':>12}")
    print("-" * 80)
    r_all, r_can = [], []
    for r in rows:
        iv = img.get(r["mesh"])
        if iv is None:
            continue
        ra = iv / r["allmesh_L"] if r["allmesh_L"] else 0
        rc = iv / r["canopy_L"] if r["canopy_L"] else 0
        r_all.append(ra); r_can.append(rc)
        r["img_L"] = iv; r["ratio_allmesh"] = round(ra, 3); r["ratio_canopy"] = round(rc, 3)
        print(f"{r['mesh']:<22}{r['allmesh_L']:>11.2f}{r['canopy_L']:>10.2f}"
              f"{100*r['green_frac_of_blob']:>7.0f}%{iv:>8.2f}{ra:>9.2f}{rc:>12.2f}")

    for nm, v in (("img/all-mesh", np.array(r_all)), ("img/canopy-only", np.array(r_can))):
        print(f"\n{nm:<16} mean={v.mean():.2f}  CV={v.std()/v.mean()*100:.0f}%")

    out = Path("results/mesh_canopy_reference.json")
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
