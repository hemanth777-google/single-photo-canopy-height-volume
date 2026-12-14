#!/usr/bin/env python3
"""LiDAR reference volume for the PLANT ONLY -- rebuilt.

Two bugs in mesh_reference_volume.heightfield_volume made the reference unusable
as a validation instrument. Both are fixed here.

BUG 1 -- the up-normal can come out upside down.
    fit_ground_plane orients its RANSAC normal with "point toward the side
    holding most vertices". For scan 2026_07_12_18_41_31 (the `Long` plant) that
    heuristic picks the wrong side and returns n = [-0.01, -1.00, 0.00]: DOWN.
    Heights are then measured downward, so the floor away from the plant scores
    as tall while the plant itself scores ~0. That single sign flip is why `Long`
    reported a 68.5 cm mean canopy height and 19.56 L.
    FIX: 3D Scanner App meshes are ARKit-world, which is gravity-aligned, so up
    is +Y by construction. All five scans' RANSAC planes sit within 1.4 deg of
    +/-Y, confirming the fit itself is fine and only the sign was wrong. We take
    up = +Y and use RANSAC only for the ground OFFSET.

BUG 2 -- the height field is aliased.
    A 200x200 grid over a 129 cm room-scale mesh is a 0.65 cm cell, far finer
    than a 10k-vertex mesh can populate: 1006 occupied cells fall into 789
    disconnected blobs (avg 1.3 cells each). So `heightfield_L` was integrating a
    sparse scatter, not a surface, and `footprint_cm2` was counting whichever
    cells happened to catch a vertex.
    FIX: crop to the plant first, then grid at 1 cm where the vertex density
    actually supports it.

Plant isolation: the operator orbited the phone around the plant, so ARKit's own
per-frame `cameraPoseARFrame` says where it is -- intersect each view ray with
the ground plane and take the robust centre of the hits.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

from mesh_reference_volume import fit_ground_plane, M3_TO_L

ROOT = Path("Fixed Height Images")
UP = np.array([0.0, 1.0, 0.0])   # ARKit world is gravity-aligned
MIN_H = 0.02                     # below 2 cm is bare ground
CELL_M = 0.01                    # 1 cm grid -- matches mesh vertex density
CROP_R = 0.45                    # keep within 45 cm of the orbit centre


def ground_offset(v):
    """Height of the floor along +Y, from RANSAC, with the sign bug bypassed."""
    nrm, p0, inl = fit_ground_plane(v)
    tilt_deg = float(np.degrees(np.arccos(np.clip(abs(nrm @ UP), 0, 1))))
    return float(p0 @ UP), tilt_deg, inl / len(v)


def camera_focus_point(scan_dir, y0):
    """Ground point the operator was orbiting (world coords), or None.

    cameraPoseARFrame is a row-major 4x4 camera->world; ARKit cameras look down
    their own -Z. Intersect each view ray with the plane Y = y0 and take the
    component-wise median, which shrugs off frames aimed at the floor or ceiling
    while the operator walked around.
    """
    hits = []
    for f in sorted(scan_dir.glob("frame_*.json")):
        try:
            pose = json.load(open(f))["cameraPoseARFrame"]
        except (KeyError, json.JSONDecodeError, OSError):
            continue
        M = np.array(pose, dtype=float).reshape(4, 4)
        C, d = M[:3, 3], -M[:3, 2]
        if abs(d[1]) < 1e-6:
            continue
        t = (y0 - C[1]) / d[1]
        if t <= 0 or t > 5.0:
            continue
        hits.append(C + t * d)
    if not hits:
        return None, 0
    return np.median(np.array(hits), axis=0), len(hits)


def plant_heightfield(mesh, scan_dir):
    v = np.asarray(mesh.vertices)
    y0, tilt_deg, inl = ground_offset(v)
    h = v[:, 1] - y0                      # height above floor, +Y up
    xz = v[:, [0, 2]]                     # horizontal plane

    focus, n_hits = camera_focus_point(scan_dir, y0)
    if focus is None:
        centre, how = xz[h > MIN_H].mean(axis=0), "centroid_fallback"
    else:
        centre, how = focus[[0, 2]], "camera_focus"

    near = (np.linalg.norm(xz - centre, axis=1) < CROP_R) & (h > MIN_H)
    if near.sum() < 50:
        return None

    p, ph = xz[near], h[near]
    lo = p.min(axis=0)
    nx, nz = (np.ceil((p.max(axis=0) - lo) / CELL_M).astype(int) + 1)
    ix = np.clip(((p[:, 0] - lo[0]) / CELL_M).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 1] - lo[1]) / CELL_M).astype(int), 0, nz - 1)

    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)

    # One 1-cell closing to bridge sampling gaps, then keep the blob at centre.
    lab, n = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
    cx = int(np.clip((centre[0] - lo[0]) / CELL_M, 0, nx - 1))
    cz = int(np.clip((centre[1] - lo[1]) / CELL_M, 0, nz - 1))
    keep = int(lab[cx, cz])
    if keep == 0:
        sizes = ndimage.sum(occ, lab, range(1, n + 1))
        keep = 1 + int(np.argmax(sizes))
        how += "_largest"
    plant = occ & (lab == keep)

    cell_area = CELL_M ** 2
    hs = np.clip(top[plant], 0, None)
    return {
        "mesh": scan_dir.name,
        "select": how,
        "n_focus_hits": n_hits,
        "plane_tilt_deg": round(tilt_deg, 2),
        "ground_inlier_frac": round(inl, 3),
        "n_vertices_used": int(plant.sum()),
        "plant_L": round(float(hs.sum() * cell_area) * M3_TO_L, 3),
        "plant_footprint_cm2": round(float(plant.sum() * cell_area) * 1e4, 1),
        "plant_mean_h_cm": round(float(hs.mean()) * 100, 1),
        "plant_max_h_cm": round(float(hs.max()) * 100, 1),
    }


def main():
    old = {r["mesh"]: r for r in json.load(open("results/mesh_reference_volume.json"))}
    rows = []
    for d in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("2026")):
        obj = d / "export_refined.obj"
        if not obj.exists():
            obj = d / "export.obj"
        if not obj.exists():
            continue
        try:
            r = plant_heightfield(trimesh.load(obj, force="mesh"), d)
            if r:
                rows.append(r)
        except Exception as e:
            print(f"ERROR {d.name}: {e}", file=sys.stderr)

    print(f"{'scan':<22}{'plant_L':>9}{'mean_h':>8}{'max_h':>7}{'foot_cm2':>10}{'tilt':>6}"
          f"   |{'OLD_L':>8}{'OLD_mean_h':>11}{'new/old':>9}  {'select':<18}")
    print("-" * 108)
    for r in rows:
        o = old.get(r["mesh"], {})
        o_L = o.get("heightfield_L")
        o_h = (o_L * 1000 / o["footprint_cm2"]) if o_L else float("nan")
        print(f"{r['mesh']:<22}{r['plant_L']:>9.2f}{r['plant_mean_h_cm']:>8.1f}"
              f"{r['plant_max_h_cm']:>7.1f}{r['plant_footprint_cm2']:>10.1f}"
              f"{r['plane_tilt_deg']:>6.1f}   |{o_L:>8.2f}{o_h:>11.1f}"
              f"{r['plant_L']/o_L:>9.2f}  {r['select']:<18}")

    out = Path("results/mesh_plant_volume.json")
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
