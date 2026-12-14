#!/usr/bin/env python3
"""Reference canopy volume from a LiDAR Advanced scan mesh (3D Scanner App .obj).

This is the *3D ground-truth reference* for the fixed-height pipeline. The single
top-down image estimate is validated against these numbers.

Meshes from the 3D Scanner App are metric (meters) but are open surfaces (they
capture the visible canopy shell, not a closed solid). So a raw watertight volume
is unreliable. We instead report several robust, well-defined proxies and let the
caller pick the one that matches the quantity the image pipeline estimates:

  * watertight_L   : trimesh volume if (and only if) the mesh is watertight.
  * convexhull_L   : volume of the convex hull (over-estimate; upper bound).
  * voxel_L        : occupied volume by voxelizing the surface then filling
                     (solid-ification) -- closest to true occupied envelope.
  * heightfield_L  : volume between the top surface and the mesh's own base
                     plane, integrated on a grid == what a single top view sees.
                     This is the apples-to-apples target for canopy_volume.py.

All volumes in litres (1 L = 1000 cm^3 = 1e-3 m^3).
"""

import sys
import json
from pathlib import Path

import numpy as np
import trimesh

M3_TO_L = 1000.0  # 1 m^3 = 1000 L


def fit_ground_plane(v, iters=2000, thresh=0.01, seed=0):
    """RANSAC the dominant (soil/floor) plane. Returns (normal, point) with the
    normal oriented to point UP (toward the plant side, where most mass sits)."""
    rng = np.random.default_rng(seed)
    best_inl, best = -1, None
    n = len(v)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = v[idx]
        nrm = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        d = np.abs((v - p0) @ nrm)
        inl = int((d < thresh).sum())
        if inl > best_inl:
            best_inl, best = inl, (nrm, p0)
    nrm, p0 = best
    # Orient up: normal should point toward the side holding most vertices.
    if ((v - p0) @ nrm).sum() < 0:
        nrm = -nrm
    return nrm, p0, best_inl


def heightfield_volume(mesh, grid=200, min_h=0.02):
    """Volume between canopy surface and the RANSAC-detected soil plane.

    Re-orients the mesh to its own ground plane (scans were captured in arbitrary
    orientation as the phone orbited), so this is the SAME physical quantity the
    single top-down image estimates. Cells whose column never rises above min_h
    (2 cm) are treated as bare floor and excluded from the footprint.
    Returns (volume_L, footprint_m2, plane_inlier_fraction).
    """
    v = np.asarray(mesh.vertices)
    nrm, p0, inl = fit_ground_plane(v)
    hgt = (v - p0) @ nrm                      # signed height above soil (m)
    # In-plane basis (u, w) orthonormal to the up-normal.
    a = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nrm, a); u /= np.linalg.norm(u)
    w = np.cross(nrm, u)
    pu, pw = v @ u, v @ w

    umin, wmin = pu.min(), pw.min()
    du = (pu.max() - umin) / grid
    dw = (pw.max() - wmin) / grid
    if du <= 0 or dw <= 0:
        return 0.0, 0.0, inl / len(v)

    iu = np.clip(((pu - umin) / du).astype(int), 0, grid - 1)
    iw = np.clip(((pw - wmin) / dw).astype(int), 0, grid - 1)
    cell = iu * grid + iw
    top = np.full(grid * grid, -np.inf)
    np.maximum.at(top, cell, hgt)

    filled = np.isfinite(top) & (top > min_h)
    cell_area = du * dw
    vol_m3 = float(np.clip(top[filled], 0, None).sum() * cell_area)
    footprint_m2 = float(filled.sum() * cell_area)
    return vol_m3 * M3_TO_L, footprint_m2, inl / len(v)


def voxel_volume(mesh: trimesh.Trimesh, pitch_m: float = 0.01):
    """Solid-filled voxel occupancy volume (pitch default 1 cm)."""
    try:
        vg = mesh.voxelized(pitch=pitch_m)
        vg = vg.fill()
        return float(vg.volume) * M3_TO_L
    except Exception as e:
        return None


def analyse(obj_path: Path, use: str = "export_refined.obj"):
    mesh = trimesh.load(obj_path, force="mesh")
    ext = mesh.bounds[1] - mesh.bounds[0]  # x,y,z extent (m)

    out = {
        "mesh": str(obj_path.parent.name),
        "n_vertices": int(len(mesh.vertices)),
        "n_faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "extent_cm": [round(float(e) * 100, 1) for e in ext],
        "convexhull_L": round(float(mesh.convex_hull.volume) * M3_TO_L, 3),
    }
    out["watertight_L"] = (
        round(float(mesh.volume) * M3_TO_L, 3) if mesh.is_watertight else None
    )
    hf_L, foot_m2, plane_frac = heightfield_volume(mesh)
    out["heightfield_L"] = round(hf_L, 3)
    out["footprint_cm2"] = round(foot_m2 * 1e4, 1)
    out["ground_inlier_frac"] = round(plane_frac, 3)
    vx = voxel_volume(mesh)
    out["voxel_L"] = round(vx, 3) if vx is not None else None
    return out


def main():
    root = Path("Fixed Height Images")
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    rows = []
    for d in folders:
        obj = d / "export_refined.obj"
        if not obj.exists():
            obj = d / "export.obj"
        if not obj.exists():
            continue
        try:
            rows.append(analyse(obj))
        except Exception as e:
            print(f"ERROR {d.name}: {e}", file=sys.stderr)

    print(json.dumps(rows, indent=2))

    print(f"\n{'scan':<22} {'wt?':>4} {'extent(cm)':>18} {'convex_L':>9} "
          f"{'voxel_L':>8} {'hfield_L':>9} {'foot_cm2':>9}")
    print("-" * 84)
    for r in rows:
        ext = "x".join(f"{e:.0f}" for e in r["extent_cm"])
        print(f"{r['mesh']:<22} {str(r['watertight']):>4} {ext:>18} "
              f"{r['convexhull_L']:>9} {str(r['voxel_L']):>8} "
              f"{r['heightfield_L']:>9} {r['footprint_cm2']:>9}")

    Path("results").mkdir(exist_ok=True)
    with open("results/mesh_reference_volume.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\nSaved results/mesh_reference_volume.json")


if __name__ == "__main__":
    main()
