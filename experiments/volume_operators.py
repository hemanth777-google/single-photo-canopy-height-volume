#!/usr/bin/env python3
"""How much volume does a plant have? Six operators, one isolation.

THE QUESTION
------------
`mesh_plant_volume.py` answers "volume" with a 2.5D HEIGHT FIELD: per 1 cm cell
take the tallest vertex and integrate the whole column beneath it. That choice
was never compared against any alternative, yet it defines the project's primary
reference and therefore every score computed against it. The 2026-08-26 channel
analysis showed the consequence -- the reference's footprint hardly varies with
real plant extent (log-log slope 0.18) -- so the operator itself is now the thing
under test.

WHAT IS HELD FIXED
------------------
Plant isolation is imported unchanged from the frozen `mesh_plant_volume`:
same +Y up, same RANSAC ground offset, same camera_focus orbit centre, same
CROP_R = 0.45 m, same MIN_H = 2 cm. Only the OPERATOR that turns the isolated
points into a number changes. Importing does not modify the file, so the
PREREGISTRATION §10 freeze is intact (verified by hash after this script runs).

THE SIX OPERATORS
-----------------
  heightfield   frozen definition. Column from ground to the tallest vertex per
                1 cm cell. Fills every gap UNDER the canopy; drops cells with no
                vertex at all. Blind to overhang.
  shell_voxel   count of occupied 1 cm voxels. Measures reconstructed SURFACE,
                not enclosed space. Lower bound on material.
  closed_voxel  shell voxels + 3D binary closing, then fill interior cavities.
                An enclosed volume that still follows concavity.
  convex_hull   loosest closed surface. Upper bound. Ignores all concavity.
  alpha_shape   tight shrink-wrap: Delaunay tetrahedra whose circumradius is
                below alpha. This is the "wrap a tight mesh around it" idea --
                it follows concavities the hull cuts across. Swept over alpha.
  hull_of_parts sum of convex hulls of the mesh's connected components. Respects
                the gaps BETWEEN branches while filling each branch.

WHY THE RIGID OBJECTS MATTER MOST
---------------------------------
Two cardboard boxes were scanned and their true volume is known exactly from
tape (39x27.5x21.5 cm and 20.9x13.5x11.5 cm). A box is convex and sits flat, so
the correct operator must return the true volume. That is the only ambiguity-free
grading available anywhere in this project -- on plants there is no truth, only
two disagreeing instruments.

Writes results/dataset/volume_operators.{json,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay

from mesh_plant_volume import (CELL_M, CROP_R, MIN_H, camera_focus_point,
                               ground_offset)

M3_TO_L = 1000.0
ALPHAS = [0.03, 0.05, 0.10, 0.20]      # metres, shrink-wrap tightness
MAX_PTS = 9000                          # Delaunay cost guard


def isolate(mesh, scan_dir: Path):
    """Frozen isolation, but returning the 3D points instead of a grid."""
    v = np.asarray(mesh.vertices)
    if len(v) < 100:
        return None
    y0, tilt, inl = ground_offset(v)
    h = v[:, 1] - y0
    xz = v[:, [0, 2]]
    focus, n_hits = camera_focus_point(scan_dir, y0)
    centre = xz[h > MIN_H].mean(axis=0) if focus is None else focus[[0, 2]]
    near = (np.linalg.norm(xz - centre, axis=1) < CROP_R) & (h > MIN_H)
    if near.sum() < 50:
        return None
    p, ph = xz[near], h[near]

    # same 1 cm grid + one 3x3 closing + keep the blob under the orbit centre
    lo = p.min(0)
    nx, nz = (np.ceil((p.max(0) - lo) / CELL_M).astype(int) + 1)
    ix = np.clip(((p[:, 0] - lo[0]) / CELL_M).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 1] - lo[1]) / CELL_M).astype(int), 0, nz - 1)
    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    lab, n = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
    cx = int(np.clip((centre[0] - lo[0]) / CELL_M, 0, nx - 1))
    cz = int(np.clip((centre[1] - lo[1]) / CELL_M, 0, nz - 1))
    keep = int(lab[cx, cz])
    if keep == 0:
        keep = 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1))))
    plant = occ & (lab == keep)
    sel = plant[ix, iz]                       # per-point membership
    pts = np.c_[p[sel], ph[sel]]              # x, z, height  (metres)
    return {"pts": pts, "top": top, "plant": plant, "tilt": tilt,
            "inlier": inl, "n_focus": n_hits}


def op_heightfield(iso):
    hs = np.clip(iso["top"][iso["plant"]], 0, None)
    return float(hs.sum() * CELL_M * CELL_M) * M3_TO_L


def _vox(pts, pitch):
    return np.unique(np.floor(pts / pitch).astype(np.int64), axis=0)


def op_shell_voxel(iso, pitch=CELL_M):
    return float(len(_vox(iso["pts"], pitch)) * pitch ** 3) * M3_TO_L


def op_closed_voxel(iso, pitch=CELL_M):
    """Voxelise, close 1 voxel to bridge scan gaps, then fill enclosed cavities."""
    k = _vox(iso["pts"], pitch)
    k -= k.min(0)
    shape = k.max(0) + 3
    if np.prod(shape.astype(float)) > 4e7:
        return None
    g = np.zeros(shape, bool)
    g[k[:, 0] + 1, k[:, 1] + 1, k[:, 2] + 1] = True
    g = ndimage.binary_closing(g, np.ones((3, 3, 3)))
    filled = ndimage.binary_fill_holes(g)
    return float(filled.sum() * pitch ** 3) * M3_TO_L


def op_convex_hull(iso):
    p = iso["pts"]
    if len(p) < 4:
        return None
    try:
        return float(ConvexHull(p).volume) * M3_TO_L
    except Exception:
        return None


def _tet_vol(p, t):
    a, b, c, d = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]], p[t[:, 3]]
    return np.abs(np.einsum("ij,ij->i", a - d, np.cross(b - d, c - d))) / 6.0


def _circumradius(p, t):
    a, b, c, d = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]], p[t[:, 3]]
    ba, ca, da = b - a, c - a, d - a
    n = (np.einsum("ij,ij->i", ba, ba)[:, None] * np.cross(ca, da)
         + np.einsum("ij,ij->i", ca, ca)[:, None] * np.cross(da, ba)
         + np.einsum("ij,ij->i", da, da)[:, None] * np.cross(ba, ca))
    den = 2.0 * np.einsum("ij,ij->i", ba, np.cross(ca, da))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.norm(n, axis=1) / np.abs(den)


def op_alpha(iso, alpha):
    """3D alpha shape volume: Delaunay tets with circumradius < alpha."""
    p = iso["pts"]
    if len(p) > MAX_PTS:
        idx = np.random.default_rng(0).choice(len(p), MAX_PTS, replace=False)
        p = p[idx]
    if len(p) < 8:
        return None
    try:
        tri = Delaunay(p)
    except Exception:
        return None
    t = tri.simplices
    r = _circumradius(p, t)
    keep = np.isfinite(r) & (r < alpha)
    if keep.sum() == 0:
        return 0.0
    return float(_tet_vol(p, t[keep]).sum()) * M3_TO_L


def op_hull_of_parts(mesh, iso):
    """Sum of convex hulls of connected components, restricted to plant points."""
    p = iso["pts"]
    if len(p) < 8:
        return None
    # cluster in 3D at 3 cm so branches separate but leaves stay whole
    pitch = 0.03
    k = np.floor(p / pitch).astype(np.int64)
    k -= k.min(0)
    shape = k.max(0) + 3
    if np.prod(shape.astype(float)) > 4e7:
        return None
    g = np.zeros(shape, bool)
    g[k[:, 0] + 1, k[:, 1] + 1, k[:, 2] + 1] = True
    lab, n = ndimage.label(g)
    key = lab[k[:, 0] + 1, k[:, 1] + 1, k[:, 2] + 1]
    tot = 0.0
    for c in range(1, n + 1):
        q = p[key == c]
        if len(q) < 4:
            continue
        try:
            tot += ConvexHull(q).volume
        except Exception:
            pass
    return float(tot) * M3_TO_L


def main() -> None:
    inv = json.load(open("results/dataset/inventory.json"))
    out = []
    for r in inv:
        if not r.get("scan_dir") or not r.get("mesh"):
            continue
        d = Path(r["scan_dir"])
        obj = d / "export_refined.obj"
        if not obj.exists():
            obj = d / "export.obj"
        try:
            mesh = trimesh.load(obj, force="mesh")
        except Exception as e:
            print(f"  skip {r['subject_id']}: load failed {e}")
            continue
        iso = isolate(mesh, d)
        if iso is None:
            print(f"  skip {r['subject_id']}: isolation empty")
            continue
        row = {
            "subject_id": r["subject_id"], "session": r["session"],
            "subject_class": r["subject_class"], "label": r["label"],
            "tier": r["tier"], "n_plant_pts": int(len(iso["pts"])),
            "tilt_deg": round(iso["tilt"], 2),
            "true_volume_cm3": r.get("true_volume_cm3"),
            "tape_height_cm": r.get("tape_height_cm"),
            "tape_width_cm": r.get("tape_width_cm"),
            "heightfield_L": round(op_heightfield(iso), 3),
            "shell_voxel_L": round(op_shell_voxel(iso), 3),
        }
        cv = op_closed_voxel(iso)
        row["closed_voxel_L"] = round(cv, 3) if cv is not None else None
        ch = op_convex_hull(iso)
        row["convex_hull_L"] = round(ch, 3) if ch is not None else None
        hp = op_hull_of_parts(mesh, iso)
        row["hull_of_parts_L"] = round(hp, 3) if hp is not None else None
        for a in ALPHAS:
            v = op_alpha(iso, a)
            row[f"alpha_{int(a*100):03d}_L"] = round(v, 3) if v is not None else None
        out.append(row)
        print(f"  {row['subject_id']:8s} {row['label'][:22]:24s} "
              f"hf={row['heightfield_L']:8.2f} hull={row['convex_hull_L'] or -1:8.2f} "
              f"a10={row.get('alpha_010_L') or -1:8.2f}")

    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    json.dump(out, open("results/dataset/volume_operators.json", "w"), indent=1)
    cols = []
    for r in out:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open("results/dataset/volume_operators.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print(f"\n{len(out)} subjects -> results/dataset/volume_operators.{{json,csv}}")


if __name__ == "__main__":
    main()
