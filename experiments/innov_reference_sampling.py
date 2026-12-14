#!/usr/bin/env python3
"""Is the LiDAR reference footprint a vertex-sampling artefact? (2026-10-18, innovation step 1)

The reference (src/mesh_plant_volume.plant_heightfield) marks a 1 cm cell as plant only if a mesh VERTEX falls in
it; the image side fills every cell (hundreds of pixels per cell). This script rebuilds each reference blob twice
with the SAME rules (45 cm crop around the camera focus, 2 cm floor, 1 cm grid, tallest point per cell, central
blob after one 3x3 closing):
  vertex   exactly the frozen reference (must reproduce plant_L)
  surface  the same, but from points sampled densely on the mesh TRIANGLES (every ~2 mm), i.e. the surface the
           scanner actually reconstructed
and reports the coverage = vertex cells / surface cells per scan.
Writes results/appl/innov/reference_sampling.json
"""
import json, os, sys
from pathlib import Path
import numpy as np, trimesh
from scipy import ndimage
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import mesh_plant_volume as mpv
import newdata_reference as ndr

M3_TO_L = 1000.0


def blob(xz, h, centre, cell=mpv.CELL_M, region=None):
    """region = (lo, nx, nz, mask) of a previous blob: keep only samples in its filled, closed cells"""
    near = (np.linalg.norm(xz - centre, axis=1) < mpv.CROP_R) & (h > mpv.MIN_H)
    p, ph = xz[near], h[near]
    if region is not None:
        lo, nx, nz, rm = region
        ix = ((p[:, 0] - lo[0]) / cell).astype(int); iz = ((p[:, 1] - lo[1]) / cell).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz)
        ok[ok] = rm[ix[ok], iz[ok]]
        p, ph = p[ok], ph[ok]
    else:
        lo = p.min(axis=0)
        nx, nz = (np.ceil((p.max(axis=0) - lo) / cell).astype(int) + 1)
    ix = np.clip(((p[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 1] - lo[1]) / cell).astype(int), 0, nz - 1)
    top = np.full(nx * nz, -np.inf); np.maximum.at(top, ix * nz + iz, ph); top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    lab, n = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
    cx = int(np.clip((centre[0] - lo[0]) / cell, 0, nx - 1)); cz = int(np.clip((centre[1] - lo[1]) / cell, 0, nz - 1))
    keep = int(lab[cx, cz]) or 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1))))
    plant = occ & (lab == keep)
    if region is not None:                     # same plant as the reference: no new blob selection
        plant = occ
    hs = np.clip(top[plant], 0, None)
    reg = (lo, nx, nz, ndimage.binary_fill_holes(ndimage.binary_closing(plant, np.ones((3, 3)))))
    return {"L": float(hs.sum() * cell * cell) * M3_TO_L, "fp_cm2": float(plant.sum()), "mean_h_cm": float(hs.mean() * 100),
            "region": reg}


def main():
    """every scanned target of results/dataset/inventory.json (the scan list of volume_operators.py, which built the
    S2/S4 references; S5 used newdata_reference.py with the same rules); checked against full_metrics reference_L"""
    inv = json.load(open(ROOT / "results/dataset/inventory.json"))
    FM = {r["subject_id"]: r for r in json.load(open(ROOT / "results/appl/full_metrics.json"))["per_image"]}
    mpv.CROP_R = ndr.CROP_FROZEN
    rows = []
    for s in inv:
        sid = s["subject_id"]
        if not s.get("scan_dir") or not s.get("mesh") or sid not in FM or not FM[sid].get("reference_L"):
            continue
        d = Path(s["scan_dir"])
        obj = d / "export_refined.obj"
        obj = obj if obj.exists() else d / "export.obj"
        mesh = trimesh.load(obj, force="mesh")
        v = np.asarray(mesh.vertices)
        y0, _, _ = mpv.ground_offset(v)
        focus, _ = mpv.camera_focus_point(d, y0)
        centre = focus[[0, 2]] if focus is not None else v[:, [0, 2]][(v[:, 1] - y0) > mpv.MIN_H].mean(0)
        a = blob(v[:, [0, 2]], v[:, 1] - y0, centre)
        n_pts = int(min(8e6, mesh.area / (0.002 ** 2)))
        pts, _ = trimesh.sample.sample_surface(mesh, n_pts, seed=2026)
        c = blob(pts[:, [0, 2]], pts[:, 1] - y0, centre, region=a["region"])   # dense samples, reference's plant
        ref = FM[sid]["reference_L"]
        r = {"subject_id": sid, "ref_L": ref, "vertex_L": a["L"], "vertex_fp": a["fp_cm2"], "vertex_h": a["mean_h_cm"],
             "dense_L": c["L"], "dense_fp": c["fp_cm2"], "dense_h": c["mean_h_cm"],
             "coverage": a["fp_cm2"] / c["fp_cm2"], "reproduces_ref": abs(a["L"] - ref) < 0.01 * max(ref, 1)}
        rows.append(r)
        print(f"{sid:8s} ref {ref:8.2f}  vertex {a['L']:8.2f} {'ok' if r['reproduces_ref'] else 'DIFF'}  dense {c['L']:8.2f} L"
              f"  fp {a['fp_cm2']:6.0f} -> {c['fp_cm2']:6.0f}  coverage {r['coverage']:.2f}", flush=True)
    json.dump(rows, open(ROOT / "results/appl/innov/reference_sampling.json", "w"), indent=1)
    c = np.array([r["coverage"] for r in rows if r["reproduces_ref"]])
    print(f"reproduced {sum(r['reproduces_ref'] for r in rows)} of {len(rows)}; coverage median {np.median(c):.2f} "
          f"range {c.min():.2f}-{c.max():.2f}")


if __name__ == "__main__":
    main()
