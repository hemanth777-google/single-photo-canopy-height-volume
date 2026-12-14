#!/usr/bin/env python3
"""N10 (paper label P10): height and volume from the TRELLIS closed shape, placed and scaled with the photograph.

The generated mesh has neither a real-world size nor a known orientation, so:
  view    the mesh is projected orthographically along 400 directions spread over a hemisphere; for each,
          its outline is compared with the target outline in the photo (both centred, scaled to the same
          area and turned to their principal axes; best of the four axis flips). The direction whose
          outline overlaps best (intersection over union) is taken as the camera axis.
  scale   one factor so that the mesh outline area in that view equals the metric footprint of the target
          on the ground plane (newpipe_geometry N9_footprint_cm2, 1 cm cells, camera height known)
  height  extent of the mesh along the camera axis x scale (cm)
  volume  the mesh turned so the camera axis is vertical, voxelised (128 across), every column filled from
          its lowest to its highest surface voxel, x scale^3 (litres)

Writes results/appl/newpipe/shape.json
Usage: venv/bin/python experiments/newpipe_shape.py
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results" / "appl" / "newpipe"
G = 128


def dirs(n=400):
    """Fibonacci directions on the upper hemisphere (a silhouette does not depend on the sign)."""
    i = np.arange(n) + 0.5
    z = i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z ** 2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)


def normalise(pts2):
    """centre, rotate to principal axes, scale to unit RMS radius; returns transformed points"""
    c = pts2 - pts2.mean(0)
    w, v = np.linalg.eigh(np.cov(c.T))
    c = c @ v[:, ::-1]
    return c / np.sqrt((c ** 2).sum(1).mean())


def raster(pts2, fill=True):
    im = np.zeros((G, G), np.uint8)
    q = np.clip(((pts2 / 3.2) * (G / 2) + G / 2).astype(int), 0, G - 1)
    im[q[:, 1], q[:, 0]] = 1
    im = cv2.dilate(im, np.ones((3, 3), np.uint8))
    if fill:
        im = ndimage.binary_fill_holes(ndimage.binary_closing(im, np.ones((5, 5)))).astype(np.uint8)
    return im.astype(bool)


def mask_outline(tid):
    m = cv2.imread(str(NP / "inputs" / f"{tid}_blob.png"), 0) > 0
    ys, xs = np.nonzero(m)
    sel = np.random.default_rng(0).choice(len(xs), min(len(xs), 60000), replace=False)
    return np.stack([xs[sel], -ys[sel]], 1).astype(float)


def best_view(V, target):
    ref = raster(normalise(target))
    best = (-1, None)
    sub = V[np.random.default_rng(0).choice(len(V), min(len(V), 60000), replace=False)]
    for d in dirs():
        e1 = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        p = normalise(np.stack([sub @ e1, sub @ e2], 1))
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            s = raster(p * [fx, fy])
            iou = (s & ref).sum() / max((s | ref).sum(), 1)
            if iou > best[0]:
                best = (iou, (d, e1, e2))
    return best


def silhouette_area(V, e1, e2):
    """mesh outline area in mesh units^2 (raster of the vertex cloud at fine resolution)"""
    p = np.stack([V @ e1, V @ e2], 1)
    lo, span = p.min(0), np.ptp(p, 0).max()
    n = 512
    q = ((p - lo) / span * (n - 1)).astype(int)
    im = np.zeros((n, n), np.uint8)
    im[q[:, 1], q[:, 0]] = 1
    im = ndimage.binary_fill_holes(ndimage.binary_closing(cv2.dilate(im, np.ones((3, 3), np.uint8)),
                                                          np.ones((5, 5))))
    return float(im.sum()) * (span / (n - 1)) ** 2


def mesh_volume(V, F, d):
    """Solid volume along the camera axis: the mesh is turned so the matched camera axis d is vertical,
    voxelised (128 voxels across), and every vertical column is filled from its lowest to its highest surface
    voxel. For a closed shape seen from above this is its volume; it is the same column rule as the LiDAR
    height-field reference. (A 3D hole fill leaked through diagonal gaps of the voxel shell, and the signed
    mesh volume cancels on TRELLIS's two-layer shells.)"""
    z = d / np.linalg.norm(d)
    x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.99 else np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    m = trimesh.Trimesh(V @ R.T, F, process=True)
    pitch = np.ptp(m.vertices, 0).max() / 128
    vm = m.voxelized(pitch=pitch).matrix
    idx = np.arange(vm.shape[2])[None, None, :]
    first = np.where(vm, idx, 10 ** 6).min(2)
    last = np.where(vm, idx, -1).max(2)
    span = np.where(vm.any(2), last - first + 1, 0)
    return float(span.sum()) * pitch ** 3, bool(m.is_watertight)


def main():
    geo = {r["id"]: r for r in json.load(open(NP / "geometry.json"))}
    rows = []
    for t in json.load(open(NP / "manifest.json")):
        f = NP / "trellis" / f"{t['id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        V, F = z["vertices"].astype(np.float64), z["faces"]
        iou, (d, e1, e2) = best_view(V, mask_outline(t["id"]))
        A_mesh = silhouette_area(V, e1, e2)
        fp = geo[t["id"]]["N9_footprint_cm2"]
        s = np.sqrt(fp / A_mesh)                       # cm per mesh unit
        h = float(np.ptp(V @ d)) * s
        vol, wt = mesh_volume(V, F, d)
        r = {"id": t["id"], "view_iou": round(float(iou), 3), "view_dir": [round(float(x), 3) for x in d],
             "watertight": wt, "scale_cm_per_unit": round(float(s), 3),
             "N10_H_p95_cm": round(h, 2), "N10_vol_L": round(vol * s ** 3 / 1000, 4)}
        rows.append(r)
        print(f"{t['id']:32s} IoU {iou:.2f}  H {h:7.1f} cm  V {r['N10_vol_L']:9.3f} L  watertight {wt}", flush=True)
    json.dump(rows, open(NP / "shape.json", "w"), indent=1)


if __name__ == "__main__":
    main()
