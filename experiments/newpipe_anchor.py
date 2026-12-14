#!/usr/bin/env python3
"""Metric-anchored generative completion (MAGC), 2026-10-17: a NEW step between a single-image 3D generator
and the metric point map.

Problem. A generator (SAM 3D, TRELLIS.2, Hunyuan3D 2.1) completes the hidden side of the target but returns it
in its own unit box (TRELLIS.2, Hunyuan3D) or with a learned, approximate placement (SAM 3D). The metric point
map (P8: MoGe-2, given focal, scaled to camera height) sees only the camera-facing surface. The old P10 joined
them with ONE number, the footprint area.

Method (fixed before any MAGC number was scored):
  1 visible surface  Pv = P8 point-map points inside the SAM 3 target blob (metres, OpenCV camera frame)
  2 initial pose     generators without a camera model: the 6 mesh directions whose orthographic outline best
                     matches the blob outline (rotation-invariant, as P10), each with both signs and 72
                     in-plane angles, rendered with the real perspective camera; scale from the outline area,
                     translation from the blob centroid at the median visible depth; best 4 by outline IoU.
                     SAM 3D: its own predicted placement is the single start.
  3 refine           alternate (40 iterations): rigid ICP (rotation, translation) from Pv to the CAMERA-FACING
                     mesh vertices only (z-buffer on 4 px cells), worst 20 percent of pairs trimmed; then the
                     scale about the mesh centre so the projected outline area equals the blob area.
                     (Amended 2026-10-17 after the training orange: a free-scale ICP on the visible cap alone
                     shrank the sphere to 0.115 L against 0.264 L, because a partial surface does not fix scale
                     and the point map flattens relief. Outline area fixes scale, depth fixes pose.)
  4 choose           the start with the lowest final trimmed RMS distance.
  5 measure          mesh turned so the ground-plane normal (P8 plane, same scale) is vertical, voxelised
                     (pitch = min(1 cm, longest side / 96)); per column: top height above the plane.
                       height  p95 of column top heights (as the mask-pixel p95 of P1 to P8)
                       volume  objects: solid, each column filled between its lowest and highest voxel
                               plants : height field, each column filled from the plane to its top (the
                                        LiDAR reference's quantity)
Rows without anchoring are also written ("raw": generator placement for SAM 3D; footprint-area scale on the
best start for the others), so the effect of step 3 can be measured on its own.

Writes results/appl/newpipe/anchor_<model>.json
Usage: venv/bin/python experiments/newpipe_anchor.py sam3d|hy3d|trellis2 [ids...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from newpipe_shape import dirs, normalise, raster                          # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"
RNG = np.random.default_rng(2026)
N_DIR, N_ANG, N_KEEP, ICP_IT, TRIM = 6, 72, 4, 40, 0.2


def rot_from_axis(d):
    """rotation whose third row is unit d (mesh direction that becomes the camera +z axis)"""
    z = d / np.linalg.norm(d)
    x = np.cross([0, 1.0, 0], z) if abs(z[1]) < 0.99 else np.cross([1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def project(X, K):
    z = np.clip(X[:, 2], 1e-4, None)
    return np.stack([K[0] * X[:, 0] / z + K[2], K[1] * X[:, 1] / z + K[3]], 1)


def sil(uv, shape, step=4):
    h, w = shape[0] // step + 1, shape[1] // step + 1
    q = (uv / step).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    im = np.zeros((h, w), np.uint8)
    im[q[ok, 1], q[ok, 0]] = 1
    im = cv2.morphologyEx(cv2.dilate(im, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return im.astype(bool)


def grid_step(area_px):
    """image cell size so the target spans about 100 cells (outline areas are compared on this grid)"""
    return max(1, int(round(np.sqrt(area_px) / 100)))


def outline_cells(X, K, shape, step):
    """projected outline of points X, counted in cells of `step` px (closing only, no dilation)"""
    h, w = shape[0] // step + 1, shape[1] // step + 1
    q = (project(X, K) / step).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    im = np.zeros((h, w), np.uint8)
    im[q[ok, 1], q[ok, 0]] = 1
    im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return int(im.sum())


def blob_cells(blob, step):
    small = cv2.resize(blob.astype(np.float32), (blob.shape[1] // step + 1, blob.shape[0] // step + 1),
                       interpolation=cv2.INTER_AREA)
    return int((small > 0.5).sum())


def visible(X, K, shape, step=4, tol=0.01):
    """indices of points that are the nearest to the camera in their image cell (+ tol metres)"""
    uv = (project(X, K) / step).astype(int)
    w = shape[1] // step + 1
    key = uv[:, 1] * w + uv[:, 0]
    zmin = {}
    order = np.argsort(X[:, 2])
    for i in order:
        zmin.setdefault(key[i], X[i, 2])
    zm = np.array([zmin[k] for k in key])
    return np.nonzero(X[:, 2] <= zm + tol)[0]


def umeyama(A, B):
    """s, R, t minimising |s R A + t - B|"""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def rigid(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, mb - R @ ma


def icp(V, Pv, K, shape, s, R, t, blob):
    step = grid_step(blob.sum())
    target = blob_cells(blob, step)
    rms = np.inf
    for _ in range(ICP_IT):
        X = (s * (R @ V.T)).T + t
        vis = visible(X, K, shape)
        dist, j = cKDTree(X[vis]).query(Pv)
        keep = dist <= np.quantile(dist, 1 - TRIM)
        dR, dt = rigid(X[vis][j[keep]], Pv[keep])                 # rigid update in camera space
        R, t = dR @ R, dR @ t + dt
        X = (s * (R @ V.T)).T + t
        c = X.mean(0)
        f = np.sqrt(target / max(outline_cells(X, K, shape, step), 1))
        s, t = s * f, c + f * (t - c)                              # scale about the mesh centre
        new = float(np.sqrt((dist[keep] ** 2).mean()))
        if abs(rms - new) < 1e-6:
            break
        rms = new
    X = (s * (R @ V.T)).T + t
    dist, _ = cKDTree(X[visible(X, K, shape)]).query(Pv)
    return s, R, t, float(np.sqrt((np.sort(dist)[: int(len(dist) * (1 - TRIM))] ** 2).mean()))


def starts(V, blob, Pv, K):
    """generator in its own box: outline search for the initial similarity transforms"""
    ys, xs = np.nonzero(blob)
    target = normalise(np.stack([xs, -ys], 1).astype(float)[RNG.choice(len(xs), min(len(xs), 40000), replace=False)])
    ref = raster(target)
    cand = []
    for d in dirs():
        e1 = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        p = normalise(np.stack([V @ e1, V @ np.cross(d, e1)], 1))
        best = max(((raster(p * [fx, fy]) & ref).sum() / max((raster(p * [fx, fy]) | ref).sum(), 1))
                   for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)))
        cand.append((best, d))
    cand.sort(key=lambda c: -c[0])
    zmed = float(np.median(Pv[:, 2]))
    area_px = blob.sum()
    cy, cx = ys.mean(), xs.mean()
    ray = np.array([(cx - K[2]) / K[0], (cy - K[3]) / K[1], 1.0])
    small = cv2.resize(blob.astype(np.uint8), (blob.shape[1] // 4 + 1, blob.shape[0] // 4 + 1),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    out = []
    Vc = V - V.mean(0)
    for _, d in cand[:N_DIR]:
        for sgn in (1, -1):
            R0 = rot_from_axis(sgn * d)
            for a in np.linspace(0, 2 * np.pi, N_ANG, endpoint=False):
                R = rz(a) @ R0
                X = (R @ Vc.T).T
                # scale so the projected outline area equals the blob area at the median visible depth
                uv = X[:, :2] * K[0] / zmed
                a_unit = sil(uv - uv.min(0) + 8, (int(np.ptp(uv[:, 1])) + 16, int(np.ptp(uv[:, 0])) + 16)).sum() * 16
                s = np.sqrt(area_px / max(a_unit, 1))
                t = ray * zmed - s * np.array([0, 0, X[:, 2].min()])        # front surface at the visible depth
                t = t * (zmed / t[2]) if t[2] > 0 else t
                S = sil(project(s * X + t, K), blob.shape)
                iou = (S & small[: S.shape[0], : S.shape[1]]).sum() / max((S | small[: S.shape[0], : S.shape[1]]).sum(), 1)
                out.append((iou, s, R, t - s * (R @ V.mean(0))))
    out.sort(key=lambda o: -o[0])
    return out[:N_KEEP]


def measure(X, n, d, kind):
    """height and volume above the ground plane n.x + d = 0 (n towards the camera)"""
    e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    Rg = np.stack([e1, np.cross(n, e1), n])
    return Rg, d


def voxel_measure(mesh_g, kind):
    """mesh in ground frame (z = height above plane, metres)"""
    ext = np.ptp(mesh_g.vertices, 0).max()
    pitch = min(0.01, ext / 96)
    vg = mesh_g.voxelized(pitch=pitch)
    M = vg.matrix
    z0 = vg.transform[2, 3]                                          # height of voxel index 0 (centre)
    idx = np.arange(M.shape[2])[None, None, :]
    occ = M.any(2)
    top_i = np.where(M, idx, -1).max(2)
    low_i = np.where(M, idx, 10 ** 6).min(2)
    top_h = np.clip(z0 + top_i * pitch + pitch / 2, 0, None)
    low_h = np.clip(z0 + low_i * pitch - pitch / 2, 0, None)
    tops = top_h[occ]
    H95 = float(np.percentile(tops, 95)) if occ.any() else 0.0
    if kind == "object":
        vol = float((top_h - low_h)[occ].sum()) * pitch ** 2
    else:
        vol = float(tops.sum()) * pitch ** 2
    return {"H_p95_cm": round(H95 * 100, 2), "H_max_cm": round(float(tops.max()) * 100, 2) if occ.any() else 0.0,
            "vol_L": round(vol * 1000, 4), "pitch_cm": round(pitch * 100, 3)}


def to_ground(X, F, n, d):
    e1 = np.cross(n, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    Rg = np.stack([e1, np.cross(n, e1), n])
    G = X @ Rg.T
    G[:, 2] += d                                                     # z = n.x + d = height above the plane
    return trimesh.Trimesh(G, F, process=True)


def main(model, only=None, shard=None):
    geo = {r["id"]: r for r in json.load(open(NP / "geometry_mogek_sam3.json"))}
    man = json.load(open(NP / "manifest.json"))
    rows = []
    for t in man:
        tid = t["id"]
        f = NP / model / f"{tid}.npz"
        if not f.exists() or (only and tid not in only):
            continue
        if shard and man.index(t) % shard[1] != shard[0]:
            continue
        z = np.load(f)
        g = geo[tid]
        pm = np.load(NP / "pm_mogek" / f"{tid}.npz")
        s_pm = t["H_nom_m"] / g["H_est_m"]
        hgt, wid = pm["valid"].shape
        K = np.array([pm["intrinsics"][0, 0] * wid, pm["intrinsics"][1, 1] * hgt,
                      pm["intrinsics"][0, 2] * wid, pm["intrinsics"][1, 2] * hgt])
        blob = (cv2.imread(str(NP / "inputs" / f"{tid}_blob_sam3.png"), 0) > 0) & pm["valid"]
        Pv = pm["points"][blob] * s_pm
        Pv = Pv[RNG.choice(len(Pv), min(len(Pv), 20000), replace=False)]
        n = np.array(g["plane_n"])
        d = g["plane_d_m"] * s_pm
        if model == "sam3d":
            V, F = z["mesh_v_local"].astype(np.float64), z["mesh_f"]
            Xraw = z["mesh_v_cam"].astype(np.float64)
            s0, R0, t0 = umeyama(V, Xraw)                            # the model's own placement as a similarity
            st = [(np.nan, s0, R0, t0)]
        else:
            V, F = z["vertices"].astype(np.float64), z["faces"]
            V = V - V.mean(0)
            st = starts(V, blob, Pv, K)
            s0, R0, t0 = st[0][1], st[0][2], st[0][3]
            Xraw = (s0 * (R0 @ V.T)).T + t0
        sub = V[RNG.choice(len(V), min(len(V), 30000), replace=False)]
        best = None
        for iou0, s, R, tt in st:
            s1, R1, t1, rms = icp(sub, Pv, K, (hgt, wid), s, R, tt, blob)
            if best is None or rms < best[3]:
                best = (s1, R1, t1, rms, iou0)
        s1, R1, t1, rms, iou0 = best
        Xa = (s1 * (R1 @ V.T)).T + t1
        r = {"id": tid, "kind": t["kind"], "rms_cm": round(rms * 100, 2),
             "start_iou": None if np.isnan(iou0) else round(float(iou0), 3)}
        for tag, X in (("raw", Xraw), ("magc", Xa)):
            m = voxel_measure(to_ground(X, F, n, d), t["kind"])
            r.update({f"{tag}_{k}": v for k, v in m.items()})
        rows.append(r)
        print(f"{tid:32s} rms {r['rms_cm']:5.2f} cm  raw H {r['raw_H_p95_cm']:6.1f} V {r['raw_vol_L']:8.3f}  "
              f"MAGC H {r['magc_H_p95_cm']:6.1f} V {r['magc_vol_L']:8.3f}", flush=True)
    if shard:
        json.dump(rows, open(NP / f"anchor_{model}.part{shard[0]}.json", "w"), indent=1)
    elif not only:
        json.dump(rows, open(NP / f"anchor_{model}.json", "w"), indent=1)
    return rows


def merge(model, n):
    """join the shard files in manifest order (newpipe_anchor.py <model> --merge n)"""
    order = [t["id"] for t in json.load(open(NP / "manifest.json"))]
    rows = [r for k in range(n) for r in json.load(open(NP / f"anchor_{model}.part{k}.json"))]
    rows.sort(key=lambda r: order.index(r["id"]))
    json.dump(rows, open(NP / f"anchor_{model}.json", "w"), indent=1)
    for k in range(n):
        (NP / f"anchor_{model}.part{k}.json").unlink()
    print("merged", len(rows))


if __name__ == "__main__":
    if "--shard" in sys.argv:                                     # newpipe_anchor.py <model> --shard k n
        i = sys.argv.index("--shard")
        main(sys.argv[1], shard=(int(sys.argv[i + 1]), int(sys.argv[i + 2])))
    elif "--merge" in sys.argv:
        merge(sys.argv[1], int(sys.argv[sys.argv.index("--merge") + 1]))
    else:
        main(sys.argv[1], set(sys.argv[2:]) or None)
