#!/usr/bin/env python3
"""New pipelines N8 and N9 (paper labels P8, P9): MoGe-2 metric point map + ground plane from the photo.

Stages (2026-10-11):
  mask      the SAME mask as P1 to P7 (newpipe_manifest.py)
  geometry  MoGe-2 point map (newpipe_gpu_moge.py): a metric 3D point per pixel, camera intrinsics
            estimated by the network, no focal length or camera height given
  ground    robust plane (RANSAC, then least squares on the inliers) fitted to the valid points
            OUTSIDE the mask, normal within 35 degrees of the optical axis; the distance from the
            camera to that plane is the camera height read from the photo, its normal gives the tilt
  height    signed distance of every mask point above the plane
  N8        everything in MoGe-2's own metric scale (camera height measured, not assumed)
  N9        the point map rescaled so the camera-to-plane distance equals the nominal camera height
            (the same information P1 to P7 are given)
  operator  objects: the object grid rule of ko7_heights.measure (1 cm cells, tallest point per cell,
            closing + hole fill, volume = sum of cell heights), heights p95 / max of the mask
            plants: matched_operator_volume.matched_volume (45 cm crop, 2 cm floor, 1 cm grid,
            central blob) and known_object_validation.dims for height (p95 within 45 cm)
            Ground coordinates come from the point map itself, not from an assumed pinhole.

Writes results/appl/newpipe/geometry.json (raw litres and centimetres; calibration happens in newpipe_score.py)
Usage: venv/bin/python experiments/newpipe_geometry.py [backbone key] [mask tag]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from known_object_validation import CROP_CM, dims                        # noqa: E402
from matched_operator_volume import matched_volume                       # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"
CELL = 0.01
RNG = np.random.default_rng(2026)
# optional backbone key (newpipe_gpu_backbones.py): read pm_<key>/, write geometry_<key>.json, no blob images
PM = sys.argv[1] if len(sys.argv) > 1 else None
# optional mask tag (2026-10-17): read <id>_mask_<tag>.png (e.g. sam3 = newpipe_gpu_sam3.py), write geometry_<key>_<tag>.json
MASK = sys.argv[2] if len(sys.argv) > 2 else None


def fit_plane(P, thr, iters=400, max_tilt_deg=35.0):
    """RANSAC plane n.x + d = 0 with |n_z| >= cos(max_tilt); returns unit n pointing at the camera, d, inliers."""
    best, cos_lim = None, np.cos(np.radians(max_tilt_deg))
    m = len(P)
    for _ in range(iters):
        a, b, c = P[RNG.choice(m, 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if abs(n[2]) < cos_lim:
            continue
        d = -n @ a
        inl = np.abs(P @ n + d) < thr
        if best is None or inl.sum() > best[2].sum():
            best = (n, d, inl)
    n, d, inl = best
    Q = P[inl]
    c0 = Q.mean(0)
    n = np.linalg.svd(Q - c0, full_matrices=False)[2][-1]                  # least-squares refit on the inliers
    d = -n @ c0
    if d < 0:                                          # camera (origin) on the positive side
        n, d = -n, -d
    return n, float(d), inl


def plane_basis(n):
    e1 = np.cross(n, [0.0, 1.0, 0.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(n, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def object_measure(h, X, Y, mask):
    """ko7_heights.measure with ground coordinates taken from the point map."""
    hv = h[mask]
    H95 = float(np.percentile(hv, 95))
    x, y, hh = X[mask], Y[mask], hv
    # stray mask pixels at grazing depth can sit metres away; keep points within 6 robust spreads of the median
    keep = np.ones(len(x), bool)
    for c in (x, y):
        q1, q2, q3 = np.percentile(c, [25, 50, 75])
        keep &= np.abs(c - q2) < 6 * max(q3 - q1, 0.01)
    x, y, hh = x[keep], y[keep], hh[keep]
    assert (np.ptp(x) / CELL) * (np.ptp(y) / CELL) < 4e6, "grid too large"
    ix, iy = ((x - x.min()) / CELL).astype(int), ((y - y.min()) / CELL).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    top = np.full(nx * ny, -np.inf)
    np.maximum.at(top, ix * ny + iy, hh)
    top = top.reshape(nx, ny)
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(np.isfinite(top), np.ones((3, 3))))
    t = np.where(np.isfinite(top), top, np.nan)
    fill = ndimage.generic_filter(t, np.nanmean, size=3, mode="constant", cval=np.nan)
    t = np.clip(np.nan_to_num(np.where(np.isfinite(t), t, fill), nan=0.0), 0, None) * occ
    return {"H_p95_cm": round(H95 * 100, 2), "H_max_cm": round(float(hv.max()) * 100, 2),
            "vol_L": round(float(t.sum()) * CELL ** 2 * 1000, 4)}


def run(t):
    z = np.load(NP / (f"pm_{PM}" if PM else "moge") / f"{t['id']}.npz")
    P, valid = z["points"].astype(np.float64), z["valid"]
    mask = cv2.imread(str(NP / "inputs" / (f"{t['id']}_mask_{MASK}.png" if MASK else f"{t['id']}_mask.png")), 0) > 0
    hgt, wid = mask.shape
    assert P.shape[:2] == mask.shape
    mask &= valid
    gpts = P[valid & ~ndimage.binary_dilation(mask, iterations=15)]
    sub = gpts[RNG.choice(len(gpts), min(40000, len(gpts)), replace=False)]
    n, d, inl = fit_plane(sub, thr=0.01 * float(np.median(sub[:, 2])))
    H_est = d                                          # distance from the camera to the ground plane
    tilt = float(np.degrees(np.arccos(abs(n[2]))))
    out = {"id": t["id"], "H_est_m": round(H_est, 4), "tilt_deg": round(tilt, 2),
           "ground_inlier_frac": round(float(inl.mean()), 3), "fx_moge_px": round(float(z["intrinsics"][0, 0] * wid), 1)}
    e1, e2 = plane_basis(n)
    for pid, s in (("N8", 1.0), ("N9", t["H_nom_m"] / H_est)):
        Q = P * s
        h = np.clip(Q @ n + d * s, 0, None)            # height above the plane
        h[~valid] = 0
        X, Y = Q @ e1, Q @ e2
        if t["kind"] == "object":
            r = object_measure(h, X, Y, mask)
        else:
            # matched operator + dims need a depth map and a focal length: use the point map's own depth and
            # MoGe-2's focal length, so the ground coordinates are the network's, not an assumed pinhole
            dc = np.where(valid, Q[..., 2], np.nan).astype(np.float32)
            fx = float(z["intrinsics"][0, 0] * wid)
            hm = np.where(mask, h, 0).astype(np.float32)
            vol, info = matched_volume(hm, dc, mask, fx, fx)
            dm = dims(hm, dc, mask, fx, crop_cm=CROP_CM)
            r = {"H_p95_cm": dm.get("H_p95_cm"), "H_max_cm": dm.get("H_max_cm"), "vol_L": round(vol, 4)}
        out.update({f"{pid}_{k}": v for k, v in r.items()})
        if pid == "N9" and (not PM or MASK):
            blob = target_blob(t, h, X, Y, mask, Q, n, d * s)
            cv2.imwrite(str(NP / "inputs" / (f"{t['id']}_blob_{MASK}.png" if MASK else f"{t['id']}_blob.png")),
                        blob.astype(np.uint8) * 255)
            out["N9_footprint_cm2"] = footprint_cm2(X[blob], Y[blob])
            out["blob_px"] = int(blob.sum())
    out["plane_n"], out["plane_d_m"] = [round(float(v), 6) for v in n], round(d, 5)
    return out


def footprint_cm2(x, y):
    """occupied 1 cm ground cells after closing and hole filling (the object grid rule)"""
    keep = np.ones(len(x), bool)
    for c in (x, y):
        q1, q2, q3 = np.percentile(c, [25, 50, 75])
        keep &= np.abs(c - q2) < 6 * max(q3 - q1, 0.01)
    x, y = x[keep], y[keep]
    ix, iy = ((x - x.min()) / CELL).astype(int), ((y - y.min()) / CELL).astype(int)
    occ = np.zeros((ix.max() + 1, iy.max() + 1), bool)
    occ[ix, iy] = True
    return int(ndimage.binary_fill_holes(ndimage.binary_closing(occ, np.ones((3, 3)))).sum())


def target_blob(t, h, X, Y, mask, Q, n, d):
    """Pixels of the one target that the shape generator is shown. Objects: the verified mask. Plants: the
    matched-operator selection in image space (mask, above 2 cm, within 45 cm of the ground point below the
    optical axis), then the connected blob nearest the image centre."""
    if t["kind"] == "object":
        return mask.copy()
    hgt, wid = mask.shape
    g0 = -n * d                                        # ground point below the camera along the plane normal
    axis = Q[hgt // 2, wid // 2]
    foot = axis - n * (axis @ n + d)                   # ground point below the optical axis
    e1, e2 = plane_basis(n)
    r2 = (X - foot @ e1) ** 2 + (Y - foot @ e2) ** 2
    sel = mask & (h > 0.02) & (r2 < 0.45 ** 2)
    lab, k = ndimage.label(ndimage.binary_closing(sel, np.ones((15, 15))))
    if k == 0:
        return sel
    yy, xx = np.nonzero(lab)
    dist = np.hypot(yy - hgt / 2, xx - wid / 2)
    sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
    best = max(range(1, k + 1), key=lambda i: sizes[i - 1] / (1.0 + np.min(dist[lab[yy, xx] == i]) / 50.0))
    return (lab == best) & sel


def main():
    man = json.load(open(NP / "manifest.json"))
    rows = []
    for t in man:
        r = run(t)
        r.update({k: t[k] for k in ("kind", "name", "split", "H_nom_m")})
        rows.append(r)
        print(f"{t['id']:32s} fp {r.get('N9_footprint_cm2', 0):6d} cm2  H_est {r['H_est_m']:.3f} m (nominal {t['H_nom_m']:.2f})  tilt {r['tilt_deg']:5.1f}  "
              f"N8 {r['N8_vol_L']:8.3f} L {r['N8_H_p95_cm']} cm   N9 {r['N9_vol_L']:8.3f} L {r['N9_H_p95_cm']} cm",
              flush=True)
    json.dump(rows, open(NP / (f"geometry_{PM}{'_' + MASK if MASK else ''}.json" if PM else "geometry.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
