#!/usr/bin/env python3
"""R2: fit the support surface as a real plane instead of a single number.

WHY, WITH THE MEASUREMENT THAT MOTIVATES IT
-------------------------------------------
experiments/box_sigma_check.py put a box of known height on a flat board. On the
box top face the reconstruction is excellent: median height 21.76 cm against a
true 20.9 cm, spread 0.22 cm. On the board beside it, where the true height is
zero everywhere, the height field reads 6.15 cm. So the model's LOCAL geometry is
fine and the SUPPORT SURFACE is what is misplaced.

experiments-scratch profiling of that board showed why. For the large box the far
background carries a ramp of +42.4 cm across the image width, and removing a
single plane drops the background spread from 14.4 cm to 3.7 cm. That is camera
tilt, and `canopy_volume.anchor_and_measure` cannot represent it, because it sets
one scalar:

    height = clip(H - depth * (H / median(depth[~mask])), 0, inf)

A scalar reference is only correct if the optical axis is exactly perpendicular to
the ground. Handheld capture is never that.

THE RIGHT MODEL
---------------
For a plane n . P = d in camera coordinates, with P = Z (x, y, 1) and
x = (u - cx)/fx, y = (v - cy)/fy,

    Z (n_x x + n_y y + n_z) = d      =>      1/Z = (n_x x + n_y y + n_z)/d

so INVERSE DEPTH IS EXACTLY LINEAR in the normalised image coordinates. Fitting a
plane is therefore a linear least-squares problem on 1/Z, not a curved fit on Z,
and it needs no back-projection and no prior scale.

The fit is made robust with iteratively reweighted least squares and a Tukey
biweight, because the background contains the plant, its neighbours and whatever
else is in frame. Scale is then set exactly as before, by requiring the fitted
plane to sit at the rig height H on the optical axis, so this is a strict
generalisation: with a perfectly fronto-parallel camera it reduces to the scalar
anchor.

NOT FIXED HERE. The small box shows a bowl, not a ramp: near the object the board
reads +6 to +8 cm and far away it reads -3 to -11 cm, and a plane removes almost
none of it (spread 9.29 -> 8.75 cm). That subject is the one flagged
"UNCALIBRATED lens 2.22 mm" in known_object_validation. Field curvature of that
kind is a lens-calibration problem, not a plane-fitting problem, and it needs real
intrinsics.
"""
from __future__ import annotations

import numpy as np

TUKEY_C = 4.685          # standard 95% efficiency constant for the biweight
MIN_BG_FRAC = 0.02


def fit_inverse_depth_plane(depth, bg, fx, fy, cx=None, cy=None, iters=12):
    """Robust plane through the background, returned as per-pixel reference depth.

    Returns (Z_ref, info). Z_ref has the same shape as depth and is the depth the
    support surface would have at every pixel.
    """
    h, w = depth.shape
    cx = w / 2.0 if cx is None else cx
    cy = h / 2.0 if cy is None else cy
    if bg.sum() < MIN_BG_FRAC * depth.size:
        raise ValueError(f"only {int(bg.sum())} background pixels for the plane fit")

    v, u = np.mgrid[0:h, 0:w]
    x = (u - cx) / fx
    y = (v - cy) / fy

    ok = bg & np.isfinite(depth) & (depth > 1e-6)
    xb, yb, qb = x[ok].astype(np.float64), y[ok].astype(np.float64), 1.0 / depth[ok]
    A = np.stack([xb, yb, np.ones_like(xb)], 1)

    coef, *_ = np.linalg.lstsq(A, qb, rcond=None)
    for _ in range(iters):
        r = qb - A @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        t = r / (TUKEY_C * s)
        wgt = np.where(np.abs(t) < 1, (1 - t ** 2) ** 2, 0.0)
        if wgt.sum() < 50:
            break
        Aw = A * wgt[:, None]
        new, *_ = np.linalg.lstsq(Aw.T @ A, Aw.T @ qb, rcond=None)
        if np.allclose(new, coef, rtol=1e-9, atol=1e-12):
            coef = new
            break
        coef = new

    q_ref = coef[0] * x + coef[1] * y + coef[2]
    if not np.all(np.isfinite(q_ref)) or np.any(q_ref <= 0):
        q_ref = np.clip(q_ref, 1e-6, None)
    Z_ref = 1.0 / q_ref

    r = qb - A @ coef
    inl = float(np.mean(np.abs(r) < 2.5 * (1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12)))
    # how much tilt the plane carries, expressed as the depth change across the frame
    z00 = 1.0 / max(coef[2], 1e-9)
    info = {"coef": coef.tolist(), "inlier_frac": round(inl, 3),
            "axis_depth_m": round(float(z00), 4),
            "tilt_cm_across_width": round(float((Z_ref[h // 2, -1] - Z_ref[h // 2, 0]) * 100), 2),
            "tilt_cm_across_height": round(float((Z_ref[-1, w // 2] - Z_ref[0, w // 2]) * 100), 2)}
    return Z_ref.astype(np.float32), info


def anchor_plane(depth, mask, H, fx, fy, cx=None, cy=None):
    """Plane-anchored height field. Drop-in replacement for the scalar anchor.

    Returns (height_map, depth_scaled, info). Scale is set so the fitted plane sits
    at H on the optical axis, so with a fronto-parallel camera this is identical to
    canopy_volume.anchor_and_measure.
    """
    Z_ref, info = fit_inverse_depth_plane(depth, ~mask, fx, fy, cx, cy)
    k = H / info["axis_depth_m"]
    dc = depth * k
    ref_c = Z_ref * k
    hm = np.clip(ref_c - dc, 0.0, None).astype(np.float32)
    hm[mask == False] = 0.0                       # noqa: E712  (mask may be a view)
    info["scale"] = round(float(k), 4)
    return hm, dc, info
