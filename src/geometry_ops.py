#!/usr/bin/env python3
"""Ground anchoring and volume operators, separated from the depth model.

This is the stage the 2026-08-29 two-pipeline comparison held fixed, which is
part of why that comparison was uninformative. Different geometry models need
DIFFERENT anchors, and pretending otherwise is what makes a relative-depth model
look bad for the wrong reason.

-------------------------------------------------------------------------------
THE SCALE PROBLEM FOR RELATIVE DEPTH, STATED HONESTLY
-------------------------------------------------------------------------------
A relative model returns disparity up to an unknown affine transform:

    disp = a / z + b,   a and b unknown

The rig gives one constraint: the ground sits at a known height H. But for a
ground plane that is FRONTO-PARALLEL to a top-down camera, z = H everywhere on
the ground, so that constraint reads

    median(disp over ground) = a / H + b

which is ONE equation in TWO unknowns. **A single fronto-parallel ground plane
cannot determine metric scale from relative depth.** That is a property of the
problem, not a defect of any particular model, and it is worth stating in the
paper rather than hiding behind a scale-only hack.

Two legitimate resolutions are implemented, and they are reported separately:

  scale-only (`anchor_disparity_scale`)
      Assume b = 0, i.e. the model's disparity really is inverse depth up to
      scale. One constraint, one unknown, solved. The assumption is testable and
      usually false to some degree; the size of that error is a RESULT.

  planarity-constrained affine (`anchor_disparity_affine`)
      Add the second constraint from physics rather than from an assumption
      about the model: the ground is FLAT, so whatever (a, b) is correct must
      back-project the ground ring onto a plane. A wrong (a, b) bends it. We fit
      b by minimising the ground's out-of-plane residual subject to the rig
      constraint, then a follows.
      ⚠️ Degenerate exactly when the ground is fronto-parallel, because then
      every (a, b) satisfying the rig constraint yields a plane. The fit reports
      its own conditioning and falls back to scale-only when the tilt signal is
      too small to identify b. That fallback is counted and reported, never
      silent.

-------------------------------------------------------------------------------
VOLUME OPERATORS
-------------------------------------------------------------------------------
`heightfield` reproduces the frozen operator exactly (integrate canopy height
above the local ground over the mask, with a perspective-correct per-pixel
footprint). The depth-free operators live here too so that a pipeline which uses
no geometry at all is expressed in the same vocabulary as one that does, and can
be dropped into the same harness.
"""
from __future__ import annotations

import numpy as np

from support_surface_anchor import select_support, _fit_plane

# Below this ground tilt the affine fit cannot identify the shift term; see the
# degeneracy note above. 1.5 deg over a typical ring is a sub-centimetre depth
# ramp, comfortably inside the ~5 cm depth noise floor measured in the field.
MIN_TILT_DEG_FOR_AFFINE = 1.5


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _pixel_grid(shape):
    h, w = shape
    v, u = np.mgrid[0:h, 0:w]
    return u.astype(np.float32), v.astype(np.float32)


def _integrate(height_map, mask, depth_c, fx, fy):
    """Height field -> volume, perspective-correct footprint. The frozen rule."""
    footprint = (depth_c / fx) * (depth_c / fy)
    return float(np.sum(height_map[mask] * footprint[mask])) * 1e6  # cm^3


def _backproject_ground(depth, sup, fx, fy):
    """3D points of the support pixels in camera frame (metres)."""
    u, v = _pixel_grid(depth.shape)
    cx, cy = depth.shape[1] / 2.0, depth.shape[0] / 2.0
    z = depth[sup]
    x = (u[sup] - cx) * z / fx
    y = (v[sup] - cy) * z / fy
    return np.stack([x, y, z], 1)


def _plane_residual(pts):
    """RMS out-of-plane distance of a point set, in metres."""
    if len(pts) < 20:
        return np.inf
    c = pts.mean(0)
    q = pts - c
    # smallest singular direction is the plane normal
    n = np.linalg.svd(q, full_matrices=False)[2][-1]
    return float(np.sqrt(np.mean((q @ n) ** 2)))


def ground_tilt_deg(depth, sup, fx, fy):
    """Tilt of the fitted ground plane away from fronto-parallel, in degrees."""
    pts = _backproject_ground(depth, sup, fx, fy)
    if len(pts) < 20:
        return 0.0
    q = pts - pts.mean(0)
    n = np.linalg.svd(q, full_matrices=False)[2][-1]
    n = n / (np.linalg.norm(n) + 1e-12)
    return float(np.degrees(np.arccos(min(1.0, abs(n[2])))))


# ---------------------------------------------------------------------------
# anchors for RELATIVE (disparity) models
# ---------------------------------------------------------------------------

def _volume_from_depth(depth_c, mask, sup, H, fx, fy):
    """Shared tail: fit the local ground plane, integrate height above it."""
    ref_c = _fit_plane(depth_c, sup)
    height_map = np.clip(ref_c - depth_c, 0.0, None).astype(np.float32)
    height_map[~mask] = 0.0
    spread_cm = float(np.percentile(np.abs(depth_c[sup] - ref_c[sup]), 90)) * 100
    vol = _integrate(height_map, mask, depth_c, fx, fy)
    canopy_h = height_map[mask]
    return {
        "support_pixels": int(sup.sum()),
        "support_spread_cm_p90": round(spread_cm, 2),
        "canopy_height_mean_cm": round(float(canopy_h.mean()) * 100, 2)
        if canopy_h.size else 0.0,
        "volume_cm3": round(vol, 1),
    }, height_map


def anchor_disparity_scale(disp, mask, H, fx, fy):
    """b = 0: treat disparity as inverse depth up to scale, anchor ground to H."""
    sup, _info = select_support(disp, mask)
    d0 = float(np.median(disp[sup]))
    if not np.isfinite(d0) or d0 <= 0:
        raise ValueError(f"non-positive median ground disparity {d0}")
    a = d0 * H                                  # z = a / disp  =>  z(ground) = H
    depth_c = a / np.clip(disp, 1e-6, None)
    res, hm = _volume_from_depth(depth_c.astype(np.float32), mask, sup, H, fx, fy)
    res.update(anchor="disparity_scale", shift_b=0.0, scale_a=round(a, 5),
               affine_degenerate=None)
    return res, hm, depth_c


def anchor_disparity_affine(disp, mask, H, fx, fy, n_grid=41):
    """Planarity-constrained affine fit of (a, b) in disp = a/z + b.

    The rig fixes a = (median_ground_disp - b) * H for any candidate b, so the
    search is one-dimensional in b. We sweep b, back-project the ground ring for
    each candidate, and keep the b whose ground is FLATTEST.
    """
    sup, _info = select_support(disp, mask)
    d0 = float(np.median(disp[sup]))
    if not np.isfinite(d0) or d0 <= 0:
        raise ValueError(f"non-positive median ground disparity {d0}")

    # b must leave the ground disparity positive; sweep well inside that bound
    lo, hi = -abs(d0) * 2.0, d0 * 0.95
    best = None
    curve = []
    for b in np.linspace(lo, hi, n_grid):
        a = (d0 - b) * H
        if a <= 0:
            continue
        z = a / np.clip(disp - b, 1e-6, None)
        if not np.isfinite(z[sup]).all():
            continue
        r = _plane_residual(_backproject_ground(z, sup, fx, fy))
        curve.append((float(b), r))
        if best is None or r < best[1]:
            best = (float(b), r, a, z)

    if best is None:
        return anchor_disparity_scale(disp, mask, H, fx, fy)

    # Identifiability: if the ground is near fronto-parallel the residual curve is
    # flat and b is not determined. Measure that directly instead of trusting it.
    res_vals = np.array([c[1] for c in curve], float)
    finite = res_vals[np.isfinite(res_vals)]
    contrast = float((finite.max() - finite.min()) / (finite.min() + 1e-9)) if finite.size else 0.0
    tilt = ground_tilt_deg(best[3], sup, fx, fy)
    degenerate = tilt < MIN_TILT_DEG_FOR_AFFINE or contrast < 0.05

    if degenerate:
        out = anchor_disparity_scale(disp, mask, H, fx, fy)
        out[0].update(anchor="disparity_affine_fellback",
                      affine_degenerate=True,
                      ground_tilt_deg=round(tilt, 2),
                      residual_contrast=round(contrast, 4))
        return out

    b, r, a, z = best
    res, hm = _volume_from_depth(z.astype(np.float32), mask, sup, H, fx, fy)
    res.update(anchor="disparity_affine", shift_b=round(b, 5), scale_a=round(a, 5),
               affine_degenerate=False, ground_tilt_deg=round(tilt, 2),
               residual_contrast=round(contrast, 4),
               ground_plane_rms_cm=round(r * 100, 3))
    return res, hm, z


# ---------------------------------------------------------------------------
# depth-free volume operators
# ---------------------------------------------------------------------------

def area_volume(mask, H, fx, fy):
    """Mask area in cm^2, times nothing. The honest no-depth baseline.

    Returned as a 'volume' in the raw units the harness calibrates, because every
    pipeline in this benchmark is scored after a leave-one-out scale fit. An area
    that is multiplied by a fitted constant IS a volume estimator, and it is the
    one every depth pipeline has to beat to justify its depth stage.
    """
    px_cm = H * 100.0 / fx
    area_cm2 = float(mask.sum()) * px_cm ** 2
    return {"volume_cm3": area_cm2, "area_cm2": round(area_cm2, 1),
            "operator": "area"}


def allometric_volume(mask, H, fx, fy, p=1.5):
    """Area^p. p = 3/2 is the dimensionally consistent length^3 from length^2.

    This is the standard allometric move in plant science and it is a genuinely
    different hypothesis from `area`: it says a plant twice as wide is 2.83x the
    volume, not 2x. It uses no depth either, so if it beats the depth pipelines
    the depth stage is not earning its place.
    """
    px_cm = H * 100.0 / fx
    area_cm2 = float(mask.sum()) * px_cm ** 2
    return {"volume_cm3": float(area_cm2 ** p), "area_cm2": round(area_cm2, 1),
            "operator": f"area^{p}"}
