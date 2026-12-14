#!/usr/bin/env python3
"""Anchor to the SUPPORT SURFACE the plant stands on, not to all background.

Why this exists
---------------
`anchor_and_measure()` sets metric scale with `median(depth[~mask])` -- the
median over *every* non-plant pixel. Inspecting the depth maps shows the frame
is not one surface: the plants sit on a dark board laid on a concrete floor, so
the background is strongly BIMODAL (board ~2.2 m, floor ~2.75 m in Metric3D's
raw units, plus the photographer's shoes). The median therefore lands in the gap
between the two surfaces, and the pipeline pins H = 1.00 m to a depth that no
physical surface occupies.

That is a scale error, and volume is quadratically sensitive to scale, so it
propagates into every number. It also fully explains the 12-19 cm
`soil_fit_spread_cm_p90` seen on a table that is physically flat to a few mm:
the "spread" was mostly the board-to-floor step, not model noise.

RIG_HEIGHT_M = 1.0 was tape-measured camera->TABLE, so the board is the correct
reference. This module picks it out automatically:

  ring   = dilated plant mask minus the plant -> pixels adjacent to the plant,
           which is where the support surface is by construction
  split  = Otsu on the ring's depth; if the two clusters are separated by more
           than SEP_FRAC, keep the NEAR one (the board; the far one is floor)
  fit    = plane through the kept cluster (absorbs camera tilt), else its median

Falls back to the plain median whenever the evidence for two surfaces is weak,
so it degrades to current behaviour rather than inventing structure.
"""
import numpy as np
import cv2

SEP_FRAC = 0.06   # cluster means must differ by >6% of depth to count as 2 surfaces
RING_PAD = 0.60   # ring radius as a fraction of the object's bounding box


def support_ring(mask, pad=RING_PAD):
    """Pixels just outside the object -- where its support surface must be."""
    ys, xs = np.where(mask)
    bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
    k = int(pad * max(bw, bh)) | 1
    dil = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return dil & ~mask


def _otsu_split(vals):
    """Otsu threshold on a 1-D float array. Returns (thresh, mean_near, mean_far)."""
    v = vals.astype(np.float64)
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return None, None, None
    norm = np.clip((v - lo) / (hi - lo), 0, 1)
    u8 = (norm * 255).astype(np.uint8)
    t8, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = lo + (t8 / 255.0) * (hi - lo)
    near, far = v[v <= thresh], v[v > thresh]
    if near.size < 50 or far.size < 50:
        return None, None, None
    return thresh, float(near.mean()), float(far.mean())


def select_support(depth, mask, pad=RING_PAD):
    """Boolean mask of the pixels that make up the support surface.

    Returns (support_mask, info) where info records what was detected.
    """
    ring = support_ring(mask, pad)
    if ring.sum() < 200:
        return ~mask, {"method": "fallback_all_background", "reason": "ring too small"}

    vals = depth[ring]
    thresh, m_near, m_far = _otsu_split(vals)
    if thresh is None:
        return ring, {"method": "ring_unimodal", "reason": "otsu split degenerate"}

    sep = (m_far - m_near) / m_far
    if sep < SEP_FRAC:
        return ring, {"method": "ring_unimodal", "separation": round(float(sep), 4)}

    support = ring & (depth <= thresh)
    return support, {"method": "ring_near_cluster",
                     "separation": round(float(sep), 4),
                     "near_mean_raw": round(m_near, 4),
                     "far_mean_raw": round(m_far, 4),
                     "near_frac_of_ring": round(float(support.sum() / ring.sum()), 3)}


def _fit_plane(depth, sup):
    """Least-squares plane a*u + b*v + c over the support pixels (u,v normalised)."""
    ys, xs = np.where(sup)
    z = depth[sup]
    lo, hi = np.percentile(z, [5, 95])
    keep = (z >= lo) & (z <= hi)
    h, w = depth.shape
    u = (xs[keep] - w / 2) / w
    v = (ys[keep] - h / 2) / h
    A = np.stack([u, v, np.ones_like(u)], axis=1)
    coef, *_ = np.linalg.lstsq(A, z[keep], rcond=None)
    Y, X = np.mgrid[0:h, 0:w]
    U = (X - w / 2) / w
    V = (Y - h / 2) / h
    return coef[0] * U + coef[1] * V + coef[2]


def anchor_and_measure_support(depth_m, mask, H, fx, fy, use_plane=True):
    """Same contract as canopy_volume.anchor_and_measure, support-surface anchored.

    Height is measured above the fitted support surface rather than above a
    single global H, so a tilted board no longer leaks into canopy height.
    """
    sup, info = select_support(depth_m, mask)

    if use_plane:
        ref_raw = _fit_plane(depth_m, sup)          # per-pixel reference depth
    else:
        ref_raw = np.full_like(depth_m, float(np.median(depth_m[sup])))

    # Metric anchor: scale so the support surface sits at H.
    scale = H / float(np.median(ref_raw[sup]))
    depth_c = depth_m * scale
    ref_c = ref_raw * scale

    spread_cm = float(np.percentile(np.abs(depth_c[sup] - ref_c[sup]), 90)) * 100

    height_map = np.clip(ref_c - depth_c, 0.0, None).astype(np.float32)
    height_map[~mask] = 0.0

    footprint = (depth_c / fx) * (depth_c / fy)
    vol_cm3 = float(np.sum(height_map[mask] * footprint[mask])) * 1e6

    canopy_h = height_map[mask]
    result = {
        "anchor": "support_plane" if use_plane else "support_median",
        "support_info": info,
        "support_pixels": int(sup.sum()),
        "scale_correction": round(scale, 4),
        "support_spread_cm_p90": round(spread_cm, 2),
        "canopy_height_mean_cm": round(float(canopy_h.mean()) * 100, 2),
        "canopy_height_max_cm": round(float(canopy_h.max()) * 100, 2),
        "volume_cm3": round(vol_cm3, 1),
    }
    return result, height_map, depth_c
