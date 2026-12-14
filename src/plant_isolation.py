#!/usr/bin/env python3
"""V1: isolate ONE plant, using the predicted height field as the instance cue.

THE PROBLEM THIS SOLVES
-----------------------
experiments/error_budget.py shows the matched operator's volume factorises
exactly as  V = mean_height x footprint,  and that against the LiDAR reference

    raw over-read 2.031x  =  height 0.920x  x  footprint 2.207x

so ALL of the absolute scale error is the spatial support, not the depth. The
predicted footprint is 2.53x too large at the median and carries almost no
information (rho 0.338, log-log slope 0.33). The oracle ablation says that
replacing the footprint alone with the truth takes the pipeline from
fold 1.580 / rho 0.675 to fold 1.313 / rho 0.878.

WHY THE EXISTING ISOLATION FAILS
--------------------------------
matched_operator_volume.matched_volume already keeps only the connected blob
containing the centre. That does nothing when the neighbour is CONNECTED to the
target: a 3x3 binary closing on the occupancy grid merges any two canopies whose
projected leaves come within 2 cm, and in a field row they always do. Occupancy
is the wrong signal, because occupancy is binary and cannot see that there is a
valley between two canopies.

THE CUE
-------
Height can see it. Two plants growing side by side produce two local maxima in
the ground-projected height field with a lower saddle between them, exactly the
structure a watershed splits. A leaf leaning in from a neighbour outside the
crop radius arrives as a separate basin, not as part of the target's basin.

So: build the 1 cm ground grid as the reference operator does, find regional
maxima, flood the height field downhill from them, and keep the basin holding
the plant centre.

ONE CANOPY IS NOT ONE PEAK
--------------------------
A raw watershed over-splits, because a bushy plant has a local maximum per leaf
(the first test subject produced 12 basins and kept 27% of its own canopy). The
distinction between "two leaves of one plant" and "two plants" is not the number
of peaks, it is how far the valley between them descends:

    two leaves of one plant   peak 30 cm, saddle 25 cm  ->  drop 17% of the peak
    two neighbouring plants   peak 30 cm, saddle  3 cm  ->  drop 90% of the peak

So basins are merged by PERSISTENCE RELATIVE TO THE GROUND. Adjacent basins are
merged unless the saddle between them descends below a fraction SPLIT_FRAC of
the shorter peak. The physical statement, fixed before any score was computed,
is: two canopies are separate plants when the gap between them descends below
HALF the height of the shorter one, so SPLIT_FRAC = 0.5.

NO FITTED PARAMETERS. cell size, crop radius and height floor are inherited
constants (1 cm, 0.45 m, 2 cm). SPLIT_FRAC is a physical statement declared a
priori, not chosen by looking at the score; isolation_sweep.py reports the whole
range so a reader can see whether 0.5 is a plateau or a lucky cell. Nothing is
chosen by looking at the reference. 2D appearance is untouched: this runs
downstream of whatever vegetation mask is supplied.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

CELL_M = 0.01          # inherited from the reference operator
CROP_R = 0.45          # inherited
MIN_H = 0.02           # inherited
PROMINENCE_M = MIN_H   # a bump shorter than the height floor is not a peak
SPLIT_FRAC = 0.5       # declared a priori: see the module docstring


# --------------------------------------------------------------- ground grid
def ground_grid(height_map, depth_c, mask, fx, fy, *, crop_r=CROP_R,
                min_h=MIN_H, centre="axis", cell_m=CELL_M):
    """Project the masked height field onto a 1 cm ground grid.

    Returns (top, occ, lo, centre_xz) where `top` holds the tallest height per
    cell (0 where empty) and `occ` marks the occupied cells. Same construction as
    matched_operator_volume.matched_volume, factored out so both can use it.
    """
    h, w = depth_c.shape
    v, u = np.mgrid[0:h, 0:w]
    X = (u - w / 2.0) * depth_c / fx
    Z = (v - h / 2.0) * depth_c / fy

    sel = mask & np.isfinite(height_map) & np.isfinite(X) & np.isfinite(Z)
    if min_h is not None:
        sel &= height_map > min_h
    if not sel.any():
        return None, None, None, None

    px, pz, ph = X[sel], Z[sel], height_map[sel]
    c = (np.array([float(px.mean()), float(pz.mean())]) if centre == "centroid"
         else np.array([0.0, 0.0]))

    if crop_r is not None:
        keep = (px - c[0]) ** 2 + (pz - c[1]) ** 2 < crop_r ** 2
        if keep.sum() < 20:
            return None, None, None, None
        px, pz, ph = px[keep], pz[keep], ph[keep]

    lo = np.array([px.min(), pz.min()])
    nx = int(np.ceil((px.max() - lo[0]) / cell_m)) + 1
    nz = int(np.ceil((pz.max() - lo[1]) / cell_m)) + 1
    if nx * nz > 4_000_000:
        return None, None, None, None
    ix = np.clip(((px - lo[0]) / cell_m).astype(int), 0, nx - 1)
    iz = np.clip(((pz - lo[1]) / cell_m).astype(int), 0, nz - 1)

    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    top = np.where(occ, top, 0.0)
    return top, occ, lo, c


# ------------------------------------------------------------------ watershed
def _hmax_markers(top, occ, prominence):
    """Regional maxima of `top` that stand at least `prominence` above their
    surroundings, labelled. This is the h-maxima transform, done with greyscale
    reconstruction so it needs no library beyond scipy."""
    f = top.astype(np.float32)
    # greyscale reconstruction by dilation of (f - prominence) under f
    marker = np.clip(f - prominence, 0, None)
    se = np.ones((3, 3), bool)
    prev = None
    for _ in range(400):                    # converges well before this
        nxt = np.minimum(ndimage.grey_dilation(marker, footprint=se), f)
        if prev is not None and np.array_equal(nxt, prev):
            break
        prev, marker = marker, nxt
    peaks = (f - marker) > (prominence * 0.5)
    peaks &= occ
    lab, n = ndimage.label(peaks, structure=np.ones((3, 3)))
    return lab, n


def _watershed(top, occ, markers, n):
    """Flood the height field downhill from `markers`. Returns a label grid."""
    hi = float(top[occ].max()) if occ.any() else 1.0
    img8 = np.clip(255.0 * (1.0 - top / max(hi, 1e-6)), 0, 255).astype(np.uint8)
    img3 = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)

    mk = np.zeros(top.shape, np.int32)
    mk[markers > 0] = markers[markers > 0]
    mk[~occ] = n + 1                                 # background marker
    cv2.watershed(img3, mk)
    mk[mk == n + 1] = 0
    mk[mk < 0] = 0                                   # watershed ridge pixels
    if (occ & (mk == 0)).any():                      # give ridges their nearest basin
        _, idx = ndimage.distance_transform_edt(mk == 0, return_indices=True)
        mk = np.where(occ & (mk == 0), mk[tuple(idx)], mk)
    return mk * occ


def _saddles(labels, top):
    """Highest shared-boundary height for every adjacent pair of basins."""
    sad = {}
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = labels[max(0, -di):labels.shape[0] - max(0, di),
                   max(0, -dj):labels.shape[1] - max(0, dj)]
        b = labels[max(0, di):labels.shape[0] + min(0, di),
                   max(0, dj):labels.shape[1] + min(0, dj)]
        ta = top[max(0, -di):top.shape[0] - max(0, di),
                 max(0, -dj):top.shape[1] - max(0, dj)]
        tb = top[max(0, di):top.shape[0] + min(0, di),
                 max(0, dj):top.shape[1] + min(0, dj)]
        m = (a > 0) & (b > 0) & (a != b)
        if not m.any():
            continue
        lo = np.minimum(ta[m], tb[m])                # the pass height at that step
        for x, y, h in zip(a[m], b[m], lo):
            k = (int(min(x, y)), int(max(x, y)))
            if h > sad.get(k, -np.inf):
                sad[k] = float(h)
    return sad


def merge_by_persistence(labels, top, split_frac=SPLIT_FRAC):
    """Merge adjacent basins whose saddle does not descend far enough.

    Two basins stay separate only when the pass between them drops below
    `split_frac` of the SHORTER peak, i.e. when the valley really reaches down
    toward the ground rather than just dipping between two leaves.
    """
    ids = [int(i) for i in np.unique(labels) if i > 0]
    if len(ids) <= 1:
        return labels, len(ids)
    peak = {i: float(top[labels == i].max()) for i in ids}
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # merge the shallowest valleys first, so a chain of leaves collapses inward
    for (a, b), h in sorted(_saddles(labels, top).items(), key=lambda kv: -kv[1]):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        shorter = min(peak[ra], peak[rb])
        if shorter <= 0:
            continue
        if h > split_frac * shorter:                 # valley too shallow: one plant
            parent[rb] = ra
            peak[ra] = max(peak[ra], peak[rb])

    out = np.zeros_like(labels)
    remap, nxt = {}, 0
    for i in ids:
        r = find(i)
        if r not in remap:
            nxt += 1
            remap[r] = nxt
        out[labels == i] = remap[r]
    return out, nxt


def split_basins(top, occ, prominence=PROMINENCE_M, split_frac=SPLIT_FRAC):
    """Watershed the height field, then merge back the splits that are not plants."""
    markers, n = _hmax_markers(top, occ, prominence)
    if n <= 1:
        lab, _ = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
        return lab * occ, max(n, 1), 1, "single_peak"
    raw = _watershed(top, occ, markers, n)
    merged, n_final = merge_by_persistence(raw, top, split_frac)
    return merged, n, n_final, "watershed+persistence"


# -------------------------------------------------------------------- select
def select_basin(basins, occ, top, lo, centre_xz, cell_m=CELL_M):
    """Keep the basin at the plant centre; tie-break by ground contact.

    Ground contact: a basin that belongs to the target is rooted inside the crop,
    so its cells reach down toward the support surface near the centre. A leaf
    arriving from a neighbour outside the frame is high everywhere over its own
    footprint and never descends near the centre.
    """
    nx, nz = basins.shape
    ci = int(np.clip((centre_xz[0] - lo[0]) / cell_m, 0, nx - 1))
    cj = int(np.clip((centre_xz[1] - lo[1]) / cell_m, 0, nz - 1))

    lab = int(basins[ci, cj])
    how = "centre_basin"
    if lab == 0:
        # centre is empty: take the basin whose cells are closest to the centre,
        # weighted by height so a tall canopy beats a stray low speck
        ids = [i for i in np.unique(basins) if i > 0]
        if not ids:
            return np.zeros_like(occ), 0, "empty"
        gi, gj = np.mgrid[0:nx, 0:nz]
        d2 = (gi - ci) ** 2 + (gj - cj) ** 2
        score = {i: float(np.median(d2[basins == i]) / max(np.mean(top[basins == i]), 1e-3))
                 for i in ids}
        lab = min(score, key=score.get)
        how = "nearest_basin"
    return (basins == lab) & occ, lab, how


def isolate(height_map, depth_c, mask, fx, fy, *, crop_r=CROP_R, min_h=MIN_H,
            centre="axis", prominence=PROMINENCE_M, split_frac=SPLIT_FRAC,
            cell_m=CELL_M):
    """Full V1 operator. Returns (volume_L, info)."""
    top, occ, lo, c = ground_grid(height_map, depth_c, mask, fx, fy,
                                  crop_r=crop_r, min_h=min_h, centre=centre,
                                  cell_m=cell_m)
    if top is None:
        return 0.0, {"note": "empty", "cells": 0}

    basins, n_peaks, n_basins, mode = split_basins(top, occ, prominence, split_frac)
    plant, lab, how = select_basin(basins, occ, top, lo, c, cell_m)

    hs = np.clip(top[plant], 0, None)
    vol_L = float(hs.sum() * cell_m ** 2) * 1000.0
    all_L = float(np.clip(top[occ], 0, None).sum() * cell_m ** 2) * 1000.0
    return vol_L, {
        "cells": int(plant.sum()),
        "cells_all": int(occ.sum()),
        "footprint_cm2": round(float(plant.sum() * cell_m ** 2) * 1e4, 1),
        "footprint_all_cm2": round(float(occ.sum() * cell_m ** 2) * 1e4, 1),
        "mean_h_cm": round(float(hs.mean()) * 100, 2) if hs.size else 0.0,
        "n_peaks": int(n_peaks), "n_basins": int(n_basins),
        "mode": mode, "select": how,
        "kept_frac": round(float(plant.sum() / max(occ.sum(), 1)), 3),
        "vol_all_L": round(all_L, 4),
    }
