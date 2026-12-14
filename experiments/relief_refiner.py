#!/usr/bin/env python3
"""Scan-supervised relief refiner (2026-10-20).

Learns, from the phone-LiDAR scan frames of TRAINING plants only, how MoGe-2's ground-relative inverse depth
rho = Z_ground(ray) / Z_surface on plant pixels maps to the true rho (relief_scan_pairs.py), using the pixel's own
value and its local relief context on an 8 px grid. At test time it corrects a single photo: each plant pixel is
moved ALONG ITS CAMERA RAY to the corrected rho, so its height and its ground position change together, and the
unchanged P8 operators measure height and volume.

features(G, M) is shared by training (scan frames) and application (photos), so both see identical inputs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
DS = 8
WINDOWS = (3, 7, 15)
# scan subjects whose LiDAR relief is broken (true rho ~ 1 or below on the plant: mesh not aligned with the frames)
# or that are not in the paper (S1); decided from the scan pairs alone, before any photo was scored
BAD = {"S2-02", "S2-03", "S2-04", "S2-05", "S4-P09", "S5-W05", "S1-01", "S1-02", "S1-03"}
COLS = {"pointwise": [0], "context": list(range(14)), "full": list(range(17))}
# 2026-10-23 "relative" mode: the absolute model pulled every photo plant to ~40-45 cm (it memorised the training
# plants' height through the absolute relief features). In relative mode every feature and the target are divided by
# the plant's own p90 network relief, so the model can only reshape and rescale a plant, never invent height.
# Decided before scoring; one run.
REL_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]   # 14 = fraction near ground (scale-free)


def rel_features(G, M, idx):
    p90 = max(float(np.percentile(G[M], 90)), 1e-3)
    X = features(G, M, idx)
    for j in (0, 1, 2, 3, 5, 6, 7, 9, 10, 11):        # relief-valued columns (not counts, not distance)
        X[:, j] = X[:, j] / p90
    X[:, 13] = X[:, 13] / max(np.sqrt(M.sum()), 1.0)  # distance to edge relative to plant size
    return X[:, :15], p90


def features(G, M, idx):
    """G: grid of network relief r = rho - 1 (NaN outside M); M: plant cells; idx: (rows, cols) to describe"""
    v, u = idx
    feats = [G[v, u]]
    Gz = np.where(M, G, 0.0)
    for w in WINDOWS:
        cnt = ndimage.uniform_filter(M.astype(float), w)
        mean = ndimage.uniform_filter(Gz, w) / np.maximum(cnt, 1e-6)
        mx = ndimage.maximum_filter(np.where(M, G, -9.0), w)
        mn = ndimage.minimum_filter(np.where(M, G, 9.0), w)
        feats += [mean[v, u], mx[v, u], mn[v, u], cnt[v, u]]
    feats.append(ndimage.distance_transform_edt(M)[v, u])
    r = G[M]
    feats += [np.full(len(v), np.mean(r < 0.02)), np.full(len(v), np.median(r)), np.full(len(v), np.percentile(r, 90))]
    return np.stack(feats, 1)


def scan_training_set(subjects, relative=False):
    z = np.load(ROOT / "results/appl/newpipe/scan_relief_pairs.npz")
    F, sid, u, v = z["frame"], z["sid"], z["u"].astype(int), z["v"].astype(int)
    Xs, ys = [], []
    for f in np.unique(F):
        k = np.nonzero(F == f)[0]
        s = str(sid[k[0]])
        if s in BAD or s not in subjects:
            continue
        rn, rt = z["rho_n"][k] - 1, z["rho_t"][k] - 1
        gh, gw = v[k].max() + 8, u[k].max() + 8
        G = np.full((gh, gw), np.nan)
        G[v[k], u[k]] = rn
        if relative:
            X, p90 = rel_features(G, np.isfinite(G), (v[k], u[k]))
            rt = rt / p90
        else:
            X = features(G, np.isfinite(G), (v[k], u[k]))
        ok = np.isfinite(X).all(1) & np.isfinite(rt) & (rt > -0.5 / (p90 if relative else 1)) & (rt < (40 if relative else 4))
        Xs.append(X[ok]); ys.append(rt[ok])
    return np.concatenate(Xs), np.concatenate(ys)


def train(subjects, cols="context", seed=0, n_max=300000):
    rel = cols == "relative"
    X, y = scan_training_set(subjects, relative=rel)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y), min(n_max, len(y)), replace=False)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200,
                                      random_state=seed).fit(X[sub] if rel else X[sub][:, COLS[cols]], y[sub])
    m.cols_ = None if rel else COLS[cols]
    m.n_train_ = len(y)
    return m


def block_median(a, f):
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return np.nanmedian(a[:h, :w].reshape(h // f, f, w // f, f), axis=(1, 3))


def photo_relief_fn(model, crop_r=0.45):
    """relief_lab.geometry hook: corrected height map for a plant photo (objects untouched)"""
    def fn(t, h, c):
        if t["kind"] != "plant":
            return None
        Q, n, D, mask, valid = c["Q"], c["n"], c["D"], c["mask"], c["valid"]
        r = Q / Q[..., 2:3]
        Zg = -D / (r @ n)
        rho = Zg / Q[..., 2]
        # the plant pixels the operator can see: mask, valid, within crop_r of the ground point below the axis
        hgt, wid = mask.shape
        axis = Q[hgt // 2, wid // 2]
        foot = axis - n * (axis @ n + D)
        P_g = Q - n[None, None, :] * (Q @ n + D)[..., None]                  # ground projection of every point
        near = np.linalg.norm(P_g - foot, axis=-1) < crop_r
        sel = mask & valid & near & np.isfinite(rho)
        if sel.sum() < 100:
            return None
        Gfull = np.where(sel, rho - 1.0, np.nan)
        G = block_median(Gfull, DS)
        M = np.isfinite(G)
        idx = np.nonzero(M)
        pred = np.full(G.shape, np.nan)
        if model.cols_ is None:
            X, p90 = rel_features(G, M, idx)
            pred[idx] = model.predict(X) * p90
        else:
            pred[idx] = model.predict(features(G, M, idx)[:, model.cols_])
        # back to pixels: shift each pixel's relief by its cell's correction (keeps sub-cell detail)
        corr = np.zeros_like(G)
        corr[M] = pred[M] - G[M]
        up = np.kron(corr, np.ones((DS, DS)))
        full = np.zeros(mask.shape)
        full[:up.shape[0], :up.shape[1]] = up
        r_new = np.where(sel, np.clip((rho - 1.0) + full, 0.0, None), rho - 1.0)
        Znew = Zg / (1.0 + r_new)
        h_new = np.clip((r * Znew[..., None]) @ n + D, 0, None)
        return np.where(sel, h_new, h)
    return fn
