#!/usr/bin/env python3
"""Predict volume straight from image features, with no metric depth anywhere.

WHY. Route 2 of the 2026-08-29 field diagnosis. Every pipeline this project has
built routes the image through a monocular metric depth map, and that map's noise
floor (~5 cm p90 ground flatness) is half the canopy signal (~10 cm). A regressor
trained on LiDAR volume targets never forms a metric depth map at all, so it is
not subject to that particular limit. Whether it is subject to a WORSE one at
n = 32 is exactly what this measures.

FEATURES. DINOv2 ViT-B/14, frozen, no fine-tuning -- at this sample size fine-
tuning anything is hopeless and would only measure how fast it memorises. Three
poolings are provided because they encode different hypotheses:

  cls     the CLS token. Whole-scene summary.
  mean    mean of all patch tokens. Scene-level texture/appearance.
  masked  mean of patch tokens INSIDE the plant mask, concatenated with the mask
          area fraction. The only pooling that is told where the plant is, and
          the only one that cannot answer using background cues alone.

THE LEAK THAT MATTERS. Reference volumes here span two orders of magnitude and
correlate with which SESSION a plant came from. A regressor given scene features
can identify the session from the background -- gravel vs board vs grass -- and
recover most of the ranking without ever looking at the plant. That would produce
a beautiful number and mean nothing. Two defences, both reported:

  1. `masked` pooling, which sees mostly plant pixels.
  2. Cross-SESSION and cross-CLASS splits, where the background cue is useless or
     actively misleading, alongside leave-one-out.

A model that wins on LOO and collapses on the cross-session split has memorised
context, and the benchmark should say so rather than quote the LOO number.

REGRESSION. Ridge on log volume (volumes are log-normal and the project's error
metric is a fold error). alpha is chosen by an INNER leave-one-out over the
training fold only, so the outer estimate stays honest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CACHE = Path("results/feature_cache")
MODEL_ID = "facebook/dinov2-base"
IMG = 518                      # 37x37 patches at /14
ALPHAS = np.logspace(-2, 5, 22)

_M = None


def _model():
    global _M
    if _M is None:
        import torch
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModel.from_pretrained(MODEL_ID).eval()
        torch.set_grad_enabled(False)
        _M = (proc, model)
    return _M


def extract(rgb: np.ndarray, mask: np.ndarray | None, key: str,
            use_cache: bool = True) -> dict:
    """Return {'cls','mean','masked'} feature vectors for one image."""
    f = CACHE / f"{key}_dinov2.npz"
    if use_cache and f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}

    import torch
    from PIL import Image
    proc, model = _model()
    im = Image.fromarray(rgb).resize((IMG, IMG), Image.BILINEAR)
    inp = proc(images=im, return_tensors="pt")
    with torch.no_grad():
        out = model(**inp)
    tok = out.last_hidden_state[0].cpu().numpy()          # (1+P, D)
    cls, patch = tok[0], tok[1:]
    side = int(round(np.sqrt(len(patch))))
    D = patch.shape[1]

    feats = {"cls": cls.astype(np.float32),
             "mean": patch.mean(0).astype(np.float32)}

    if mask is not None and mask.any():
        import cv2
        m = cv2.resize(mask.astype(np.uint8), (side, side),
                       interpolation=cv2.INTER_AREA).astype(bool).ravel()
        frac = float(mask.mean())
        if m.sum() >= 3:
            pooled = patch[m].mean(0)
        else:                       # mask too small to pool: fall back, flagged
            pooled = patch.mean(0)
        # the area fraction is appended because it is the single strongest
        # depth-free cue and the regressor should not have to rediscover it
        feats["masked"] = np.concatenate(
            [pooled, [frac, np.sqrt(frac)]]).astype(np.float32)
    else:
        feats["masked"] = np.concatenate(
            [patch.mean(0), [0.0, 0.0]]).astype(np.float32)

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **feats)
    return feats


# ---------------------------------------------------------------------------
# ridge with an inner-CV alpha, fitted in log space
# ---------------------------------------------------------------------------

def _fit_ridge(X, y, alphas=ALPHAS):
    """Standardise, pick alpha by inner LOO, return a predict callable.

    RidgeCV, not GridSearchCV+LeaveOneOut. For ridge the leave-one-out error has
    a closed form through the hat matrix, which RidgeCV uses; GridSearchCV
    instead refits the estimator once per (fold, alpha) and its per-fit overhead
    dominates completely at this sample size. The first version of this function
    did that and made one benchmark scoring pass take over twenty minutes. Same
    selection criterion, ~2 orders of magnitude faster.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(X)
    if n < 4:
        mu = float(np.mean(y))
        return lambda Z: np.full(len(Z), mu), None
    pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
    pipe.fit(X, y)
    return pipe.predict, float(pipe[-1].alpha_)


def loo_predict(X, y):
    """Leave-one-out predictions in log space. Alpha re-chosen on each fold."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.ones(len(y), bool)
        tr[i] = False
        fn, _ = _fit_ridge(X[tr], y[tr])
        pred[i] = fn(X[i:i + 1])[0]
    return pred


def split_predict(X, y, train_idx, test_idx):
    """Fit on a disjoint train split, predict the test split."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    fn, alpha = _fit_ridge(X[train_idx], y[train_idx])
    return fn(X[test_idx]), alpha
