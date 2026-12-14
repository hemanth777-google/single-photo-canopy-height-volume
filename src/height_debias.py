#!/usr/bin/env python3
"""R4a: undo the rectification bias that clip(H - D, 0, inf) puts into volume.

THE ARTEFACT
------------
The canopy height field is built as

    h_hat = clip(H - D, 0, inf)

with D a noisy depth estimate. Clipping is not innocent. If the true height at a
cell is t and the depth error is roughly zero-mean with standard deviation s,
then the clipped estimator has expectation

    E[h_hat] = t * Phi(t/s) + s * phi(t/s)

which is strictly greater than t for every finite t, and equals 0.399*s at t = 0.
So a perfectly flat patch of soil contributes POSITIVE volume in proportion to
the depth noise, and the effect is largest exactly where the plant is shortest.

That matches what the data does. error_budget.py measures a height log-log slope
of 0.614 (+-0.092): short subjects over-read and tall ones under-read. Per-subject,
the weeds (true mean height 5 to 14 cm) read 1.4 to 1.9 times too tall while the
tall crops read 0.3 to 0.9. A multiplicative model cannot produce that pattern; an
additive noise floor can.

THE CORRECTION
--------------
Invert the expectation above per cell. The map t -> E[h_hat] is strictly
increasing, so the inverse is well defined and monotone, and it is applied by
bisection on a lookup table. Cells far above the noise floor are untouched
(t >> s gives E[h_hat] -> t); cells near the floor are pulled toward zero.

Nothing here is fitted to the reference. `s` is measured from the image itself by
test-time augmentation: the same model is run on flipped and rescaled copies, the
predictions are mapped back, and the per-pixel spread of the anchored depth is
the noise estimate. The only constant is the augmentation set.

Validation is on the boxes, not the plants: a box top face is physically flat at
a known height, so the residual spread over that face IS s, and the correction
must leave the known height unchanged while removing the phantom height on the
board around it.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import stats


def tta_depth_sigma(rgb, fx, run_depth, scales=(1.0, 0.85, 1.15), flip=True):
    """Per-pixel depth spread from test-time augmentation, in the same units as depth.

    `run_depth(rgb, fx)` must return a metric depth map. Each augmented view is
    mapped back to the original frame before the spread is taken, and the focal
    length is scaled with the image so the model sees a consistent camera.
    """
    h, w = rgb.shape[:2]
    stack = []
    for s in scales:
        img = rgb if s == 1.0 else cv2.resize(rgb, (int(w * s), int(h * s)))
        views = [(img, False)] + ([(img[:, ::-1].copy(), True)] if flip else [])
        for v, flipped in views:
            d = run_depth(v, fx * s)
            if flipped:
                d = d[:, ::-1]
            if d.shape != (h, w):
                d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
            stack.append(d)
    arr = np.stack(stack, 0)
    # each view carries its own global scale; remove it before measuring spread,
    # because a global scale error is the anchor's job, not the noise model's
    med = np.median(arr, axis=(1, 2), keepdims=True)
    arr = arr * (np.median(med) / np.clip(med, 1e-6, None))
    return np.median(arr, 0).astype(np.float32), arr.std(0).astype(np.float32)


def _expected_clipped(t, s):
    """E[clip(t + eps, 0, inf)] for eps ~ N(0, s)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s > 0, t / np.maximum(s, 1e-9), np.inf)
    return np.where(s > 0, t * stats.norm.cdf(z) + s * stats.norm.pdf(z),
                    np.clip(t, 0, None))


def debias(h_hat, sigma, n_grid=512, max_sigma_mult=8.0):
    """Invert the clipped-noise expectation, per pixel. Returns the debiased height.

    Only cells within `max_sigma_mult` sigma of the floor can move; above that the
    correction is numerically zero and the loop is skipped.
    """
    h_hat = np.asarray(h_hat, np.float32)
    sigma = np.asarray(sigma, np.float32)
    out = h_hat.copy()

    act = (sigma > 0) & (h_hat < max_sigma_mult * sigma)
    if not act.any():
        return out

    s = sigma[act]
    hi = np.maximum(h_hat[act], 0.0) + 1e-9
    lo = np.full_like(hi, -max_sigma_mult) * s          # true height may be below 0
    for _ in range(int(np.log2(n_grid)) + 8):           # bisection to ~1e-4 sigma
        mid = 0.5 * (lo + hi)
        too_big = _expected_clipped(mid, s) > h_hat[act]
        hi = np.where(too_big, mid, hi)
        lo = np.where(too_big, lo, mid)
    out[act] = np.clip(0.5 * (lo + hi), 0.0, None)
    return out
