#!/usr/bin/env python3
"""V4: leave-one-out conformal prediction intervals on log volume.

WHY. The project reports a point estimate and a median fold error. A sprayer
needs a bound, and a reviewer needs to know the bound is honest at n = 29.
Split conformal gives distribution-free finite-sample coverage under exchange-
ability alone: no Gaussian assumption, no asymptotics, which is the only
defensible option at this sample size.

Errors here are multiplicative, so everything is done on ln V. The interval is

    [ V_hat / exp(q),  V_hat * exp(q) ]

with q the ceil((n+1)(1-alpha))/n empirical quantile of the absolute leave-one-
out residuals |ln V_hat - ln V_ref| computed WITHOUT the subject being covered.
The +1 and the ceiling are what buy the finite-sample guarantee; dropping them
undercovers at small n.

`loo_conformal` nests the scale calibration inside the leave-one-out loop, so
the constant that produces V_hat for subject i never saw subject i. Anything
less leaks.
"""
from __future__ import annotations

import math

import numpy as np


def _fit_const(pred, ref):
    """Geometric-mean scale constant k such that k*pred best matches ref."""
    return math.exp(float(np.mean(np.log(np.asarray(ref) / np.asarray(pred)))))


def loo_conformal(pred, ref, alphas=(0.20, 0.10)):
    """Leave-one-out calibrated predictions plus conformal intervals.

    Returns dict with per-subject calibrated prediction, the absolute log
    residuals, the interval half-width q per alpha, and empirical coverage.
    """
    pred = np.asarray(pred, float)
    ref = np.asarray(ref, float)
    n = len(pred)
    if n < 5:
        raise ValueError(f"n={n} is too small for a conformal interval")

    cal = np.empty(n)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        cal[i] = _fit_const(pred[m], ref[m]) * pred[i]
    resid = np.abs(np.log(cal / ref))

    out = {"n": n, "pred_calibrated": cal.tolist(),
           "abs_log_resid": resid.tolist(), "levels": {}}
    for a in alphas:
        # the interval for subject i must not use subject i's own residual
        q_i, cover = np.empty(n), np.empty(n, bool)
        for i in range(n):
            other = np.delete(resid, i)
            k = math.ceil((len(other) + 1) * (1 - a))
            q = np.inf if k > len(other) else float(np.sort(other)[k - 1])
            q_i[i] = q
            cover[i] = resid[i] <= q
        out["levels"][f"{int((1-a)*100)}%"] = {
            "q_median": float(np.median(q_i)),
            "width_factor_median": float(math.exp(np.median(q_i))),
            "empirical_coverage_pct": float(100 * cover.mean()),
            "target_coverage_pct": float(100 * (1 - a)),
            "lo": (cal / np.exp(q_i)).tolist(),
            "hi": (cal * np.exp(q_i)).tolist()}
    return out
