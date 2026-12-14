#!/usr/bin/env python3
"""How precisely does n=19 pin down a Spearman, and can the methods be ranked?

Run after `newdata_score.py`. This is the analysis that revised several of the
method conclusions, so it is kept as a script rather than left as scratch work.

Three questions, in order:

  1. CONFIDENCE. Fisher-z interval on every variant's Spearman. At n=19 these
     come out 0.63-0.93 wide, which is wider than the entire range of scores the
     method matrix produced.
  2. DISTINGUISHABILITY. Steiger's test for DEPENDENT correlations -- every
     variant is scored on the same 19 subjects, so an ordinary two-sample test
     would be wrong. No two top pipelines separate.
  3. CONSISTENCY. Where individual contrasts are underpowered, a sign test over
     independent pairings can still carry a conclusion, because it asks whether
     the DIRECTION is reliable rather than whether any one gap is large.

The distinction between 2 and 3 is the whole reason the anchor conclusion stands
while the backbone and area-vs-depth conclusions do not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm, spearmanr

OUT = Path("results/newdata")


def fisher_ci(rho, n, alpha=0.05):
    z, se = np.arctanh(np.clip(rho, -0.999, 0.999)), 1 / math.sqrt(n - 3)
    k = norm.ppf(1 - alpha / 2)
    return math.tanh(z - k * se), math.tanh(z + k * se)


def steiger(r12, r13, r23, n):
    """H0: rho12 == rho13, where both correlations share variable 1."""
    rm = (r12 + r13) / 2
    f = (1 - r23) / (2 * (1 - rm ** 2))
    h = (1 - f * rm ** 2) / (1 - rm ** 2)
    z = abs(np.arctanh(r12) - np.arctanh(r13))
    return 2 * (1 - norm.cdf(z * math.sqrt((n - 3) / (2 * (1 - r23) * h))))


def main():
    sc = json.loads((OUT / "scores.json").read_text())
    rows = sc["subjects"]
    lid = [r for r in sc["results"] if r["reference"] == "LiDAR"]

    print(f"{'variant':36}{'n':>4}{'rho':>8}{'95% CI':>21}{'width':>8}")
    print("-" * 79)
    for r in sorted(lid, key=lambda z: -z["spearman"]):
        lo, hi = fisher_ci(r["spearman"], r["n"])
        print(f"{r['variant']:36}{r['n']:>4}{r['spearman']:>8.3f}"
              f"   [{lo:>6.3f}, {hi:>6.3f}]{hi-lo:>8.3f}")

    print("\nCI width by n, for a true rho of 0.60:")
    for n in (7, 10, 15, 19, 25, 40, 80):
        lo, hi = fisher_ci(0.60, n)
        tag = {7: "  <- the 0817 claim", 19: "  <- this study"}.get(n, "")
        print(f"  n={n:>3}: [{lo:>6.3f}, {hi:>6.3f}]  width {hi-lo:.3f}{tag}")

    def col(v):
        if v.startswith("AREA"):
            return np.array([r[f"area_{v.split('_', 1)[1]}_cm2"] for r in rows], float)
        return np.array([r.get(f"vol_{v}_L") if r.get(f"vol_{v}_L") is not None
                         else np.nan for r in rows], float)

    y = np.array([r["ref_lidar_L"] for r in rows], float)
    print("\nSteiger tests on dependent correlations:")
    for a, b in [("AREA-ONLY_sam2", "metric3d_hsv_median"),
                 ("AREA-ONLY_sam2", "metric3d_hsv_support"),
                 ("metric3d_hsv_median", "metric3d_hsv_support"),
                 ("metric3d_hsv_median", "dav2_hsv_median")]:
        xa, xb = col(a), col(b)
        m = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(y)
        p = steiger(spearmanr(xa[m], y[m]).correlation,
                    spearmanr(xb[m], y[m]).correlation,
                    spearmanr(xa[m], xb[m]).correlation, int(m.sum()))
        print(f"  {a:28} vs {b:28} p={p:.3f}  "
              f"{'DIFFERENT' if p < 0.05 else 'not distinguishable'}")

    def g(v, ref):
        x = [r for r in sc["results"] if r["variant"] == v and r["reference"] == ref]
        return x[0]["spearman"] if x else None

    print("\nSign tests on direction (these do not need individual significance):")
    segs = ("hsv", "support_contrast", "sam2")
    for name, pairs in [
        ("anchor: median beats support",
         [(g(f"{b}_{s}_median", r), g(f"{b}_{s}_support", r), r)
          for r in ("LiDAR", "tape") for b in ("metric3d", "dav2") for s in segs]),
        ("backbone: metric3d beats dav2",
         [(g(f"metric3d_{s}_{a}", r), g(f"dav2_{s}_{a}", r), r)
          for r in ("LiDAR", "tape") for a in ("support", "median") for s in segs]),
    ]:
        print(f"  {name}")
        for ref in ("LiDAR", "tape"):
            sel = [(x, z) for x, z, rr in pairs if rr == ref
                   and x is not None and z is not None]
            w, n = sum(x > z for x, z in sel), len(sel)
            p = binomtest(w, n, 0.5).pvalue
            print(f"     vs {ref:6}: {w}/{n}  p={p:.4f}  "
                  f"{'SURVIVES' if p < 0.05 else 'not significant'}")


if __name__ == "__main__":
    main()
