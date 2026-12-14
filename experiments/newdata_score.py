#!/usr/bin/env python3
"""STEP 4-5: score every image-volume variant against BOTH references.

Separated from `newdata_image_volumes.py` on purpose: the volumes are computed
without the reference in scope, so no variant can be adjusted while watching its
score. This file only reads.

TWO REFERENCES, AND WHY THAT CHANGED THE DESIGN. The pre-registration named one
reference, the LiDAR plant-only height field. The §6.1 audit found that on field
vegetation it agrees with the field tape record on HEIGHT (rho 0.835, median
ratio 0.92) but not on FOOTPRINT (rho 0.327, median ratio 0.61), and that no
setting of the recipe fixes the footprint: removing the connected-blob rule or
coarsening the grid raises the median ratio to ~0.97 but collapses the
correlation to ~0.08, because the footprint then just fills the crop window. The
two instruments are measuring different physical things at the canopy edge --
the tape follows the outermost leaves, the mesh follows the contiguous
reconstructed surface, and between them on a wispy weed is mostly air. This is
the same envelope-versus-material distinction the project already recorded for
water displacement.

The consequence is the single most important number in this analysis:

    THE TWO REFERENCES AGREE WITH EACH OTHER AT rho = 0.711 (n = 19).

That is a CEILING. An image method scored against either reference cannot be
expected to exceed the agreement the two references manage between themselves,
because the disagreement is measurement noise in the ground truth, not error in
the method. Reporting an image-vs-LiDAR rho without that ceiling beside it would
overstate what a low number means and understate what a high one does. So every
table here carries both references and the ceiling.

Metric is Spearman throughout (§4.1). p-values are exact permutation where the
count is tractable and Monte Carlo otherwise. Decision bands are §4.2.

Writes results/newdata/scores.{json,csv} and prints the full method comparison.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, pearsonr

OUT = Path("results/newdata")
BANDS = [(0.80, "SUPPORTED"), (0.60, "PARTIAL"), (0.0, "NOT SUPPORTED")]


def perm_p(x, y, n_perm=200_000, seed=0):
    """Two-sided permutation p for Spearman, vectorised.

    Spearman is Pearson on ranks, so once the ranks are computed a permutation
    is just a row shuffle and the whole null distribution is one matrix product.
    Calling scipy's spearmanr inside the loop instead would be ~10 million
    Python-level calls for this method matrix, which does not finish.
    Exact enumeration is used when n! is small enough to be cheaper.
    """
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rx, ry = rankdata(x), rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
    ryc = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
    obs = abs(float(rx @ ryc))

    if math.factorial(n) <= 50_000:
        cnt = sum(abs(float(rx @ ryc[list(p)])) >= obs - 1e-12
                  for p in itertools.permutations(range(n)))
        return cnt / math.factorial(n), "exact"

    rng = np.random.default_rng(seed)
    hits = 0
    block = 20_000
    done = 0
    while done < n_perm:
        b = min(block, n_perm - done)
        idx = np.argsort(rng.random((b, n)), axis=1)
        hits += int((np.abs(ryc[idx] @ rx) >= obs - 1e-12).sum())
        done += b
    return (hits + 1) / (n_perm + 1), f"monte-carlo {n_perm:,}"


def band(rho, p):
    if rho >= 0.80 and p < 0.01:
        return "SUPPORTED"
    if rho >= 0.60 and p < 0.01:
        return "PARTIAL"
    return "NOT SUPPORTED"


def rho_crit(n, alpha=0.01):
    """Two-sided critical Spearman via the t approximation."""
    from scipy.stats import t
    tc = t.ppf(1 - alpha / 2, n - 2)
    return float(tc / math.sqrt(n - 2 + tc ** 2))


def main() -> None:
    ref = {r["id"]: r for r in json.loads((OUT / "reference.json").read_text())["subjects"]}
    man = {s["id"]: s for s in json.loads(
        Path("results/newdata/manifest.json").read_text())["subjects"]}
    iv = json.loads((OUT / "image_volumes.json").read_text())
    rows = iv["subjects"]

    # ------------------------------------------------------------ references
    for r in rows:
        s = man[r["id"]]
        r["ref_lidar_L"] = ref[r["id"]]["plant_L"]
        if s["w_top_lo_cm"] is None or s["plant_h_mid_cm"] <= 0:
            r["ref_tape_L"] = None
        else:
            wt = (s["w_top_lo_cm"] + s["w_top_hi_cm"]) / 2
            ws = (s["w_side_lo_cm"] + s["w_side_hi_cm"]) / 2
            r["ref_tape_L"] = math.pi / 6 * wt * ws * s["plant_h_mid_cm"] / 1000.0

    n = len(rows)
    print(f"n = {n} after E2 exclusions {iv['excluded']}")
    print(f"PREREGISTRATION §4.2 critical rho at n={n}, alpha=0.01, two-sided: "
          f"{rho_crit(n):.3f}")
    print(f"§7: n >= 15 so the confirmatory analysis PROCEEDS, with reduced power "
          f"reported (target was 25).\n")

    # ----------------------------------------------------------- the ceiling
    a = np.array([r["ref_lidar_L"] for r in rows])
    tp = [r for r in rows if r["ref_tape_L"] is not None]
    ta, tb = (np.array([r["ref_lidar_L"] for r in tp]),
              np.array([r["ref_tape_L"] for r in tp]))
    ceil_rho = spearmanr(ta, tb).correlation
    ceil_p, ceil_how = perm_p(ta, tb)
    print("=" * 78)
    print("THE CEILING -- how well the two independent references agree with each other")
    print("=" * 78)
    print(f"  LiDAR height-field  vs  field tape envelope   n={len(tp)}  "
          f"rho={ceil_rho:.3f}  p={ceil_p:.4g} ({ceil_how})")
    print("  No image method can be expected to beat this against either reference.\n")

    # --------------------------------------------------- every method variant
    variants = sorted({k[4:-2] for r in rows for k in r
                       if k.startswith("vol_") and k.endswith("_L")})
    results = []
    for v in variants:
        col = f"vol_{v}_L"
        vals = [r.get(col) for r in rows]
        ok = [i for i, x in enumerate(vals) if x is not None and np.isfinite(x)]
        if len(ok) < 8:
            continue
        x = np.array([vals[i] for i in ok])
        for refname, refcol in [("LiDAR", "ref_lidar_L"), ("tape", "ref_tape_L")]:
            y = np.array([rows[i][refcol] for i in ok], dtype=float)
            m = np.isfinite(y)
            if m.sum() < 8:
                continue
            rho = spearmanr(x[m], y[m]).correlation
            pe = pearsonr(np.log(np.clip(x[m], 1e-6, None)), np.log(y[m]))[0]
            p, how = perm_p(x[m], y[m])
            results.append({
                "variant": v, "reference": refname, "n": int(m.sum()),
                "spearman": round(float(rho), 4), "p": float(p),
                "pearson_log": round(float(pe), 4),
                "median_ratio": round(float(np.median(x[m] / y[m])), 4),
                "band": band(rho, p),
            })

    # comparator: depth-free coverage area (S7)
    for seg in ("hsv", "support_contrast", "sam2"):
        col = f"area_{seg}_cm2"
        vals = [r.get(col) for r in rows]
        ok = [i for i, x in enumerate(vals) if x is not None]
        if len(ok) < 8:
            continue
        x = np.array([vals[i] for i in ok])
        for refname, refcol in [("LiDAR", "ref_lidar_L"), ("tape", "ref_tape_L")]:
            y = np.array([rows[i][refcol] for i in ok], dtype=float)
            m = np.isfinite(y)
            rho = spearmanr(x[m], y[m]).correlation
            p, how = perm_p(x[m], y[m])
            results.append({
                "variant": f"AREA-ONLY_{seg}", "reference": refname,
                "n": int(m.sum()), "spearman": round(float(rho), 4), "p": float(p),
                "pearson_log": round(float(pearsonr(
                    np.log(x[m]), np.log(y[m]))[0]), 4),
                "median_ratio": None, "band": band(rho, p),
            })

    # ------------------------------------------------------------- reporting
    PRIMARY = "metric3d_hsv_support"
    print("=" * 78)
    print("PRIMARY TEST (§4.1, run once): metric3d + hsv + support anchor")
    print("=" * 78)
    for r in results:
        if r["variant"] == PRIMARY:
            print(f"  vs {r['reference']:6} n={r['n']:>3}  rho={r['spearman']:>7.3f}  "
                  f"p={r['p']:<10.4g} log-Pearson={r['pearson_log']:>6.3f}  "
                  f"-> {r['band']}")

    print("\n" + "=" * 78)
    print("ALL METHOD VARIANTS, ranked by Spearman vs the LiDAR reference")
    print("=" * 78)
    print(f"{'variant':34}{'n':>4}{'rho':>8}{'p':>11}{'logPear':>9}"
          f"{'med ratio':>11}  band")
    print("-" * 84)
    for r in sorted([x for x in results if x["reference"] == "LiDAR"],
                    key=lambda z: -z["spearman"]):
        mr = f"{r['median_ratio']:.2f}" if r["median_ratio"] else "--"
        star = " *" if r["variant"] == PRIMARY else ""
        print(f"{r['variant']+star:34}{r['n']:>4}{r['spearman']:>8.3f}"
              f"{r['p']:>11.4g}{r['pearson_log']:>9.3f}{mr:>11}  {r['band']}")

    print(f"\n{'variant':34}{'n':>4}{'rho':>8}{'p':>11}  band   "
          f"(vs the FIELD TAPE reference)")
    print("-" * 84)
    for r in sorted([x for x in results if x["reference"] == "tape"],
                    key=lambda z: -z["spearman"]):
        star = " *" if r["variant"] == PRIMARY else ""
        print(f"{r['variant']+star:34}{r['n']:>4}{r['spearman']:>8.3f}"
              f"{r['p']:>11.4g}  {r['band']}")

    # S5 headline = the MINIMUM across variants, pre-specified
    lid = [x for x in results if x["reference"] == "LiDAR"
           and not x["variant"].startswith("AREA")]
    worst = min(lid, key=lambda z: z["spearman"])
    best = max(lid, key=lambda z: z["spearman"])
    print("\n" + "=" * 78)
    print("S5 ROBUSTNESS -- the pre-specified headline is the MINIMUM, not the best")
    print("=" * 78)
    print(f"  worst variant : {worst['variant']:32} rho={worst['spearman']:.3f}"
          f"  -> {worst['band']}")
    print(f"  best variant  : {best['variant']:32} rho={best['spearman']:.3f}"
          f"  -> {best['band']}")
    print(f"  spread across {len(lid)} variants: "
          f"{best['spearman']-worst['spearman']:.3f}")

    (OUT / "scores.json").write_text(json.dumps(
        {"n": n, "ceiling_rho": round(float(ceil_rho), 4), "ceiling_p": ceil_p,
         "rho_critical": round(rho_crit(n), 4), "primary": PRIMARY,
         "results": results, "subjects": rows}, indent=2))
    with (OUT / "scores.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    print(f"\n-> {OUT/'scores.json'}, {OUT/'scores.csv'}")


if __name__ == "__main__":
    main()
