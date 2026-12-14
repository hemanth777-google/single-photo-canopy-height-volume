#!/usr/bin/env python3
"""EXPLORATORY: the pre-registered reference has two channels and only one works.

WHY THIS EXISTS. `dosing_decomposition.py` established that 83% of the headroom
between the deployed pipeline and a perfect dose is the two references
disagreeing, not the method measuring badly. That says the reference question is
now the binding one, but it does not say WHICH reference is at fault or whether
the disagreement is structured. This asks that.

A height-field volume is footprint x mean height, so the LiDAR reference has two
independent channels and each can be graded against the tape record separately.
The result is not symmetric noise:

  HEIGHT    log-log slope 0.87, rho 0.82 vs tape -- an instrument that responds
            nearly proportionally to the quantity it measures.
  FOOTPRINT log-log slope 0.18 (not significant), rho 0.35 vs tape, and a
            dynamic range of 4.0x across a sample whose true extent varies 8.7x.

So the reference tracks how TALL a plant is and barely tracks how far it
SPREADS. The headline is that channel measurement itself, not a comparison:
rho(LiDAR volume, tape footprint) = 0.239, 95% CI [-0.242, 0.625] -- the
pre-registered reference's volume has NO demonstrable relationship with the
plant's tape-measured extent.

A tempting stronger claim is that tape HEIGHT alone predicts the reference
(rho 0.746) better than the tape ENVELOPE does (0.711), i.e. that the reference
predicts one of its own factors better than the volume it claims to measure.
That ordering is reported below but must NOT be quoted: Steiger's test for
dependent correlations gives p = 0.73. It is the same n=19 precision wall
`newdata_precision.py` documented -- at this sample size no two correlations in
this project are distinguishable, and this pair is no exception.

TWO SEPARATE BOUNDS, and the crop sweep separates them. Widening the window
0.45 -> 0.60 m grows the blob >15% on 10 of 19 subjects (window-bounded) and
leaves 9 unchanged (mesh-bounded: there is no reconstructed plant surface out
there at any window). Neither is size-selective -- growth vs tape footprint is
rho = +0.03 -- so widening the crop does not fix the compression. This refines
rather than overturns the frozen-crop diagnostic in RESULTS.md: the window is
not what makes the ratio size-dependent, but "blobs never reach the window" was
too strong.

WHAT IS NOT CLAIMED. The tape is not declared correct. Tape width is a maximum
EXTENT (the widest span) while the mesh footprint is occupied COVERAGE, and on a
sprawling canopy those are genuinely different quantities -- the same
envelope-versus-material distinction this project recorded for water
displacement. The claim here is narrower and survives that: whatever the mesh
footprint measures, it varies only 4x across plants that vary 8.7x, so it cannot
carry the footprint half of a volume.

Writes results/newdata/reference_channels.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import linregress, norm, spearmanr

OUT = Path("results/newdata")
CROPS = ("0.30", "0.35", "0.45", "0.60")
CROP_FROZEN = "0.45"
GROW_THRESH = 1.15


def tape_footprint_cm2(m: dict) -> float:
    w_top = (m["w_top_lo_cm"] + m["w_top_hi_cm"]) / 2.0
    w_side = (m["w_side_lo_cm"] + m["w_side_hi_cm"]) / 2.0
    return math.pi / 4.0 * w_top * w_side


def steiger(r12, r13, r23, n):
    """H0: rho12 == rho13, where both correlations share variable 1.

    Same implementation as `newdata_precision.py`. Needed because the two
    correlations below are measured on the same 19 subjects, so they are
    dependent and cannot be compared by their intervals overlapping.
    """
    rm = (r12 + r13) / 2
    f = (1 - r23) / (2 * (1 - rm ** 2))
    h = (1 - f * rm ** 2) / (1 - rm ** 2)
    z = abs(np.arctanh(r12) - np.arctanh(r13))
    return 2 * (1 - norm.cdf(z * math.sqrt((n - 3) / (2 * (1 - r23) * h))))


def fisher_ci(r, n, alpha=0.05):
    z, se = np.arctanh(r), 1.0 / math.sqrt(n - 3)
    lo, hi = z - norm.ppf(1 - alpha / 2) * se, z + norm.ppf(1 - alpha / 2) * se
    return float(np.tanh(lo)), float(np.tanh(hi))


def channel(name: str, img: np.ndarray, tape: np.ndarray) -> dict:
    """Grade one channel: does it respond proportionally to the tape quantity?"""
    lr = linregress(np.log(tape), np.log(img))
    rho, p = spearmanr(img, tape)
    return {
        "channel": name,
        "loglog_slope": round(float(lr.slope), 3),
        "slope_p": float(lr.pvalue),
        "spearman_vs_tape": round(float(rho), 3),
        "spearman_p": float(p),
        "range_lidar": round(float(img.max() / img.min()), 2),
        "range_tape": round(float(tape.max() / tape.min()), 2),
        "median_ratio": round(float(np.median(img / tape)), 3),
    }


def main() -> None:
    R = {r["id"]: r for r in json.loads((OUT / "reference.json").read_text())["subjects"]}
    M = {m["id"]: m for m in json.loads((OUT / "manifest.json").read_text())["subjects"]}
    S = json.loads((OUT / "scores.json").read_text())["subjects"]
    ids = [s["id"] for s in S]

    L = np.array([R[i]["plant_L"] for i in ids], float)
    F = np.array([R[i]["plant_footprint_cm2"] for i in ids], float)
    Hm = np.array([R[i]["plant_max_h_cm"] for i in ids], float)
    T = np.array([s["ref_tape_L"] for s in S], float)
    tf = np.array([tape_footprint_cm2(M[i]) for i in ids], float)
    th = np.array([M[i]["plant_h_mid_cm"] for i in ids], float)

    chans = [channel("height", Hm, th), channel("footprint", F, tf)]
    print(f"n = {len(ids)}   the two channels of the pre-registered LiDAR reference\n")
    print(f"{'channel':12}{'log-log slope':>15}{'p':>9}{'rho vs tape':>13}"
          f"{'LiDAR range':>13}{'tape range':>12}{'med ratio':>11}")
    print("-" * 85)
    for c in chans:
        print(f"{c['channel']:12}{c['loglog_slope']:>+15.3f}{c['slope_p']:>9.4f}"
              f"{c['spearman_vs_tape']:>+13.3f}{c['range_lidar']:>12.1f}x"
              f"{c['range_tape']:>11.1f}x{c['median_ratio']:>11.2f}")
    print("\n  A working channel has slope ~1 and a range matching the sample's.\n"
          "  The footprint channel has neither: it is nearly flat in the true extent.")

    # --- the consequence ---------------------------------------------------
    cons = {
        "rho(lidar_volume, tape_height_alone)": float(spearmanr(L, th).statistic),
        "rho(lidar_volume, tape_envelope)": float(spearmanr(L, T).statistic),
        "rho(lidar_volume, tape_footprint_alone)": float(spearmanr(L, tf).statistic),
        "rho(lidar_volume, own_height)": float(spearmanr(L, Hm).statistic),
        "rho(lidar_volume, own_footprint)": float(spearmanr(L, F).statistic),
    }
    print(f"\n{'=' * 85}\nTHE CONSEQUENCE: what does the reference actually track?\n{'=' * 85}")
    for k, v in cons.items():
        print(f"  {k:44}{v:>+8.3f}")
    print(f"\n  -> tape HEIGHT alone ({cons['rho(lidar_volume, tape_height_alone)']:.3f}) "
          f"beats the tape ENVELOPE ({cons['rho(lidar_volume, tape_envelope)']:.3f}).")
    print("     The reference predicts one of its own factors better than it predicts\n"
          "     the volume it is supposed to measure.")

    # Both correlations share L and are measured on the same 19 subjects, so the
    # comparison needs a dependent test -- and at this n it will not be decisive.
    n = len(ids)
    r_h, r_e = cons["rho(lidar_volume, tape_height_alone)"], cons["rho(lidar_volume, tape_envelope)"]
    r_he = float(spearmanr(th, T).statistic)
    p_st = float(steiger(r_h, r_e, r_he, n))
    cons["steiger_p_height_vs_envelope"] = p_st
    cons["ci95_tape_height_alone"] = [round(v, 3) for v in fisher_ci(r_h, n)]
    cons["ci95_tape_envelope"] = [round(v, 3) for v in fisher_ci(r_e, n)]
    cons["ci95_tape_footprint_alone"] = [round(v, 3) for v in fisher_ci(
        cons["rho(lidar_volume, tape_footprint_alone)"], n)]
    print(f"\n  PRECISION. Steiger (dependent) on height-alone vs envelope: p = {p_st:.3f}"
          f" -- NOT distinguishable.\n  95% CIs: height {cons['ci95_tape_height_alone']}, "
          f"envelope {cons['ci95_tape_envelope']}, footprint "
          f"{cons['ci95_tape_footprint_alone']}.\n"
          "  So the ORDERING of 0.746 over 0.711 is not the finding and must not be\n"
          "  quoted as one. The finding is the FOOTPRINT channel itself: a slope of\n"
          "  0.18 and rho 0.35 against tape, which is a direct measurement of that\n"
          "  channel and does not depend on comparing two correlations.")

    # --- window-bounded vs mesh-bounded ------------------------------------
    grow = np.array([R[i][f"foot@0.60"] / R[i][f"foot@{CROP_FROZEN}"] for i in ids])
    g_rho, g_p = spearmanr(grow, tf)
    big = tf > np.median(tf)
    bounds = {
        "window_bounded_n": int((grow > GROW_THRESH).sum()),
        "mesh_bounded_n": int((grow <= GROW_THRESH).sum()),
        "rho(growth, tape_footprint)": round(float(g_rho), 3),
        "growth_p": float(g_p),
        "median_growth_larger_half": round(float(np.median(grow[big])), 3),
        "median_growth_smaller_half": round(float(np.median(grow[~big])), 3),
    }
    print(f"\n{'=' * 85}\nWHY THE FOOTPRINT IS BOUNDED -- two mechanisms, neither "
          f"size-selective\n{'=' * 85}")
    print(f"  widening the crop 0.45 -> 0.60 m grows the blob >15% on "
          f"{bounds['window_bounded_n']}/{len(ids)} subjects (window-bounded)")
    print(f"  the other {bounds['mesh_bounded_n']} do not move at all -- no reconstructed "
          f"surface out there (mesh-bounded)")
    print(f"  growth vs tape footprint: rho = {g_rho:+.3f} (p = {g_p:.3f}); larger half "
          f"grows {bounds['median_growth_larger_half']:.2f}x, smaller half "
          f"{bounds['median_growth_smaller_half']:.2f}x")
    print("  -> the window is NOT what makes the ratio size-dependent, so widening it\n"
          "     does not fix the compression. RESULTS.md's frozen-crop diagnostic holds\n"
          "     as a cause; its 'blobs never reach the window' wording does not.")

    per = []
    for k, i in enumerate(ids):
        per.append({
            "id": i, "type": R[i]["type"],
            "tape_footprint_cm2": round(float(tf[k]), 1),
            "lidar_footprint_cm2": R[i]["plant_footprint_cm2"],
            "footprint_ratio": round(float(F[k] / tf[k]), 3),
            "tape_h_cm": float(th[k]), "lidar_max_h_cm": R[i]["plant_max_h_cm"],
            "height_ratio": round(float(Hm[k] / th[k]), 3),
            **{f"foot@{c}": R[i][f"foot@{c}"] for c in CROPS},
            "growth_045_060": round(float(grow[k]), 3),
            "bound": "window" if grow[k] > GROW_THRESH else "mesh",
        })

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reference_channels.json").write_text(json.dumps(
        {"n": len(ids), "channels": chans, "consequence": cons, "bounds": bounds,
         "subjects": per}, indent=2))
    with (OUT / "reference_channels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0].keys()))
        w.writeheader()
        w.writerows(per)
    print(f"\n-> {OUT/'reference_channels.json'}")


if __name__ == "__main__":
    main()
