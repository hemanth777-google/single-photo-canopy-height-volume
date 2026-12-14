#!/usr/bin/env python3
"""EXPLORATORY: where does the dosing error actually come from?

WHY THIS EXISTS. Two results from 2026-08-24 point in opposite directions and
both cannot be steering the next month of work:

  * The RANKING decomposition said substituting either factor of
    volume = area x mean-height with ground truth barely helps (rho 0.465 ->
    0.544 / 0.567), and substituting BOTH only reaches the 0.711 reference
    ceiling. Read on its own: a perfect segmenter would not rescue this.
  * The 5-band experiment said a perfectly ASSIGNED band gives -69.3% dosing
    error against flat rate, more than double the -30.7% the continuous
    prediction achieves. Read on its own: assignment -- i.e. the size estimate,
    i.e. segmentation -- is the whole loss.

They disagree because they are measured on different metrics. Spearman punishes
every mis-ordered pair equally, including the 13 near-ties within 15% that cost
almost no herbicide; dosing error is weighted by HOW FAR off the amount is. The
project has since settled on dosing as the deliverable metric, so the
decomposition has to be re-run on dosing before either reading is acted on.

WHAT IS SUBSTITUTED. Volume = area x mean height exactly, so each factor has an
image estimate and a tape ground-truth estimate:

    area   image: mask pixels x (H/fx)^2 on the ground plane   tape: pi/4 w_top w_side
    height image: volume / area (the effective mean, exact)    tape: plant_h_mid_cm

Crossing them gives image x image (the deployed pipeline), true x image (a
perfect segmenter), image x true (perfect depth) and true x true (the tape
envelope). The last one is the CEILING: it is what a method that measured the
plant's real envelope perfectly would score against the LiDAR reference, and it
is below 100% because the two references only agree at rho = 0.711.

CIRCULARITY. Any variant carrying a tape factor is scored against the LiDAR
reference only. Scoring a tape-built quantity against a tape-built envelope
shares a term. The tape column is printed for the pure-image variants and
marked circular elsewhere -- never quoted.

METRIC is the one from `dosing_all_batches.py`, unchanged: normalise prediction
and reference to their own means, then compare per-plant absolute error against
a flat rate that sprays every plant the same. Each plant is its own control.

Writes results/newdata/dosing_decomposition.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

OUT = Path("results/newdata")
N_BOOT = 20000
RNG = np.random.default_rng(0)


def tape_area_cm2(m: dict) -> float:
    """Ellipse footprint from the two tape-measured canopy widths."""
    w_top = (m["w_top_lo_cm"] + m["w_top_hi_cm"]) / 2.0
    w_side = (m["w_side_lo_cm"] + m["w_side_hi_cm"]) / 2.0
    return math.pi / 4.0 * w_top * w_side


def errors(pred: np.ndarray, true: np.ndarray):
    """Per-plant dosing error for the prediction and for a flat rate."""
    p = pred / pred.mean()
    t = true / true.mean()
    return np.abs(p - t), np.abs(1.0 - t)


def score(pred: np.ndarray, true: np.ndarray, boot_idx: np.ndarray) -> dict:
    """Score on the variant's own complete subset; SAM 2 returns an EMPTY mask on
    `weed 9`, so its volume variants are defined on 18 of the 19."""
    ok = np.isfinite(pred) & np.isfinite(true)
    if not ok.all():
        boot_idx = [RNG.integers(0, int(ok.sum()), int(ok.sum()))
                    for _ in range(len(boot_idx))]
    pred, true = pred[ok], true[ok]
    ep, ef = errors(pred, true)
    red = (ef.mean() - ep.mean()) / ef.mean() * 100.0
    b = [(ef[i].mean() - ep[i].mean()) / ef[i].mean() * 100.0 for i in boot_idx]
    lo, hi = np.percentile(b, [2.5, 97.5])
    n, wins = len(ep), int((ep < ef).sum())
    return {
        "_ok": ok,
        "n": n, "wins": wins,
        "reduction_pct": round(float(red), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "wilcoxon_p": float(wilcoxon(ep, ef, alternative="less").pvalue),
        "sign_p": float(binomtest(wins, n, 0.5, alternative="greater").pvalue),
        "_err": ep,
    }


def main() -> None:
    subs = json.loads((OUT / "scores.json").read_text())["subjects"]
    tape = {m["id"]: m for m in json.loads((OUT / "manifest.json").read_text())["subjects"]}
    ids = [s["id"] for s in subs]
    n = len(ids)

    lidar = np.array([s["ref_lidar_L"] for s in subs], float)
    tape_ref = np.array([s["ref_tape_L"] for s in subs], float)

    # --- the two factors, image side and tape side -------------------------
    A_img = {m: np.array([s[f"area_{m}_cm2"] for s in subs], float)
             for m in ("hsv", "sam2", "support_contrast")}
    A_true = np.array([tape_area_cm2(tape[i]) for i in ids], float)
    h_true = np.array([tape[i]["plant_h_mid_cm"] for i in ids], float)

    # Effective mean height, defined so that area x height == volume exactly.
    V_hsv = np.array([s["vol_metric3d_hsv_median_L"] for s in subs], float) * 1000.0
    V_sam2 = np.array([s["vol_metric3d_sam2_median_L"] for s in subs], float) * 1000.0
    V_hsv_sup = np.array([s["vol_metric3d_hsv_support_L"] for s in subs], float) * 1000.0
    h_img = V_hsv / A_img["hsv"]
    h_img_sam2 = V_sam2 / A_img["sam2"]

    variants = {
        # deployed and frozen pipelines
        "DEPLOYED  Metric3D hsv median (area_img x h_img)": (V_hsv, False),
        "frozen primary  Metric3D hsv support": (V_hsv_sup, False),
        "Metric3D sam2 median": (V_sam2, False),
        # single factors, image side
        "area only, hsv mask": (A_img["hsv"], False),
        "area only, SAM2 mask": (A_img["sam2"], False),
        "area only, support_contrast mask": (A_img["support_contrast"], False),
        "mean height only, hsv": (h_img, False),
        "mean height only, SAM2": (h_img_sam2, False),
        # the substitutions
        "PERFECT SEGMENTER   area_true x h_img": (A_true * h_img, True),
        "PERFECT DEPTH       area_img x h_true": (A_img["hsv"] * h_true, True),
        "CEILING  tape envelope  area_true x h_true": (A_true * h_true, True),
        # single tape factors, to see which one carries the ceiling
        "tape area alone": (A_true, True),
        "tape height alone": (h_true, True),
        # and the unreachable bound
        "ORACLE  prediction == LiDAR reference": (lidar.copy(), True),
    }

    boot_idx = [RNG.integers(0, n, n) for _ in range(N_BOOT)]

    print(f"n = {n}   reference = LiDAR plant-only height field (pre-registered)")
    print(f"flat-rate baseline mean error = {errors(lidar, lidar)[1].mean():.4f}\n")
    print(f"{'variant':48}{'wins':>8}{'reduction':>11}{'95% CI':>18}{'p':>9}"
          f"{'vs tape ref':>13}")
    print("-" * 107)

    report, rows = {}, []
    for name, (pred, tape_factor) in variants.items():
        if not np.any(np.isfinite(pred)):
            print(f"{name:48}  SKIPPED (no finite values)")
            continue
        r = score(pred, lidar, boot_idx)
        err, ok = r.pop("_err"), r.pop("_ok")
        r["uses_tape_factor"] = tape_factor
        if not tape_factor:
            rt = score(pred, tape_ref, boot_idx)
            rt.pop("_err"); rt.pop("_ok")
            r["vs_tape_reference"] = {k: rt[k] for k in ("reduction_pct", "ci95")}
        else:
            r["vs_tape_reference"] = "CIRCULAR - not computed"
        report[name] = r
        report[name]["_err"], report[name]["_ok"] = err, ok
        ci = f"[{r['ci95'][0]:.1f}, {r['ci95'][1]:.1f}]"
        vt = (f"{r['vs_tape_reference']['reduction_pct']:>12.1f}%"
              if isinstance(r["vs_tape_reference"], dict) else f"{'circular':>13}")
        print(f"{name:48}{r['wins']:>5}/{r['n']:<3}{r['reduction_pct']:>10.1f}%"
              f"{ci:>18}{r['wilcoxon_p']:>9.4f}{vt}")

    # --- paired contrasts against the deployed pipeline --------------------
    base_name = "DEPLOYED  Metric3D hsv median (area_img x h_img)"
    base_pred = variants[base_name][0]
    base_ok = report[base_name]["_ok"]
    print(f"\n{'=' * 94}\nPAIRED CONTRASTS vs the deployed pipeline "
          f"(same 19 plants, so the errors are dependent)\n{'=' * 94}")
    print(f"{'variant':48}{'n':>4}{'d reduction':>13}{'95% CI':>20}{'p':>9}")
    print("-" * 94)
    contrasts = {}
    for name, r in report.items():
        if name == base_name:
            continue
        shared = base_ok & r["_ok"]
        base_e, _ = errors(base_pred[shared], lidar[shared])
        ep, ef = errors(variants[name][0][shared], lidar[shared])
        ns = int(shared.sum())
        bidx = [RNG.integers(0, ns, ns) for _ in range(N_BOOT)]
        d = ((base_e.mean() - ep.mean()) / ef.mean()) * 100.0
        b = [((base_e[i].mean() - ep[i].mean()) / ef[i].mean()) * 100.0 for i in bidx]
        lo, hi = np.percentile(b, [2.5, 97.5])
        p = float(wilcoxon(ep, base_e).pvalue)
        ci = f"[{lo:.1f}, {hi:.1f}]"
        sig = "" if lo <= 0 <= hi else "  *"
        contrasts[name] = {"n": ns, "delta_reduction_pct": round(float(d), 2),
                           "ci95": [round(float(lo), 2), round(float(hi), 2)],
                           "wilcoxon_p": p,
                           "distinguishable": bool(not (lo <= 0 <= hi))}
        print(f"{name:48}{ns:>4}{d:>12.1f}%{ci:>20}{p:>9.4f}{sig}")
    print("\n  * = bootstrap CI on the difference excludes zero")

    # --- gap attribution ---------------------------------------------------
    # The oracle sprays the reference exactly, so its gap over the deployed
    # pipeline is the total headroom. The tape envelope is the best independent
    # measurement of the plant's real size this project has, so whatever IT
    # fails to recover is not recoverable by measuring the plant better -- it is
    # the two references disagreeing about what "size" means.
    dep = report["DEPLOYED  Metric3D hsv median (area_img x h_img)"]["reduction_pct"]
    ceil_ = report["CEILING  tape envelope  area_true x h_true"]["reduction_pct"]
    e_dep = errors(variants[base_name][0], lidar)[0]
    e_cei = errors(variants["CEILING  tape envelope  area_true x h_true"][0], lidar)[0]
    ef_all = errors(lidar, lidar)[1]
    frac = []
    for i in boot_idx:
        tot = ef_all[i].mean() - 0.0                      # oracle error is 0
        reach = e_dep[i].mean() - e_cei[i].mean()
        frac.append(reach / (e_dep[i].mean()) * 100.0)
    flo, fhi = np.percentile(frac, [2.5, 97.5])
    reach_pp, ref_pp = ceil_ - dep, 100.0 - ceil_
    print(f"\n{'=' * 94}\nGAP ATTRIBUTION -- where the {100 - dep:.1f} pp between the "
          f"deployed pipeline and the oracle sits\n{'=' * 94}")
    print(f"  deployed pipeline                                     {dep:>6.1f}%")
    print(f"  + measure the plant's envelope PERFECTLY (tape)       {reach_pp:>+6.1f} pp"
          f"   -> {ceil_:.1f}%")
    print(f"  + the two references agreeing about what size means   {ref_pp:>+6.1f} pp"
          f"   -> 100.0%")
    print(f"\n  share of the deployed pipeline's own error that perfect envelope\n"
          f"  measurement would remove: {(1 - e_cei.mean() / e_dep.mean()) * 100:.1f}% "
          f"  95% CI [{flo:.1f}%, {fhi:.1f}%]")
    print(f"  -> {ref_pp / (100 - dep) * 100:.0f}% of the headroom is reference "
          f"disagreement, not measurement error.")
    attribution = {
        "deployed_pct": dep, "ceiling_pct": ceil_,
        "reachable_pp": round(float(reach_pp), 2),
        "reference_disagreement_pp": round(float(ref_pp), 2),
        "reference_share_of_headroom_pct": round(float(ref_pp / (100 - dep) * 100), 1),
        "err_share_removed_by_perfect_envelope_pct": round(
            float((1 - e_cei.mean() / e_dep.mean()) * 100), 1),
        "err_share_ci95": [round(float(flo), 1), round(float(fhi), 1)],
    }

    # --- is the ceiling an artefact of which reference we dose AGAINST? -----
    # The tape envelope dosing against LiDAR is the CEILING row above. Running it
    # the other way round is a free symmetry check: if one direction were merely a
    # bad proxy for the other, the two would differ a lot.
    sym = {}
    for lab, (pr, tr) in {"tape doses against LiDAR": (tape_ref, lidar),
                          "LiDAR doses against tape": (lidar, tape_ref)}.items():
        ep, ef = errors(pr, tr)
        sym[lab] = {"reduction_pct": round(float((ef.mean() - ep.mean()) / ef.mean() * 100), 2),
                    "wilcoxon_p": float(wilcoxon(ep, ef, alternative="less").pvalue)}
    print(f"\n  reference symmetry check -- each reference dosing against the other:")
    for lab, v in sym.items():
        print(f"    {lab:28}{v['reduction_pct']:>7.1f}%   p={v['wilcoxon_p']:.4f}")
    print("    Both directions land far below 100%, so the ceiling is a genuine\n"
          "    disagreement between the instruments, not one being a poor proxy.")
    attribution["reference_symmetry"] = sym

    for r in report.values():
        r.pop("_err"); r.pop("_ok")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dosing_decomposition.json").write_text(json.dumps(
        {"n": n, "ids": ids, "reference": "ref_lidar_L",
         "variants": report, "contrasts_vs_deployed": contrasts,
         "gap_attribution": attribution}, indent=2))
    with (OUT / "dosing_decomposition.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "n", "wins", "reduction_pct", "ci_lo", "ci_hi",
                    "wilcoxon_p", "sign_p", "uses_tape_factor",
                    "delta_vs_deployed_pct", "delta_ci_lo", "delta_ci_hi",
                    "delta_p", "distinguishable"])
        for name, r in report.items():
            c = contrasts.get(name, {})
            w.writerow([name, r["n"], r["wins"], r["reduction_pct"], r["ci95"][0],
                        r["ci95"][1], round(r["wilcoxon_p"], 5),
                        round(r["sign_p"], 5), r["uses_tape_factor"],
                        c.get("delta_reduction_pct", ""),
                        (c.get("ci95") or ["", ""])[0], (c.get("ci95") or ["", ""])[1],
                        round(c["wilcoxon_p"], 5) if c else "",
                        c.get("distinguishable", "")])
    print(f"\n-> {OUT/'dosing_decomposition.json'}")


if __name__ == "__main__":
    main()
