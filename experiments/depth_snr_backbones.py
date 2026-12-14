#!/usr/bin/env python3
"""Is the 5.25 cm depth noise floor a property of Metric3D, or of monocular depth?

WHY THIS RUNS NOW. The 2026-08-29 field diagnosis concluded that the binding
constraint on this project is the DEPTH channel: measured ground-plane flatness
(p90) had a median of 5.25 cm against a canopy signal of 10.3 cm, so SNR is about
2 and often below 1. Every downstream improvement -- anchors, segmentation,
references, volume operators -- sat underneath a limit none of them could move.

That diagnosis was measured on ONE depth model. The 2026-08-31 seventeen-pipeline
benchmark then found that swapping Metric3D for ZoeDepth is worth +0.22 rho, the
largest single-stage gain the project has recorded. Those two statements are in
tension. If the noise floor is a fact about monocular depth at this geometry, the
backbone should not matter much and ZoeDepth's gain must come from somewhere else.
If the noise floor is a fact about Metric3D specifically, then the constraint is
softer than 08-29 claimed and the single-image route has headroom left in it.

The measurement decides between those. Nothing new is computed on the image side:
`spread_<backbone>` (p90 of |depth - fitted support plane| after the metric
anchor, in cm) and `meanh_<backbone>` (mean canopy height over the mask, in cm)
were already recorded per subject per backbone by pipeline_benchmark.py. What is
added here is the LiDAR truth to score them against -- the true mean canopy height
of the same plant, recomputed with the frozen isolation used by the reference.

WHAT EACH COLUMN MEANS
  noise p90    the depth model's own flatness error on ground that is flat. This
               is mask-free and reference-free: it is the model disagreeing with
               itself, so it is the cleanest available noise estimate.
  signal       LiDAR mean canopy height over the plant footprint (cm).
  SNR          signal / noise, per subject, then the median. This is the 08-29
               number, now computed per backbone.
  read ratio   image mean height / LiDAR mean height. Below 1 means the model
               under-reads canopy height. NOTE this one is confounded by the mask:
               HSV over-covers by ~11x on crops, so the image mean is dragged
               towards zero by ground pixels. Read it as a joint depth+mask
               statistic, not as pure depth error. The noise p90 is not confounded
               that way, which is why it carries the argument.
  rho          Spearman of image mean height against LiDAR mean height across
               subjects. Asks whether the depth channel ORDERS plants correctly,
               which is what the dosing task actually needs.

PART 2 asks the causal question the table above cannot. Across backbones the
noise floor and the score turn out to be ANTI-correlated, which already argues
that flatness p90 is not the limiting quantity. So the per-subject version is
run: within each backbone, does the plant whose depth map is noisier get the
worse volume estimate? And is that separable from the plant simply being small?
The two are entangled, because noise/signal has the plant's height in its
denominator, so a partial Spearman controlling for the true height is reported
alongside the raw one. Error is |log fold error| after the same leave-one-out
geometric calibration the benchmark uses, imported from benchmark_metrics so the
two files cannot drift apart.

Writes results/dataset/depth_snr_backbones.{json,md,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy import stats


from benchmark_metrics import E2, REF, loo_scale
from volume_operators import CELL_M, isolate

BACKBONES = ["metric3d", "dav2_indoor", "dav2_outdoor", "zoedepth"]
# the HSV+support stack for each backbone, so only the depth stage differs
STACK = {"metric3d": "M3D-HSV-SUP", "dav2_indoor": "DAV2I-HSV-SUP",
         "dav2_outdoor": "DAV2O-HSV-SUP", "zoedepth": "ZOE-HSV-SUP"}
NICE = {"metric3d": "Metric3D v2 (incumbent)",
        "dav2_indoor": "DAv2 metric-indoor-S",
        "dav2_outdoor": "DAv2 metric-outdoor-L",
        "zoedepth": "ZoeDepth NYU-KITTI"}


def lidar_truth(scan_dir: str) -> dict | None:
    """True mean canopy height and footprint from the frozen LiDAR isolation."""
    d = Path(scan_dir)
    obj = d / "export_refined.obj"
    if not obj.exists():
        obj = d / "export.obj"
    if not obj.exists():
        return None
    iso = isolate(trimesh.load(obj, force="mesh"), d)
    if iso is None:
        return None
    hs = np.clip(iso["top"][iso["plant"]], 0, None)
    return {"lidar_mean_h_cm": round(float(hs.mean()) * 100, 2),
            "lidar_max_h_cm": round(float(hs.max()) * 100, 2),
            "lidar_footprint_cm2": round(float(iso["plant"].sum())
                                         * (CELL_M * 100) ** 2, 1)}


def boot_ci(x, y, n=5000, seed=0):
    """Bootstrap CI on Spearman rho, resampling subjects."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) < 3 or len(set(y[i])) < 3:
            continue
        out.append(stats.spearmanr(x[i], y[i]).statistic)
    out = np.array([v for v in out if np.isfinite(v)])
    if out.size < 100:
        return None, None
    return round(float(np.percentile(out, 2.5)), 3), \
        round(float(np.percentile(out, 97.5)), 3)


def partial_spearman(a, b, c):
    """Spearman partial correlation of a and b with c held constant."""
    ra, rb, rc = (stats.rankdata(np.asarray(v, float)) for v in (a, b, c))
    rab, rac, rbc = (float(np.corrcoef(x, y)[0, 1]) for x, y in
                     ((ra, rb), (ra, rc), (rb, rc)))
    den = np.sqrt((1 - rac ** 2) * (1 - rbc ** 2))
    if den <= 0:
        return None, None
    r = (rab - rac * rbc) / den
    n = len(ra)
    t = r * np.sqrt((n - 3) / max(1 - r ** 2, 1e-12))
    return round(float(r), 3), round(float(2 * stats.t.sf(abs(t), n - 3)), 4)


def error_drivers(rows):
    """PART 2: is the volume error driven by depth noise, or by plant size?

    One error per subject: the median |log fold error| over the four backbones,
    so each subject counts once. Pooling backbone-subject pairs would quadruple
    n without quadrupling the information and make every p-value optimistic.
    """
    raw = json.load(open("results/benchmark/track1_raw.json"))
    sel = [r for r in raw if r["environment"] == "field"
           and (r["session"], r["label"].lower()) not in E2 and r.get(REF)]
    snr = {x["subject_id"]: x for x in rows}

    per: dict = {}
    for b, stack in STACK.items():
        pred = loo_scale(sel, f"raw_{stack}")
        for r in sel:
            sid = r["subject_id"]
            s = snr.get(sid)
            pv, av = pred.get(sid), r[REF]
            if not s or s.get(f"noise_{b}_cm") is None:
                continue
            if not pv or not av or pv <= 0 or av <= 0:
                continue
            d = per.setdefault(sid, {"err": [], "noise": [],
                                     "sig": s["lidar_mean_h_cm"],
                                     "cls": r["subject_class"]})
            d["err"].append(abs(np.log(pv / av)))
            d["noise"].append(s[f"noise_{b}_cm"])

    ids = sorted(per)
    if len(ids) < 8:
        return None
    err = np.array([np.median(per[k]["err"]) for k in ids])
    noise = np.array([np.median(per[k]["noise"]) for k in ids])
    sig = np.array([per[k]["sig"] for k in ids])

    def sp(v):
        r = stats.spearmanr(v, err)
        return round(float(r.statistic), 3), round(float(r.pvalue), 4)

    o = np.argsort(sig)
    k = len(ids) // 3
    mw = stats.mannwhitneyu(err[o[:k]], err[o[-k:]])
    return {
        "n_subjects": len(ids),
        "error": "median |log fold error| over the 4 backbones, LOO-calibrated",
        "rho_noise_cm": sp(noise),
        "rho_inv_signal": sp(1 / sig),
        "rho_noise_over_signal": sp(noise / sig),
        "partial_noise_given_signal": partial_spearman(noise, err, sig),
        "partial_noise_over_signal_given_signal":
            partial_spearman(noise / sig, err, sig),
        "partial_inv_signal_given_noise_over_signal":
            partial_spearman(1 / sig, err, noise / sig),
        "tertiles": {
            "n_per_tertile": k,
            "small_median_h_cm": round(float(np.median(sig[o[:k]])), 1),
            "small_median_fold": round(float(np.exp(np.median(err[o[:k]]))), 2),
            "large_median_h_cm": round(float(np.median(sig[o[-k:]])), 1),
            "large_median_fold": round(float(np.exp(np.median(err[o[-k:]]))), 2),
            "mannwhitney_p": round(float(mw.pvalue), 4),
        },
    }


def main() -> None:
    raw = json.load(open("results/benchmark/track1_raw.json"))
    inv = {r["subject_id"]: r for r in
           json.load(open("results/dataset/inventory.json"))}

    field = [r for r in raw if r["session"] in ("S4", "S5")
             and r["subject_class"] in ("crop", "weed")]
    print(f"{len(field)} field subjects | {len(BACKBONES)} backbones\n", flush=True)

    rows = []
    for r in field:
        sid = r["subject_id"]
        src = inv.get(sid)
        if not src or not src.get("scan_dir"):
            continue
        try:
            t = lidar_truth(src["scan_dir"])
        except Exception as e:
            print(f"  {sid}: LiDAR isolation FAILED {e}", flush=True)
            continue
        if t is None:
            continue
        rec = {"subject_id": sid, "session": r["session"],
               "subject_class": r["subject_class"], "label": r["label"],
               "H_m": r["H_m"], "ref_heightfield_L": r["ref_heightfield_L"], **t}
        for b in BACKBONES:
            sp, mh = r.get(f"spread_{b}"), r.get(f"meanh_{b}")
            rec[f"noise_{b}_cm"] = sp
            rec[f"meanh_{b}_cm"] = mh
            rec[f"snr_{b}"] = (round(t["lidar_mean_h_cm"] / sp, 3)
                               if sp else None)
            rec[f"read_{b}"] = (round(mh / t["lidar_mean_h_cm"], 3)
                                if mh is not None and t["lidar_mean_h_cm"] else None)
        rows.append(rec)
        print(f"  {sid:8s} {r['subject_class']:5s} lidar_h={t['lidar_mean_h_cm']:6.2f} cm  "
              + "  ".join(f"{b[:4]}:n={rec[f'noise_{b}_cm']:5.2f}/snr={rec[f'snr_{b}']:5.2f}"
                          for b in BACKBONES), flush=True)

    if not rows:
        print("no rows")
        return

    truth = [x["lidar_mean_h_cm"] for x in rows]
    summary = []
    for b in BACKBONES:
        noise = [x[f"noise_{b}_cm"] for x in rows if x[f"noise_{b}_cm"] is not None]
        snr = [x[f"snr_{b}"] for x in rows if x[f"snr_{b}"] is not None]
        read = [x[f"read_{b}"] for x in rows if x[f"read_{b}"] is not None]
        pair = [(x[f"meanh_{b}_cm"], x["lidar_mean_h_cm"]) for x in rows
                if x[f"meanh_{b}_cm"] is not None]
        rho = stats.spearmanr([p[0] for p in pair], [p[1] for p in pair])
        lo, hi = boot_ci([p[0] for p in pair], [p[1] for p in pair])
        summary.append({
            "backbone": b, "n": len(noise),
            "noise_p90_median_cm": round(float(np.median(noise)), 2),
            "noise_p90_iqr_cm": [round(float(np.percentile(noise, 25)), 2),
                                 round(float(np.percentile(noise, 75)), 2)],
            "snr_median": round(float(np.median(snr)), 2),
            "frac_snr_below_1": round(float(np.mean(np.array(snr) < 1)), 3),
            "read_ratio_median": round(float(np.median(read)), 3),
            "rho_meanh_vs_lidar": round(float(rho.statistic), 3),
            "rho_p": round(float(rho.pvalue), 4),
            "rho_ci": [lo, hi],
        })

    drivers = error_drivers(rows)

    out = {"n_subjects": len(rows),
           "lidar_mean_h_median_cm": round(float(np.median(truth)), 2),
           "lidar_mean_h_range_cm": [round(float(min(truth)), 2),
                                     round(float(max(truth)), 2)],
           "backbones": summary,
           "error_drivers": drivers}

    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    json.dump({"summary": out, "per_subject": rows},
              open("results/dataset/depth_snr_backbones.json", "w"), indent=1)
    cols = list(rows[0])
    with open("results/dataset/depth_snr_backbones.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    L = ["# Depth noise floor by backbone -- is 5.25 cm a Metric3D fact or a monocular fact?",
         "",
         f"Field subjects only (S4+S5, crop+weed), n = {len(rows)}. "
         f"LiDAR mean canopy height: median {out['lidar_mean_h_median_cm']} cm "
         f"(range {out['lidar_mean_h_range_cm'][0]}-{out['lidar_mean_h_range_cm'][1]}).",
         "",
         "| backbone | noise p90 (cm) | IQR | SNR | frac SNR<1 | read ratio | rho vs LiDAR h | 95% CI |",
         "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {NICE[s['backbone']]} | **{s['noise_p90_median_cm']}** | "
                 f"{s['noise_p90_iqr_cm'][0]}-{s['noise_p90_iqr_cm'][1]} | "
                 f"{s['snr_median']} | {s['frac_snr_below_1']} | "
                 f"{s['read_ratio_median']} | {s['rho_meanh_vs_lidar']} "
                 f"(p={s['rho_p']}) | [{s['rho_ci'][0]}, {s['rho_ci'][1]}] |")
    if drivers:
        d = drivers
        t = d["tertiles"]
        L += ["",
              "## Part 2 -- what actually drives the error?",
              "",
              f"One point per subject (n = {d['n_subjects']}): error is the median "
              "absolute log fold error over the four backbones, after the "
              "benchmark's own "
              "leave-one-out calibration, so each plant counts once.",
              "",
              "| predictor of the fold error | rho | p |",
              "|---|---|---|",
              f"| depth noise p90 (cm) | {d['rho_noise_cm'][0]} | {d['rho_noise_cm'][1]} |",
              f"| 1 / true canopy height | {d['rho_inv_signal'][0]} | {d['rho_inv_signal'][1]} |",
              f"| noise / signal | {d['rho_noise_over_signal'][0]} | {d['rho_noise_over_signal'][1]} |",
              f"| noise, holding true height constant | "
              f"{d['partial_noise_given_signal'][0]} | {d['partial_noise_given_signal'][1]} |",
              f"| noise/signal, holding true height constant | "
              f"{d['partial_noise_over_signal_given_signal'][0]} | "
              f"{d['partial_noise_over_signal_given_signal'][1]} |",
              f"| 1/height, holding noise/signal constant | "
              f"{d['partial_inv_signal_given_noise_over_signal'][0]} | "
              f"{d['partial_inv_signal_given_noise_over_signal'][1]} |",
              "",
              f"Smallest third of plants (median {t['small_median_h_cm']} cm tall): "
              f"**{t['small_median_fold']}x** median fold error. "
              f"Largest third (median {t['large_median_h_cm']} cm): "
              f"**{t['large_median_fold']}x**. Mann-Whitney p = {t['mannwhitney_p']}.",
              ]
    Path("results/dataset/depth_snr_backbones.md").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
