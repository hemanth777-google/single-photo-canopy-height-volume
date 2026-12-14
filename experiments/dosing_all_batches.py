#!/usr/bin/env python3
"""EXPLORATORY: the deployment question, on every real plant this project has.

WHY THIS EXISTS. The pre-registered test asked whether single-image volume RANKS
plants in the same order as the reference. It failed (rho=0.325, p=0.18). But
ranking was only ever a proxy: the robot does not rank plants, it decides how much
herbicide to put on each one. That is a different quantity with a different error
metric, and it is worth measuring directly rather than inferring from a rank
correlation.

THE METRIC. Normalise both predicted and true size to their own mean, so only the
RELATIVE pattern matters (the project has established repeatedly that absolute
litres are not trustworthy). Then per plant:

    error using the prediction   |v_pred/mean(v_pred)  -  v_true/mean(v_true)|
    error using a flat rate      |1                    -  v_true/mean(v_true)|

Flat rate is the real-world baseline: spray every plant the same. The question is
whether the prediction beats it, PER PLANT, which makes each plant its own control
and gives a paired test far more powerful than bootstrapping an aggregate.

CONSISTENCY IS THE WHOLE POINT OF THIS SCRIPT. The 0817 field batch and the indoor
pilot were computed with the SUPPORT anchor, the new 19 with either. Pooling a
median-anchor result for one batch against support-anchor results for the others
would be a comparison between batches AND between methods at the same time, and
the difference could belong to either. So every batch is recomputed here from its
original photograph with the SAME variant, and both anchors are reported.

Which anchor to prefer was decided by a separate analysis, not by this one:
`newdata_precision.py` found the median anchor beats the support anchor in 6 of 6
independent pairings on both references (sign test p=0.031 each), because a field
scene has no support surface for `select_support` to find.

Writes results/newdata/dosing_all_batches.{json,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import binomtest, wilcoxon

from canopy_volume import anchor_and_measure
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX
from reconstruct_volume import get_metric3d_depth, segment_plant
from support_surface_anchor import anchor_and_measure_support

Image.MAX_IMAGE_PIXELS = None
OUT = Path("results/newdata")
CACHE = Path("results/depth_cache")
LONG_PX = 1920
RNG = np.random.default_rng(0)


def volume(photo: Path, H: float, key: str, anchor: str):
    im = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    w, h = im.size
    s = LONG_PX / max(w, h)
    rgb = np.asarray(im.resize((round(w * s), round(h * s)), Image.LANCZOS))
    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX

    f = CACHE / f"{key}_m3d.npy"
    if f.exists():
        depth = np.load(f)
    else:
        depth = get_metric3d_depth(rgb, fx)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, depth)

    mask = segment_plant(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)).astype(bool)
    fn = anchor_and_measure_support if anchor == "support" else anchor_and_measure
    res, _, _ = fn(depth, mask, H, fx, fx)
    return res["volume_cm3"] / 1000.0


def batches(anchor: str):
    out = {}

    sc = json.loads((OUT / "scores.json").read_text())["subjects"]
    out["new 19 (field, 2026-08-22/23)"] = [
        (r["id"], r[f"vol_metric3d_hsv_{anchor}_L"], r["ref_lidar_L"]) for r in sc]

    rows = []
    for r in json.loads(Path("results/realworld/photos.json").read_text())["rows"]:
        if not r.get("lidar_plant_L"):
            continue
        p = Path("Real World data") / r["photo"]
        if not p.exists():
            continue
        rows.append((r["photo"], volume(p, 1.0, f"rwphoto_{p.stem}", anchor),
                     r["lidar_plant_L"]))
    out["0817 field 10"] = rows

    rows = []
    for r in json.loads(Path("results/realworld/combined_n15.json").read_text())["rows"]:
        if r["set"] != "indoor":
            continue
        p = Path("Fixed Height Images") / r["photo"]
        if not p.exists():
            continue
        rows.append((r["photo"], volume(p, 1.0, f"ind_{p.stem}", anchor), r["lidar_L"]))
    out["indoor 5"] = rows
    return out


def errs(pred, true):
    p = np.asarray(pred, float); t = np.asarray(true, float)
    p, t = p / p.mean(), t / t.mean()
    return np.abs(p - t), np.abs(1 - t)


def main() -> None:
    report = {}
    for anchor in ("support", "median"):
        print(f"\n{'=' * 72}\n{anchor.upper()} anchor, identical pipeline on every "
              f"batch\n{'=' * 72}")
        print(f"{'batch':32}{'n':>4}{'wins':>9}{'reduction':>12}{'p':>9}")
        print("-" * 66)
        allp, allf, per = [], [], {}
        for name, rows in batches(anchor).items():
            pr = np.array([r[1] for r in rows], float)
            tr = np.array([r[2] for r in rows], float)
            m = np.isfinite(pr) & np.isfinite(tr)
            ep, ef = errs(pr[m], tr[m])
            red = (ef.mean() - ep.mean()) / ef.mean() * 100
            p = wilcoxon(ep, ef, alternative="less").pvalue
            print(f"{name:32}{m.sum():>4}{int((ep < ef).sum()):>6}/{m.sum():<3}"
                  f"{red:>11.1f}%{p:>9.4f}")
            per[name] = {"n": int(m.sum()), "wins": int((ep < ef).sum()),
                         "reduction_pct": round(float(red), 2), "p": float(p)}
            allp.append(ep); allf.append(ef)

        ep, ef = np.concatenate(allp), np.concatenate(allf)
        n, w = len(ep), int((ep < ef).sum())
        red = (ef.mean() - ep.mean()) / ef.mean() * 100
        boot = [(ef[i].mean() - ep[i].mean()) / ef[i].mean() * 100
                for i in (RNG.integers(0, n, n) for _ in range(20000))]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        pw = wilcoxon(ep, ef, alternative="less").pvalue
        ps = binomtest(w, n, 0.5, alternative="greater").pvalue
        print("-" * 66)
        print(f"{'POOLED':32}{n:>4}{w:>6}/{n:<3}{red:>11.1f}%{pw:>9.4f}")
        print(f"  sign test p={ps:.4f}   95% CI [{lo:.1f}%, {hi:.1f}%]  "
              f"{'EXCLUDES ZERO' if lo > 0 else 'includes zero'}")
        report[anchor] = {"per_batch": per, "pooled": {
            "n": n, "wins": w, "reduction_pct": round(float(red), 2),
            "wilcoxon_p": float(pw), "sign_p": float(ps),
            "ci95": [round(float(lo), 2), round(float(hi), 2)]}}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dosing_all_batches.json").write_text(json.dumps(report, indent=2))
    with (OUT / "dosing_all_batches.csv").open("w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["anchor", "batch", "n", "wins", "reduction_pct", "p"])
        for a, d in report.items():
            for b, v in d["per_batch"].items():
                w_.writerow([a, b, v["n"], v["wins"], v["reduction_pct"], v["p"]])
            p = d["pooled"]
            w_.writerow([a, "POOLED", p["n"], p["wins"], p["reduction_pct"],
                         p["wilcoxon_p"]])
    print(f"\n-> {OUT/'dosing_all_batches.json'}")


if __name__ == "__main__":
    main()
