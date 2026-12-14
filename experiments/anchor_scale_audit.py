#!/usr/bin/env python3
"""Is the camera-height anchor helping, or is it overriding a better scale?

THE PROBLEM. results/dataset/inventory.json records camera_height_cm = 100 for
38 of 39 subjects, and matched_operator_volume.py reads it as

    H = (r.get("camera_height_cm") or 100) / 100.0

so H = 1.00 m is a NOMINAL CONSTANT, not a per-subject measurement. That would be
harmless if volume were weakly dependent on H. It is not. In the anchored
pipeline

    scale   = H / median(depth[~mask])      ->  depth_c  proportional to H
    height  = H - depth_c                   ->  height   proportional to H
    footprint = depth_c^2 / (fx fy)         ->  area     proportional to H^2
    V = height x footprint                  ->  V        proportional to H^3

so a 10 percent error in the assumed camera height is a 33 percent error in
volume. This script verifies that exponent numerically rather than trusting the
algebra, and then asks the question that follows: Metric3D is a METRIC model, so
it already states a camera-to-ground distance of its own. Does overriding it with
the nominal 1.00 m help or hurt?

Three scales are compared per subject, all with the same mask and same operator:
    anchored  H = 1.00 m nominal           (what the project does today)
    raw       Metric3D's own absolute scale (no anchor at all)
    implied   the H that would make the volume match the LiDAR reference
The implied H is diagnostic only, never used to predict.

Writes results/appl/anchor_scale_audit.{json,csv}
"""
from __future__ import annotations

import csv, json, math, os, sys
from pathlib import Path

import cv2
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

import depth_backends as db                                   # noqa: E402
import segmenters as sg                                       # noqa: E402
from matched_operator_volume import matched_volume            # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402

E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


def anchored_volume(depth, mask, H, fx):
    """The frozen median anchor, factored so H can be varied."""
    bg = ~mask
    if bg.sum() < 0.02 * mask.size:
        raise ValueError("too little background")
    soil = float(np.median(depth[bg]))
    if soil <= 0:
        raise ValueError("non-positive soil depth")
    dc = depth * (H / soil)
    hm = np.clip(H - dc, 0.0, None).astype(np.float32)
    hm[bg] = 0.0
    v, info = matched_volume(hm, dc, mask, fx, fx, crop_r=0.45, min_h=0.02,
                             grid=True, isolate=True, centre="axis")
    return v, info, soil


def loo(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    e = []
    for i in range(len(pred)):
        m = np.ones(len(pred), bool); m[i] = False
        k = math.exp(np.mean(np.log(ref[m] / pred[m])))
        e.append(math.log(k * pred[i] / ref[i]))
    e = np.asarray(e)
    return dict(n=len(pred), fold=float(math.exp(np.median(np.abs(e)))),
                within_2x=float(100 * np.mean(np.abs(e) < math.log(2))),
                rho=float(stats.spearmanr(pred, ref)[0]),
                raw_ratio=float(math.exp(np.mean(np.log(pred / ref)))),
                abslogerr=np.abs(e))


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    subs = [r for r in inv if r.get("photo") and r.get("scan_dir")
            and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]

    rows = []
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception:
            continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mask = sg.segment(bgr, "exgr")[0]
        d, kind, _ = db.get_depth(rgb, fx, cache_key(r), "metric3d")
        if kind != "metric_m":
            continue

        row = dict(subject_id=sid, session=r["session"], label=r["label"],
                   cls=r["subject_class"], env=r["environment"],
                   excl=(r["session"], r["label"].strip().lower()) in E2,
                   ref_L=float(ref), mask_frac=round(float(mask.mean()), 4))
        try:
            v100, i100, soil = anchored_volume(d, mask, 1.00, fx)
        except Exception as e:
            print(f"  {sid}: {e}", flush=True); continue
        row["soil_raw_m"] = round(soil, 4)          # Metric3D's own camera height
        row["V_H100_L"] = round(v100, 4)

        # the H^3 check: same image, H perturbed
        for H in (0.90, 1.10):
            try:
                v, _, _ = anchored_volume(d, mask, H, fx)
                row[f"V_H{int(H*100)}_L"] = round(v, 4)
            except Exception:
                pass

        # Metric3D's own scale, no anchor at all
        try:
            v_raw, _, _ = anchored_volume(d, mask, soil, fx)
            row["V_raw_L"] = round(v_raw, 4)
        except Exception:
            pass

        # the H that would reproduce the reference, given V ~ H^3
        if v100 > 0:
            row["H_implied_m"] = round(float((ref / v100) ** (1 / 3)), 4)
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:10s} ref {float(ref):6.2f} | "
              f"soil_raw {soil:5.3f} m  V@1.00 {v100:7.2f}  "
              f"H_implied {row.get('H_implied_m', 0):5.3f} m", flush=True)

    # ------------------------------------------------------------ exponent
    ex = []
    for r in rows:
        if r.get("V_H90_L") and r.get("V_H110_L") and r["V_H90_L"] > 0:
            ex.append(math.log(r["V_H110_L"] / r["V_H90_L"]) / math.log(1.10 / 0.90))
    print(f"\nempirical exponent of V on H: mean {np.mean(ex):.3f} "
          f"(sd {np.std(ex):.3f}, n={len(ex)})   algebra says 3.000")

    F = [r for r in rows if r["env"] == "field" and not r["excl"]]
    print(f"\n=== FIELD n={len(F)} ===")
    res = {"exponent_mean": float(np.mean(ex)), "exponent_sd": float(np.std(ex)),
           "n_field": len(F), "panels": {}}
    pans = {}
    for tag, key in (("anchored H=1.00 m (today)", "V_H100_L"),
                     ("Metric3D own scale, no anchor", "V_raw_L")):
        ok = [r for r in F if r.get(key) and r[key] > 0]
        p = loo([r[key] for r in ok], [r["ref_L"] for r in ok])
        pans[tag] = p
        res["panels"][tag] = {k: v for k, v in p.items() if k != "abslogerr"}
        print(f"{tag:32s} n={p['n']:2d} RAW ratio {p['raw_ratio']:.3f} | "
              f"LOO fold {p['fold']:.3f} within2x {p['within_2x']:5.1f}% rho {p['rho']:.3f}")

    a, b = list(pans.values())
    if len(a["abslogerr"]) == len(b["abslogerr"]):
        w = stats.wilcoxon(a["abslogerr"], b["abslogerr"])
        res["wilcoxon_p"] = float(w.pvalue)
        print(f"paired Wilcoxon on |log error|: p = {w.pvalue:.4f}")

    imp = np.array([r["H_implied_m"] for r in F if r.get("H_implied_m")])
    soil = np.array([r["soil_raw_m"] for r in F if r.get("H_implied_m")])
    res["H_implied"] = dict(median=float(np.median(imp)), p05=float(np.percentile(imp, 5)),
                            p95=float(np.percentile(imp, 95)),
                            rho_vs_soil_raw=float(stats.spearmanr(imp, soil)[0]))
    print(f"\nH implied by the reference: median {np.median(imp):.3f} m, "
          f"5-95% {np.percentile(imp,5):.3f}-{np.percentile(imp,95):.3f} m")
    print(f"Metric3D's own soil depth : median {np.median(soil):.3f} m, "
          f"5-95% {np.percentile(soil,5):.3f}-{np.percentile(soil,95):.3f} m")
    print(f"rho(implied H, Metric3D soil depth) = {res['H_implied']['rho_vs_soil_raw']:+.3f}")

    json.dump({"rows": rows, "summary": res}, open(OUT / "anchor_scale_audit.json", "w"), indent=1)
    with open(OUT / "anchor_scale_audit.csv", "w", newline="") as fh:
        cols = sorted({k for r in rows for k in r})
        wtr = csv.DictWriter(fh, fieldnames=cols); wtr.writeheader(); wtr.writerows(rows)
    print(f"\nwrote {OUT/'anchor_scale_audit.json'}")


if __name__ == "__main__":
    main()
