#!/usr/bin/env python3
"""Which mask actually recovers the plant's ground footprint?

error_budget.py: the matched operator's volume is mean_height x footprint, and
the whole 2.03x absolute bias lives in the footprint. The oracle ablation says
the true footprint alone takes the pipeline from fold 1.580 / rho 0.675 to
1.313 / 0.878. Every mask in the project has been scored on VOLUME, which mixes
the two channels, or on pixel IoU, which is not the quantity the operator
integrates. Neither answers the question that matters:

    given this mask, how close is the ground footprint it produces to the
    footprint the LiDAR blob actually occupies?

That is what this scores, for every segmenter the project has, with depth,
anchor and operator held fixed. Footprint ratio and footprint rho are primary;
volume is reported alongside so the two channels can be seen moving separately.

Diagnostic context found while writing this: the incumbent masks cover 30 to 70
percent of the FRAME, so median(depth[~mask]) - the anchor - is being computed
over whatever the index happened to reject. Mask fraction is therefore reported
too, because a mask that is too large breaks the anchor as well as the footprint.

Writes results/appl/mask_footprint_eval.{json,csv}
"""
from __future__ import annotations

import csv, json, math, os, sys, time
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

MASKS = ["hsv", "exg", "exgr", "cive", "otsu_lab_a", "support_contrast", "sam2"]
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


def anchored(depth, mask, H, fx):
    bg = ~mask
    if bg.sum() < 0.02 * mask.size:
        raise ValueError("too little background for the anchor")
    soil = float(np.median(depth[bg]))
    if soil <= 0:
        raise ValueError("non-positive soil depth")
    dc = depth * (H / soil)
    hm = np.clip(H - dc, 0.0, None).astype(np.float32)
    hm[bg] = 0.0
    return matched_volume(hm, dc, mask, fx, fx, crop_r=0.45, min_h=0.02,
                          grid=True, isolate=True, centre="axis")


def loo_fold(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    e = []
    for i in range(len(pred)):
        m = np.ones(len(pred), bool); m[i] = False
        k = math.exp(np.mean(np.log(ref[m] / pred[m])))
        e.append(math.log(k * pred[i] / ref[i]))
    e = np.asarray(e)
    return (float(math.exp(np.median(np.abs(e)))),
            float(100 * np.mean(np.abs(e) < math.log(2))),
            float(stats.spearmanr(pred, ref)[0]),
            float(math.exp(np.mean(np.log(pred / ref)))))


def main(limit=None):
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    per = {r["subject_id"]: r for r in
           json.load(open(f"{OUT}/full_metrics.json"))["per_image"]}
    subs = [r for r in inv if r.get("photo") and r.get("scan_dir")
            and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    if limit:
        subs = subs[:limit]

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
        H = (r.get("camera_height_cm") or 100) / 100.0
        d, kind, _ = db.get_depth(rgb, fx, cache_key(r), "metric3d")
        if kind != "metric_m":
            continue
        p = per.get(sid, {})
        row = dict(subject_id=sid, cls=r["subject_class"], env=r["environment"],
                   excl=(r["session"], r["label"].strip().lower()) in E2,
                   ref_L=float(ref), true_foot_cm2=p.get("scanner_footprint_cm2"),
                   true_mean_h_cm=p.get("scanner_mean_h_cm"))
        t0 = time.time()
        for mn in MASKS:
            try:
                mask = sg.segment(bgr, mn)[0]
                row[f"maskfrac_{mn}"] = round(float(mask.mean()), 4)
                v, info = anchored(d, mask, H, fx)
                row[f"V_{mn}"] = round(v, 4)
                row[f"foot_{mn}"] = info.get("footprint_cm2")
                row[f"meanh_{mn}"] = info.get("mean_h_cm")
            except Exception as e:
                row[f"err_{mn}"] = str(e)[:50]
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:10s} " +
              " ".join(f"{m}:{row.get(f'foot_{m}') or 0:5.0f}" for m in MASKS) +
              f"  {time.time()-t0:5.1f}s", flush=True)

    F = [x for x in rows if x["env"] == "field" and not x["excl"]]
    print(f"\n=== FIELD n={len(F)} | depth, anchor and operator held fixed ===")
    print(f"{'mask':18s}{'maskfrac':>9s}{'footratio':>10s}{'footrho':>9s}"
          f"{'rawratio':>9s}{'LOOfold':>9s}{'w2x':>6s}{'rho':>7s}{'n':>4s}")
    res = {}
    for mn in MASKS:
        ok = [x for x in F if (x.get(f"V_{mn}") or 0) > 0 and x.get("true_foot_cm2")]
        if len(ok) < 15:
            print(f"{mn:18s}{'':>9s} only n={len(ok)} usable "
                  f"({sum(1 for x in F if x.get(f'err_{mn}'))} errors)")
            res[mn] = {"n": len(ok)}
            continue
        pf = np.array([x[f"foot_{mn}"] for x in ok], float)
        tf = np.array([x["true_foot_cm2"] for x in ok], float)
        fold, w2, rho, rawr = loo_fold([x[f"V_{mn}"] for x in ok],
                                       [x["ref_L"] for x in ok])
        mf = float(np.median([x[f"maskfrac_{mn}"] for x in ok]))
        res[mn] = dict(n=len(ok), mask_frac_median=mf,
                       foot_ratio_median=float(np.median(pf / tf)),
                       foot_rho=float(stats.spearmanr(pf, tf)[0]),
                       raw_ratio=rawr, fold=fold, within_2x=w2, rho=rho)
        print(f"{mn:18s}{100*mf:8.1f}%{np.median(pf/tf):10.2f}"
              f"{stats.spearmanr(pf, tf)[0]:9.3f}{rawr:9.3f}{fold:9.3f}"
              f"{w2:5.0f}%{rho:7.3f}{len(ok):4d}")
    print("\n  footratio 1.00 and footrho 1.00 would be the oracle "
          "(fold 1.313, rho 0.878).")

    json.dump({"rows": rows, "summary": res},
              open(OUT / "mask_footprint_eval.json", "w"), indent=1)
    with open(OUT / "mask_footprint_eval.csv", "w", newline="") as fh:
        cols = sorted({k for x in rows for k in x})
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT/'mask_footprint_eval.json'}")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
