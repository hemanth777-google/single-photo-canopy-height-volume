#!/usr/bin/env python3
"""V1 evaluation: does height-field basin isolation recover the oracle footprint?

Baseline is the matched operator exactly as it stands (P18 = Metric3D + ExG-ExR
+ median anchor + crop 0.45 m + floor 2 cm + 1 cm grid + centre blob). The
challenger replaces the final "centre connected blob" step with the watershed
basin selection in src/plant_isolation.py. Everything else is identical, so this
is a one-factor ablation.

Scored on the two things error_budget.py says are broken:
  footprint ratio (pred / LiDAR blob), which carries the whole 2.03x bias
  footprint rho,  which is 0.338 today and sets the ranking ceiling
and then on volume with the project's leave-one-out protocol, reporting the RAW
uncalibrated ratio next to the calibrated fold, because the LOO constant hides
exactly the bias this experiment is trying to remove.

Writes results/appl/isolation_eval.{json,csv}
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
import plant_isolation as pi                                  # noqa: E402
from canopy_volume import anchor_and_measure                  # noqa: E402
from matched_operator_volume import matched_volume            # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402

E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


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
                raw_ratio_gmean=float(math.exp(np.mean(np.log(pred / ref)))),
                raw_fold=float(math.exp(np.median(np.abs(np.log(pred / ref))))),
                sd_log=float(e.std(ddof=1)), abslogerr=np.abs(e))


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
    print(f"{len(subs)} subjects", flush=True)

    rows = []
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        t0 = time.time()
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception as e:
            print(f"  {sid}: photo FAILED {e}", flush=True); continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        key = cache_key(r)
        lab = r["label"].strip().lower()

        mask = sg.segment(bgr, "exgr")[0]
        d, kind, _ = db.get_depth(rgb, fx, key, "metric3d")
        if kind != "metric_m":
            continue
        try:
            _, hmap, dc = anchor_and_measure(d, mask, H, fx, fx)
        except Exception as e:
            print(f"  {sid}: anchor FAILED {e}", flush=True); continue

        v_base, i_base = matched_volume(hmap, dc, mask, fx, fx,
                                        crop_r=0.45, min_h=0.02,
                                        grid=True, isolate=True, centre="axis")
        v_iso, i_iso = pi.isolate(hmap, dc, mask, fx, fx)

        p = per.get(sid, {})
        rows.append(dict(
            subject_id=sid, session=r["session"], label=r["label"],
            cls=r["subject_class"], env=r["environment"],
            excl=(r["session"], lab) in E2, ref_L=float(ref),
            true_foot_cm2=p.get("scanner_footprint_cm2"),
            true_mean_h_cm=p.get("scanner_mean_h_cm"),
            base_L=round(v_base, 4), base_foot_cm2=i_base.get("footprint_cm2"),
            base_meanh_cm=i_base.get("mean_h_cm"),
            iso_L=round(v_iso, 4), iso_foot_cm2=i_iso.get("footprint_cm2"),
            iso_meanh_cm=i_iso.get("mean_h_cm"),
            n_peaks=i_iso.get("n_peaks"), n_basins=i_iso.get("n_basins"),
            kept_frac=i_iso.get("kept_frac"),
            select=i_iso.get("select"), mode=i_iso.get("mode")))
        print(f"  [{n}/{len(subs)}] {sid:10s} ref {float(ref):6.2f} | base {v_base:6.2f} L "
              f"({i_base.get('footprint_cm2'):6.0f} cm2) -> iso {v_iso:6.2f} L "
              f"({i_iso.get('footprint_cm2'):6.0f} cm2) basins {i_iso.get('n_basins'):2d} "
              f"kept {i_iso.get('kept_frac'):.2f}  {time.time()-t0:4.1f}s", flush=True)

    # ------------------------------------------------------------------ score
    F = [x for x in rows if x["env"] == "field" and not x["excl"]]
    res = {"n_field": len(F), "panels": {}, "footprint": {}}
    print(f"\n=== FIELD n={len(F)} ===")
    for tag, vk, fk in (("baseline (P18)", "base_L", "base_foot_cm2"),
                        ("V1 isolation", "iso_L", "iso_foot_cm2")):
        ok = [x for x in F if x[vk] and x[vk] > 0]
        pan = loo([x[vk] for x in ok], [x["ref_L"] for x in ok])
        res["panels"][tag] = {k: v for k, v in pan.items() if k != "abslogerr"}
        print(f"{tag:16s} n={pan['n']:2d} RAW ratio {pan['raw_ratio_gmean']:.3f} "
              f"raw fold {pan['raw_fold']:.3f} | LOO fold {pan['fold']:.3f} "
              f"within2x {pan['within_2x']:5.1f}% rho {pan['rho']:.3f}")
        okf = [x for x in ok if x["true_foot_cm2"] and x[fk]]
        pf = np.array([x[fk] for x in okf], float)
        tf = np.array([x["true_foot_cm2"] for x in okf], float)
        sl, _, _, _, se = stats.linregress(np.log(tf), np.log(pf))
        res["footprint"][tag] = dict(n=len(pf), median_ratio=float(np.median(pf / tf)),
                                     gmean_ratio=float(math.exp(np.mean(np.log(pf / tf)))),
                                     rho=float(stats.spearmanr(pf, tf)[0]),
                                     slope=float(sl), slope_se=float(se))
        r_ = res["footprint"][tag]
        print(f"{'':16s} footprint: median ratio {r_['median_ratio']:.3f} "
              f"rho {r_['rho']:.3f} slope {r_['slope']:.3f}+-{r_['slope_se']:.3f}")

    # paired tests, same subjects
    both = [x for x in F if x["base_L"] > 0 and x["iso_L"] > 0]
    pb = loo([x["base_L"] for x in both], [x["ref_L"] for x in both])
    pi_ = loo([x["iso_L"] for x in both], [x["ref_L"] for x in both])
    w = stats.wilcoxon(pb["abslogerr"], pi_["abslogerr"])
    res["paired"] = dict(n=len(both), wilcoxon_p=float(w.pvalue),
                         better=int(np.sum(pi_["abslogerr"] < pb["abslogerr"])))
    print(f"\npaired on n={len(both)}: Wilcoxon |log err| p={w.pvalue:.4f}, "
          f"isolation better on {res['paired']['better']}/{len(both)}")

    json.dump({"rows": rows, "summary": res}, open(OUT / "isolation_eval.json", "w"), indent=1)
    with open(OUT / "isolation_eval.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader(); wtr.writerows(rows)
    print(f"\nwrote {OUT/'isolation_eval.json'}")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
