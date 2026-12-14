#!/usr/bin/env python3
"""R2 evaluation: does a fitted support plane beat the scalar camera-height anchor?

One factor changes. Depth (Metric3D, cached), mask (ExG-ExR) and operator (crop
0.45 m, floor 2 cm, 1 cm grid, centre blob) are identical to P18. Only the
reference surface differs:

  scalar   height = clip(H - depth * H/median(depth[~mask]), 0, inf)   [today]
  plane    robust fit of 1/Z over the background, scaled so the plane sits at H
           on the optical axis                                         [R2]

Two scorings, and the first is the one that cannot be argued with:

  BOXES    the board around a box of known height is physically flat at zero.
           So the median and spread of the height field over that board is a
           direct measurement of support-surface error, with no reference
           uncertainty at all.
  PLANTS   the usual field panel against the LiDAR height-field reference, with
           the raw uncalibrated ratio reported next to the calibrated fold.

Writes results/appl/ground_plane_eval.{json,csv}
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
CACHE = Path("results/depth_cache")

import segmenters as sg                                       # noqa: E402
from ground_plane import anchor_plane, fit_inverse_depth_plane  # noqa: E402
from matched_operator_volume import matched_volume            # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402

E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}
BOXES = {"S3-01": 20.9, "S3-02": 39.0}


def scalar_anchor(depth, mask, H):
    bg = ~mask
    if bg.sum() < 0.02 * mask.size:
        raise ValueError("too little background")
    soil = float(np.median(depth[bg]))
    if soil <= 0:
        raise ValueError("non-positive soil")
    k = H / soil
    dc = depth * k
    hm = np.clip(H - dc, 0.0, None).astype(np.float32)
    hm[bg] = 0.0
    return hm, dc, {"scale": round(k, 4)}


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


def box_flatness():
    """Support-surface error on a physically flat board. No reference uncertainty."""
    inv = json.load(open("results/dataset/inventory.json"))
    out = []
    for sid, trueH in BOXES.items():
        r = [x for x in inv if x["subject_id"] == sid][0]
        rgb, fx, _ = load_photo(r["photo"])
        H = (r.get("camera_height_cm") or 100) / 100.0
        depth = np.load(CACHE / f"{cache_key(r)}_m3d.npy").astype(np.float32)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        obj = sg.segment(bgr, "support_contrast")[0]
        if obj.mean() < 1e-4:
            obj = sg.segment(bgr, "sam2")[0]
        row = {"subject_id": sid, "true_H_cm": trueH}
        for tag, fn in (("scalar", lambda: scalar_anchor(depth, obj, H)),
                        ("plane", lambda: anchor_plane(depth, obj, H, fx, fx))):
            try:
                if tag == "scalar":
                    bg = ~obj
                    k = H / float(np.median(depth[bg]))
                    hm_full = (H - depth * k) * 100
                    info = {"scale": round(k, 4)}
                else:
                    Zr, info = fit_inverse_depth_plane(depth, ~obj, fx, fx)
                    k = H / info["axis_depth_m"]
                    hm_full = (Zr - depth) * k * 100
                bgm = ~obj
                # the box top face, for the height check
                inside = obj
                thr = np.percentile(hm_full[inside], 90)
                face = inside & (hm_full >= thr)
                row[f"{tag}_board_median_cm"] = round(float(np.median(hm_full[bgm])), 3)
                row[f"{tag}_board_sd_cm"] = round(float(np.std(hm_full[bgm])), 3)
                row[f"{tag}_board_mad_cm"] = round(float(np.median(np.abs(hm_full[bgm]))), 3)
                row[f"{tag}_face_median_cm"] = round(float(np.median(hm_full[face])), 2)
                row[f"{tag}_face_err_pct"] = round(
                    100 * (float(np.median(hm_full[face])) - trueH) / trueH, 1)
                row[f"{tag}_tilt_cm"] = info.get("tilt_cm_across_width", 0.0)
            except Exception as e:
                row[f"{tag}_err"] = str(e)[:60]
        out.append(row)
    return out


def main():
    print("=== BOXES: height field over a physically FLAT board (truth = 0 cm) ===")
    bx = box_flatness()
    for r in bx:
        print(f"\n{r['subject_id']}  true box height {r['true_H_cm']} cm")
        for tag in ("scalar", "plane"):
            if f"{tag}_board_median_cm" not in r:
                print(f"  {tag:7s} FAILED {r.get(f'{tag}_err')}"); continue
            print(f"  {tag:7s} board median {r[f'{tag}_board_median_cm']:+7.2f} cm  "
                  f"|median| {r[f'{tag}_board_mad_cm']:6.2f} cm  sd {r[f'{tag}_board_sd_cm']:6.2f} cm"
                  f"   box face {r[f'{tag}_face_median_cm']:6.2f} cm ({r[f'{tag}_face_err_pct']:+.1f}%)"
                  f"   tilt {r[f'{tag}_tilt_cm']:+.1f} cm")

    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    per = {r["subject_id"]: r for r in
           json.load(open(f"{OUT}/full_metrics.json"))["per_image"]}
    subs = [r for r in inv if r.get("photo") and r.get("scan_dir")
            and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]

    rows = []
    print("\n=== PLANTS ===")
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception:
            continue
        t0 = time.time()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        mask = sg.segment(bgr, "exgr")[0]
        depth = np.load(CACHE / f"{cache_key(r)}_m3d.npy").astype(np.float32)
        p = per.get(sid, {})
        row = dict(subject_id=sid, cls=r["subject_class"], env=r["environment"],
                   excl=(r["session"], r["label"].strip().lower()) in E2,
                   ref_L=float(ref), true_foot_cm2=p.get("scanner_footprint_cm2"),
                   true_mean_h_cm=p.get("scanner_mean_h_cm"))
        for tag, fn in (("scalar", lambda: scalar_anchor(depth, mask, H)),
                        ("plane", lambda: anchor_plane(depth, mask, H, fx, fx))):
            try:
                hm, dc, info = fn()
                v, i2 = matched_volume(hm, dc, mask, fx, fx, crop_r=0.45, min_h=0.02,
                                       grid=True, isolate=True, centre="axis")
                row[f"V_{tag}"] = round(v, 4)
                row[f"foot_{tag}"] = i2.get("footprint_cm2")
                row[f"meanh_{tag}"] = i2.get("mean_h_cm")
                row[f"tilt_{tag}"] = info.get("tilt_cm_across_width", 0.0)
            except Exception as e:
                row[f"err_{tag}"] = str(e)[:50]
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:10s} ref {float(ref):6.2f} | "
              f"scalar {row.get('V_scalar') or 0:7.2f} -> plane {row.get('V_plane') or 0:7.2f} L "
              f"(tilt {row.get('tilt_plane') or 0:+6.1f} cm)  {time.time()-t0:4.1f}s", flush=True)

    F = [x for x in rows if x["env"] == "field" and not x["excl"]]
    print(f"\n=== FIELD n={len(F)} ===")
    res = {"boxes": bx, "panels": {}, "height": {}}
    pans = {}
    for tag in ("scalar", "plane"):
        ok = [x for x in F if (x.get(f"V_{tag}") or 0) > 0]
        p = loo([x[f"V_{tag}"] for x in ok], [x["ref_L"] for x in ok])
        pans[tag] = p
        res["panels"][tag] = {k: v for k, v in p.items() if k != "abslogerr"}
        ph = np.array([x[f"meanh_{tag}"] for x in ok], float)
        th = np.array([x["true_mean_h_cm"] for x in ok], float)
        sl, _, _, _, se = stats.linregress(np.log(th), np.log(ph))
        res["height"][tag] = dict(median_ratio=float(np.median(ph / th)),
                                  slope=float(sl), slope_se=float(se))
        print(f"{tag:8s} RAW ratio {p['raw_ratio']:.3f} | LOO fold {p['fold']:.3f} "
              f"within2x {p['within_2x']:5.1f}% rho {p['rho']:.3f} | "
              f"height ratio {np.median(ph/th):.3f} slope {sl:.3f}+-{se:.3f}")
    a, b = pans["scalar"], pans["plane"]
    if len(a["abslogerr"]) == len(b["abslogerr"]):
        w = stats.wilcoxon(a["abslogerr"], b["abslogerr"])
        res["wilcoxon_p"] = float(w.pvalue)
        res["plane_better_n"] = int(np.sum(b["abslogerr"] < a["abslogerr"]))
        print(f"\npaired Wilcoxon |log err|: p = {w.pvalue:.4f}, "
              f"plane better on {res['plane_better_n']}/{len(a['abslogerr'])}")
    tl = np.array([abs(x.get("tilt_plane") or 0) for x in F])
    print(f"fitted tilt across the frame: median {np.median(tl):.1f} cm, "
          f"p90 {np.percentile(tl,90):.1f} cm")
    res["tilt_median_cm"] = float(np.median(tl))

    json.dump({"rows": rows, "summary": res},
              open(OUT / "ground_plane_eval.json", "w"), indent=1)
    with open(OUT / "ground_plane_eval.csv", "w", newline="") as fh:
        cols = sorted({k for x in rows for k in x})
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT/'ground_plane_eval.json'}")


if __name__ == "__main__":
    main()
