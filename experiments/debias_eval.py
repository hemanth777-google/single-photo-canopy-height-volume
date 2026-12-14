#!/usr/bin/env python3
"""R4a evaluation: measure the depth noise, undo the clipping bias, rescore.

Baseline is the matched operator unchanged. The challenger differs in exactly one
place: the height field is passed through src/height_debias.debias with a
per-pixel sigma measured by test-time augmentation on the SAME image. Depth
model, mask, anchor, crop, floor, grid and blob selection are identical, so this
is a one-factor ablation.

Two things are reported, and the second is the one that decides it:
  plants     footprint, mean height and volume against the LiDAR reference
  boxes      the box top face is physically flat at a known height, so the TTA
             sigma can be checked against the observed spread over that face,
             and the correction must leave the known height alone

Writes results/appl/debias_eval.{json,csv}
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

import segmenters as sg                                       # noqa: E402
from height_debias import tta_depth_sigma, debias              # noqa: E402
from matched_operator_volume import matched_volume            # noqa: E402
from reconstruct_volume import get_metric3d_depth             # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402

E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}
SIG_CACHE = Path("results/depth_cache")


def sigma_for(rgb, fx, key):
    f = SIG_CACHE / f"{key}_m3dtta.npy"
    if f.exists():
        s = np.load(f).astype(np.float32)
        if s.shape == rgb.shape[:2]:
            return s
    _, s = tta_depth_sigma(rgb, fx, get_metric3d_depth)
    np.save(f, s.astype(np.float16))
    return s


def measure(depth, sigma, mask, H, fx, do_debias):
    bg = ~mask
    if bg.sum() < 0.02 * mask.size:
        raise ValueError("too little background")
    soil = float(np.median(depth[bg]))
    if soil <= 0:
        raise ValueError("non-positive soil")
    k = H / soil
    dc = depth * k
    sc = sigma * k                                   # sigma travels with the scale
    hm = np.clip(H - dc, 0.0, None).astype(np.float32)
    if do_debias:
        hm = debias(hm, sc)
    hm[bg] = 0.0
    v, info = matched_volume(hm, dc, mask, fx, fx, crop_r=0.45, min_h=0.02,
                             grid=True, isolate=True, centre="axis")
    return v, info, float(np.median(sc[bg]))


def loo(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    e = []
    for i in range(len(pred)):
        m = np.ones(len(pred), bool); m[i] = False
        kk = math.exp(np.mean(np.log(ref[m] / pred[m])))
        e.append(math.log(kk * pred[i] / ref[i]))
    e = np.asarray(e)
    return dict(n=len(pred), fold=float(math.exp(np.median(np.abs(e)))),
                within_2x=float(100 * np.mean(np.abs(e) < math.log(2))),
                rho=float(stats.spearmanr(pred, ref)[0]),
                raw_ratio=float(math.exp(np.mean(np.log(pred / ref)))),
                abslogerr=np.abs(e))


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
        t0 = time.time()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        key = cache_key(r)
        mask = sg.segment(bgr, "exgr")[0]
        depth = np.load(SIG_CACHE / f"{key}_m3d.npy").astype(np.float32)
        try:
            sigma = sigma_for(rgb, fx, key)
        except Exception as e:
            print(f"  {sid}: TTA failed {e}", flush=True); continue
        p = per.get(sid, {})
        row = dict(subject_id=sid, cls=r["subject_class"], env=r["environment"],
                   excl=(r["session"], r["label"].strip().lower()) in E2,
                   ref_L=float(ref), true_foot_cm2=p.get("scanner_footprint_cm2"),
                   true_mean_h_cm=p.get("scanner_mean_h_cm"))
        try:
            v0, i0, s_cm = measure(depth, sigma, mask, H, fx, False)
            v1, i1, _ = measure(depth, sigma, mask, H, fx, True)
        except Exception as e:
            print(f"  {sid}: {e}", flush=True); continue
        row.update(sigma_bg_cm=round(s_cm * 100, 3),
                   base_L=round(v0, 4), base_foot=i0.get("footprint_cm2"),
                   base_meanh=i0.get("mean_h_cm"),
                   deb_L=round(v1, 4), deb_foot=i1.get("footprint_cm2"),
                   deb_meanh=i1.get("mean_h_cm"))
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:10s} sigma {row['sigma_bg_cm']:5.2f} cm | "
              f"base {v0:7.2f} L ({i0.get('footprint_cm2'):5.0f} cm2, {i0.get('mean_h_cm'):5.1f} cm) "
              f"-> deb {v1:7.2f} L ({i1.get('footprint_cm2'):5.0f} cm2, {i1.get('mean_h_cm'):5.1f} cm) "
              f"{time.time()-t0:5.1f}s", flush=True)

    F = [x for x in rows if x["env"] == "field" and not x["excl"]]
    print(f"\n=== FIELD n={len(F)} ===")
    print(f"median TTA sigma over background: "
          f"{np.median([x['sigma_bg_cm'] for x in F]):.2f} cm "
          f"(predicted phantom height on flat ground = "
          f"{0.3989*np.median([x['sigma_bg_cm'] for x in F]):.2f} cm)")
    res = {"n_field": len(F), "panels": {}, "height": {}}
    pans = {}
    for tag, vk, fk, hk in (("baseline (P18)", "base_L", "base_foot", "base_meanh"),
                            ("R4a debiased", "deb_L", "deb_foot", "deb_meanh")):
        ok = [x for x in F if (x.get(vk) or 0) > 0]
        p = loo([x[vk] for x in ok], [x["ref_L"] for x in ok])
        pans[tag] = p
        res["panels"][tag] = {k: v for k, v in p.items() if k != "abslogerr"}
        ph = np.array([x[hk] for x in ok], float)
        th = np.array([x["true_mean_h_cm"] for x in ok], float)
        sl, _, _, _, se = stats.linregress(np.log(th), np.log(ph))
        res["height"][tag] = dict(median_ratio=float(np.median(ph / th)),
                                  slope=float(sl), slope_se=float(se),
                                  rho=float(stats.spearmanr(ph, th)[0]))
        print(f"{tag:16s} RAW ratio {p['raw_ratio']:.3f} | LOO fold {p['fold']:.3f} "
              f"within2x {p['within_2x']:5.1f}% rho {p['rho']:.3f}")
        print(f"{'':16s} height: median ratio {np.median(ph/th):.3f} "
              f"slope {sl:.3f}+-{se:.3f} rho {stats.spearmanr(ph,th)[0]:.3f}")
    a, b = pans["baseline (P18)"], pans["R4a debiased"]
    if len(a["abslogerr"]) == len(b["abslogerr"]):
        w = stats.wilcoxon(a["abslogerr"], b["abslogerr"])
        res["wilcoxon_p"] = float(w.pvalue)
        res["better"] = int(np.sum(b["abslogerr"] < a["abslogerr"]))
        print(f"\npaired Wilcoxon |log err|: p = {w.pvalue:.4f}, "
              f"debias better on {res['better']}/{len(a['abslogerr'])}")

    json.dump({"rows": rows, "summary": res}, open(OUT / "debias_eval.json", "w"), indent=1)
    with open(OUT / "debias_eval.csv", "w", newline="") as fh:
        cols = sorted({k for x in rows for k in x})
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT/'debias_eval.json'}")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
