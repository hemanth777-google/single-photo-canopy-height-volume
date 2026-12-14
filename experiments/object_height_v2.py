#!/usr/bin/env python3
"""Better known-object height (2026-09-28, Hemanth: "if height prediction is bad, do all
possible things to make predictions better").

Diagnosis: the floor-ring anchor of P21-P25 takes the floor depth 15 to 60 px from the
object edge, where the network blurs the depth step of the object into the floor.
That pulls the floor estimate toward the top face and compresses the height. This
script varies only the anchor ring (distance from the edge as a fraction of the
object's image extent), a plane fitted to the ring instead of its median, and the
height statistic, for three backbones and two crop sizes, plus the median of the
backbones. All depth maps are the cached crops of the earlier study (computed on
CPU when missing).

Train/test (split_7030.json): the eight Experiment 6 objects are TRAINING, the
Experiment 3 boxes are TESTING. 2026-10-05: the July orange (ruler 7.7 x 8.5 cm,
same orange as Experiment 6) and the five Experiment 7 objects (ko5_new_objects.py)
were added to the TESTING objects; the choice uses training only, so it cannot move. A setting is chosen by its MdAPE on the training
objects only (no parameter is fitted, so the only optimism is the choice among
settings, reported as such), then scored once on the testing boxes.

Writes results/appl/object_height_v2.json
Usage: venv/bin/python experiments/object_height_v2.py
"""
from __future__ import annotations

import glob
import itertools
import math
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import ko_depth as kd                                                   # noqa: E402
from known_object_validation import photo_and_fx, reference_mask, upright_dims  # noqa: E402
from ko7_depths import key_of                                           # noqa: E402
from ko7_heights import FX_NATIVE, H_CAM, WORK                          # noqa: E402

Image.MAX_IMAGE_PIXELS = None
OUT = ROOT / "results" / "appl"
BACKBONES = ["m3d_large", "zoedepth", "dav2_outdoor"]
KS = [3.0, 6.0]
RINGS = {"near (current)": (0.03, 0.12), "0.1-0.3": (0.10, 0.30), "0.2-0.5": (0.20, 0.50),
         "0.3-0.8": (0.30, 0.80), "0.5-1.2": (0.50, 1.20)}
ANCH = ["median", "plane"]
STATS = {"p95": 95, "p99": 99, "max": 99.9}
JULY = [("S3-02", "Large box (July)", "Fixed Height Images/new dataset/Largebox_39cmx27.5cmx21.5cm.jpeg"),
        ("S3-01", "Small box (July, ultrawide)", "Fixed Height Images/new dataset/smallbox_20.9cmx13.5cmx11.5cm.jpeg")]


def targets():
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        name = Path(p).stem
        if not truth[name]["hand_H_cm"]:
            continue
        full = np.asarray(Image.open(p).convert("RGB"))
        s = WORK / max(full.shape[:2])
        m = cv2.imread(f"results/appl/ko7_masks/{key_of(p)}_geo.png", 0) > 0
        yield name, "training", truth[name]["hand_H_cm"], full, m, s, FX_NATIVE, key_of(p)
    for sid, name, p in JULY:
        rgb, fx, _ = photo_and_fx(p)
        m = reference_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        full = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        s = m.shape[1] / full.shape[1]
        yield name, "testing", upright_dims(p)[2], full, m, s, fx / s, f"ko7old_{sid}"
    # July orange: same orange as Experiment 6, ruler height 8.5 cm
    p = "Fixed Height Images/new dataset/orange_8.72 OZ.jpeg"
    rgb, fx, _ = photo_and_fx(p)
    m = reference_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    full = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
    s = m.shape[1] / full.shape[1]
    yield "Orange (July)", "testing", 8.5, full, m, s, fx / s, "ko7old_S3-03"
    for t in json.load(open(OUT / "ko5_new_objects.json"))["truth"]:
        p = t["photo"]
        full = np.asarray(Image.open(p).convert("RGB"))
        s = WORK / max(full.shape[:2])
        m = cv2.imread(f"results/appl/ko7_masks/{key_of(p)}_geo.png", 0) > 0
        yield t["object"], "testing", t["true_H_cm"], full, m, s, FX_NATIVE, key_of(p)


def crop(full, m, s, fxn, k):
    Hn, Wn = full.shape[:2]
    ys, xs = np.where(m)
    cy, cx = ys.mean() / s, xs.mean() / s
    half = max(k * max(np.ptp(ys), np.ptp(xs)) / s / 2, 250)
    y0, y1 = int(max(0, cy - half)), int(min(Hn, cy + half))
    x0, x1 = int(max(0, cx - half)), int(min(Wn, cx + half))
    c = full[y0:y1, x0:x1]
    r = 1064 / max(c.shape[:2])
    c = cv2.resize(c, (round(c.shape[1] * r), round(c.shape[0] * r)), interpolation=cv2.INTER_AREA)
    mn = cv2.resize(m.astype(np.uint8), (Wn, Hn), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
    mn = cv2.resize(mn, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return c, mn, fxn * r


def ring(mn, a, b):
    ys, xs = np.where(mn)
    ext = max(np.ptp(ys), np.ptp(xs))
    inner = ndimage.binary_dilation(mn, iterations=max(1, int(a * ext)))
    outer = ndimage.binary_dilation(mn, iterations=max(2, int(b * ext)))
    return outer & ~inner


def floor_depth(d, rg, anchor):
    if anchor == "median":
        return np.full_like(d, float(np.median(d[rg])))
    # plane in inverse depth: 1/d = a u + b v + c, robust (two passes, drop worst 20%)
    v, u = np.nonzero(rg)
    A = np.c_[u, v, np.ones_like(u)].astype(np.float64)
    y = 1.0 / d[v, u].astype(np.float64)
    keep = np.ones(len(y), bool)
    for _ in range(2):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        res = np.abs(A @ coef - y)
        keep = res <= np.quantile(res, 0.8)
    V, U = np.mgrid[:d.shape[0], :d.shape[1]]
    return 1.0 / (coef[0] * U + coef[1] * V + coef[2])


def main():
    rows = []
    for name, split, Ht, full, m, s, fxn, key in targets():
        for b, k in itertools.product(BACKBONES, KS):
            c, mn, fxz = crop(full, m, s, fxn, k)
            d = kd.depth(c, fxz, key, b, f"z{k:g}")
            for (rl, (ra, rb)), an in itertools.product(RINGS.items(), ANCH):
                rg = ring(mn, ra, rb)
                if rg.sum() < 50:
                    continue
                h = np.clip(H_CAM * (1 - d / floor_depth(d, rg, an)), 0, None) * 100
                for sl, q in STATS.items():
                    rows.append({"object": name, "split": split, "true_H_cm": Ht, "backbone": b, "k": k,
                                 "ring": rl, "anchor": an, "stat": sl,
                                 "H_cm": round(float(np.percentile(h[mn], q)), 2)})
        print(name, split, "done", flush=True)
    # ensembles: median over the three backbones for the same crop / ring / anchor / stat
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["object"], r["k"], r["ring"], r["anchor"], r["stat"])].append(r)
    for (o, k, rl, an, sl), rs in list(g.items()):
        if len(rs) == 3:
            rows.append({**rs[0], "backbone": "median of three", "H_cm": round(float(np.median([x["H_cm"] for x in rs])), 2)})
    for r in rows:
        r["err_pct"] = round(100 * (r["H_cm"] - r["true_H_cm"]) / r["true_H_cm"], 1)
    # Search space: every single setting, the median of the three backbones, and the mean of Metric3D
    # ViT-Large and ZoeDepth with the same ring/anchor/statistic; each without calibration, with a constant,
    # or with a power law fitted on training objects. Training score: each training object predicted from a
    # fit on the other seven (leave-one-out, so the calibrated candidates are not scored in-sample).
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["backbone"], r["k"], r["ring"], r["anchor"], r["stat"])][r["object"]] = r
    objs = sorted({r["object"] for r in rows})
    T = {r["object"]: r["true_H_cm"] for r in rows}
    SPL = {r["object"]: r["split"] for r in rows}
    tr = [o for o in objs if SPL[o] == "training"]
    te = [o for o in objs if SPL[o] == "testing"]
    cands = {}
    for k, d in by.items():
        if len(d) == len(objs):
            cands[k] = {o: max(d[o]["H_cm"], 0.5) for o in objs}
    for k, d in list(by.items()):
        if k[0] == "m3d_large":
            for k2, d2 in by.items():
                if k2[0] == "zoedepth" and k2[2:] == k[2:] and len(d) == len(d2) == len(objs):
                    cands[("mean m3d_large+zoedepth", f"{k[1]:g}/{k2[1]:g}") + k[2:]] = \
                        {o: (d[o]["H_cm"] + d2[o]["H_cm"]) / 2 for o in objs}

    def fit(H, os_, cal):
        x, y = np.log([H[o] for o in os_]), np.log([T[o] for o in os_])
        if cal == "constant":
            return float(np.mean(y - x)), 1.0
        bb, aa = np.polyfit(x, y, 1)
        return float(aa), float(bb)

    def apply(H, o, ab):
        return H[o] if ab is None else math.exp(ab[0]) * H[o] ** ab[1]
    summ = []
    for key, H in cands.items():
        for cal in ("none", "constant", "power law"):
            etr = [100 * (apply(H, o, None if cal == "none" else fit(H, [q for q in tr if q != o], cal)) - T[o]) / T[o]
                   for o in tr]
            ab = None if cal == "none" else fit(H, tr, cal)
            pred = {o: apply(H, o, ab) for o in objs}
            ete = [100 * (pred[o] - T[o]) / T[o] for o in te]
            summ.append({"setting": [str(x) for x in key], "calibration": cal,
                         "train_mdape": round(float(np.median(np.abs(etr))), 1),
                         "test_mdape": round(float(np.median(np.abs(ete))), 1),
                         "pred_H_cm": {o: round(v, 2) for o, v in pred.items()}})
    summ.sort(key=lambda x: x["train_mdape"])
    cur = [x for x in summ if x["setting"] == ["m3d_large", "6.0", "near (current)", "median", "p95"]
           and x["calibration"] == "none"][0]
    print("candidates:", len(summ))
    print("current P21 setting: train", cur["train_mdape"], "test", cur["test_mdape"])
    for x in summ[:10]:
        print(x["train_mdape"], x["test_mdape"], x["calibration"], x["setting"])
    json.dump({"n_candidates": len(summ), "chosen": summ[0], "current_P21": cur, "top": summ[:20], "rows": rows},
              open(OUT / "object_height_v2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
