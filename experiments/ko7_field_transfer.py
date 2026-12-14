#!/usr/bin/env python3
"""Step 9 of the 2026-09-23 known-object study: does the object winner transfer to plants?

The known objects moved the best pipeline from Metric3D ViT-Small (the only
variant the project had ever run) to ViT-Large, and from the whole-frame median
anchor to a floor ring around the object. This script puts those two changes,
one at a time, into P18 on the 29 field plants and scores them with exactly the
P18 protocol (LOO geometric constant, matched operator, LiDAR height-field
reference), so the plant headline can be compared like for like.

  P18         Metric3D-S, ExG-ExR, median anchor, matched   (reproduced here)
  P18-L       Metric3D-L, otherwise P18
  P18-L-ring  Metric3D-L, floor-ring median anchor (ring 15 to 60 px around the
              ExG-ExR mask), otherwise P18

Photos are run full frame (the ExG-ExR mask covers a third of the frame, so an
object crop would be the whole frame anyway). Writes
results/appl/ko7_field_transfer.{json,csv}
Usage: venv/bin/python experiments/ko7_field_transfer.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import depth_backends as db                       # noqa: E402
import ko_depth as kd                             # noqa: E402
import segmenters as sg                           # noqa: E402
from canopy_volume import anchor_and_measure      # noqa: E402
from matched_operator_volume import matched_volume  # noqa: E402
from unified_image_volumes import cache_key, load_photo  # noqa: E402

OUT = ROOT / "results" / "appl"


def ring_anchor(depth, mask, H):
    inner = ndimage.binary_dilation(mask, iterations=15)
    outer = ndimage.binary_dilation(mask, iterations=60)
    ring = outer & ~inner
    if ring.sum() < 200:                       # mask fills the frame: fall back to all background
        ring = ~mask
    k = H / float(np.median(depth[ring]))
    dc = depth * k
    hm = np.clip(H - dc, 0, None).astype(np.float32)
    hm[~mask] = 0
    return hm, dc


def loo_panel(vals, refs):
    v, r = np.array(vals, float), np.array(refs, float)
    lr = np.log(r / v)
    pred = np.array([v[i] * math.exp((lr.sum() - lr[i]) / (len(v) - 1)) for i in range(len(v))])
    le = np.log(pred / r)
    return {"n": len(v), "median_fold": round(float(np.exp(np.median(np.abs(le)))), 4),
            "within_2x_pct": round(float(100 * np.mean(np.abs(le) < math.log(2))), 1),
            "spearman": round(float(stats.spearmanr(pred, r)[0]), 4)}


def main():
    raw = [r for r in json.load(open(OUT / "matched_operator_raw.json")) if r["env"] == "field" and not r["excl"]]
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    rows = []
    for n, r in enumerate(raw, 1):
        t0 = time.time()
        iv = inv[r["subject_id"]]
        rgb, fx, _ = load_photo(iv["photo"])
        H = r["H_m"]
        mask = sg.segment(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "exgr")[0].astype(bool)
        key = cache_key(iv)
        ds, _, _ = db.get_depth(rgb, fx, key, "metric3d")
        dl = kd.depth(rgb, fx, key, "m3d_large", "full")
        out = {"subject_id": r["subject_id"], "cls": r["cls"], "ref_L": r["ref_L"],
               "P18_stored": r["V|metric3d|exgr|median|matched"]}
        for tag, d, anchor in (("P18", ds, "median"), ("P18-L", dl, "median"), ("P18-L-ring", dl, "ring"),
                               ("P18-S-ring", ds, "ring")):
            if anchor == "median":
                _, hm, dc = anchor_and_measure(d, mask, H, fx, fx)
            else:
                hm, dc = ring_anchor(d, mask, H)
            out[tag], _ = matched_volume(hm, dc, mask, fx, fx)
        rows.append(out)
        print(f"[{n:2d}/{len(raw)}] {r['subject_id']:7s} ref {r['ref_L']:7.2f}  P18 {out['P18']:.2f} "
              f"(stored {out['P18_stored']:.2f})  P18-L {out['P18-L']:.2f}  ring {out['P18-L-ring']:.2f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    summ = {}
    for tag in ("P18_stored", "P18", "P18-L", "P18-L-ring", "P18-S-ring"):
        ok = [x for x in rows if x[tag] and x[tag] > 0]
        summ[tag] = loo_panel([x[tag] for x in ok], [x["ref_L"] for x in ok])
        print(tag, summ[tag])
    json.dump({"rows": rows, "summary": summ}, open(OUT / "ko7_field_transfer.json", "w"), indent=1)
    with open(OUT / "ko7_field_transfer.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
