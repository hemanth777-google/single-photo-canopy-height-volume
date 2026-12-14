#!/usr/bin/env python3
"""The object pipelines P21 to P25 run on every plant capture (2026-09-26 paper revision).

The paper now treats its seven selected pipelines as general pipelines scored on
rigid objects, crops and weeds. P21 to P25 had only ever been run on objects;
this script runs them on the 37 plant captures (29 scored field, 3 excluded
field, 5 indoor) with exactly the plant protocol of P18:

  mask      ExG-ExR (Otsu), the P18 vegetation mask; the depth-only object mask
            responds to relief, not to plants, and is not used on plants
  framing   the object crop is k times the target's larger image extent. For
            every plant 3 x the ExG-ExR extent already exceeds the frame
            (smallest ratio 1.12, S2-01), so the crop IS the whole frame
  anchor    floor ring 15 to 60 px around the mask (ko7_field_transfer.ring_anchor)
  operator  matched_volume, the plant LiDAR reference operator (45 cm crop,
            2 cm floor, 1 cm grid, central blob); the ground coordinates use the
            anchored depth H - h, as in the object pipelines
  P25       Metric3D ViT-Small + ring + the relief calibration fitted on all eight
            September objects (the same fit that was applied to the held-out
            July objects); pixels above 1 cm mapped, heights capped at 0.95 m

Heights are the 95th percentile and the maximum of the height map on the mask
pixels above 2 cm within 45 cm of the optical axis (known_object_validation.dims,
the same rule as pipeline_heights.json for P1 to P20). Volumes are RAW here;
leave-one-out calibration happens in general_pipelines_scores.py.

Writes results/appl/general_pipelines_plants.json
Usage: venv/bin/python experiments/general_pipelines_plants.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import depth_backends as db                                  # noqa: E402
import ko_depth as kd                                        # noqa: E402
import segmenters as sg                                      # noqa: E402
from known_object_validation import CROP_CM, dims            # noqa: E402
from ko7_field_transfer import ring_anchor                   # noqa: E402
from ko7_heights import measure                              # noqa: E402
from ko7_zoom import zoom_maps                               # noqa: E402
from matched_operator_volume import matched_volume           # noqa: E402
from unified_image_volumes import cache_key, load_photo      # noqa: E402

OUT = ROOT / "results" / "appl"


def relief_fit():
    """ln h_true = ln a + b ln h_pred, fitted on all eight September objects (M3D-S, full, ring)."""
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    xs, ys = [], []
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        ms, m, fx = zoom_maps(p, "m3d_small")
        h = np.nan_to_num(dict((k, hh) for k, hh, _ in ms)["full"], nan=0.0)
        r = measure(h, m, fx, m.shape[1] / 2, m.shape[0] / 2)
        xs.append(r["H_p95_cm"])
        ys.append(truth[Path(p).stem]["hand_H_cm"])
    b, la = np.polyfit(np.log(xs), np.log(ys), 1)
    return float(np.exp(la)), float(b)


def main():
    a, b = relief_fit()
    print(f"relief calibration from the eight objects: h_true = {a:.3f} * h_pred^{b:.3f} (cm)")
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    subs = json.load(open(OUT / "pipeline_heights.json"))
    rows = []
    for n, s in enumerate(subs, 1):
        t0 = time.time()
        iv = inv[s["subject_id"]]
        rgb, fx, _ = load_photo(iv["photo"])
        H = s["H_m"]
        mask = sg.segment(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "exgr")[0].astype(bool)
        key = cache_key(iv)
        d = {"P21": kd.depth(rgb, fx, key, "m3d_large", "full"),
             "P22": db.get_depth(rgb, fx, key, "zoedepth")[0],
             "P23": db.get_depth(rgb, fx, key, "dav2_outdoor")[0],
             "P24": db.get_depth(rgb, fx, key, "dav2_indoor")[0],
             "P25": db.get_depth(rgb, fx, key, "metric3d")[0]}
        row = {"subject_id": s["subject_id"], "cls": s["cls"], "env": s["env"], "H_m": H}
        for pid, dep in d.items():
            hm, dc = ring_anchor(np.asarray(dep, np.float32), mask, H)
            if pid == "P25":
                hc = hm * 100.0
                hc = np.where(hc > 1.0, a * np.power(np.clip(hc, 1e-6, None), b), hc) / 100.0
                hm = np.clip(hc, 0, 0.95).astype(np.float32)
                hm[~mask] = 0
                dc = np.where(mask, H - hm, dc)
            vol, info = matched_volume(hm, dc, mask, fx, fx)
            dm = dims(hm, dc, mask, fx, crop_cm=CROP_CM)
            row[f"{pid}_vol_L"] = round(vol, 4)
            for k in ("H_p95_cm", "H_max_cm", "H_mean_cm", "L_cm", "B_cm"):
                row[f"{pid}_{k}"] = dm.get(k)
        rows.append(row)
        print(f"[{n:2d}/{len(subs)}] {s['subject_id']:7s} " + "  ".join(
            f"{p} {row[p + '_vol_L']:.2f} L {row[p + '_H_p95_cm']} cm" for p in d) + f" ({time.time() - t0:.0f}s)",
            flush=True)
    json.dump({"relief_fit": {"a": a, "b": b}, "rows": rows}, open(OUT / "general_pipelines_plants.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
