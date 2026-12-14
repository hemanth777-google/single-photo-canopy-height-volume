#!/usr/bin/env python3
"""Step 5 of the 2026-09-23 known-object study: the 20 registry pipelines as built.

Runs every pipeline of the benchmark registry (known_object_validation.PIPES + the
two DINOv2 regressions) on the eight known objects, unchanged, two ways:

  as_built  the pipeline's own mask (HSV, ExG, ExG-ExR, CIVE, SAM 2). These look
            for green, so on cardboard, tins and an orange they are expected to
            fail; that is reported, not hidden.
  geo       the verified class-agnostic object mask from ko7_masks.py, so the
            depth + anchor + operator stages are graded on the right pixels.

H = 1.00 m for every photo (Hemanth, 2026-09-23). No constant is fitted: the
volumes are the raw metric outputs. Truth = hand scale measurements.

Writes results/appl/ko7_pipelines.{json,csv}
Usage: venv/bin/python experiments/ko7_pipelines.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from known_object_validation import (DINO, PIPES, SEGS, DEPTHS, dino_training,   # noqa: E402
                                     get_depths, get_masks, run_pipe, write)
from ko7_depths import key_of                                                    # noqa: E402
from unified_image_volumes import load_photo                                     # noqa: E402

OUT = ROOT / "results" / "appl"
H_CAM = 1.00


def main():
    truth = {r["object"]: r for r in json.load(open(OUT / "ko7_truth.json"))}
    import feature_regress as fr
    Xtr, ytr = dino_training()
    fit = {p: fr._fit_ridge(Xtr[p], ytr)[0] for p in ("cls", "masked")}
    rows = []
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        name = Path(p).stem
        t = truth[name]
        rgb, fx, _ = load_photo(p)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        masks, minfo = get_masks(bgr, SEGS)
        geo = cv2.imread(f"results/appl/ko7_masks/{key_of(p)}_geo.png", 0) > 0
        depths, _ = get_depths(rgb, fx, key_of(p), DEPTHS)
        base = {"object": name, "shape": t["shape"], "true_L_cm": t["hand_L_cm"], "true_B_cm": t["hand_B_cm"],
                "true_H_cm": t["hand_H_cm"], "true_vol_L": t["hand_vol_L"],
                "true_top_area_cm2": t["hand_top_area_cm2"], "mask_frac": minfo}
        for spec in PIPES:
            for mode in ("as_built", "geo"):
                use = dict(masks)
                if mode == "geo":
                    use[spec[2]] = geo
                try:
                    res = run_pipe(spec, use, depths, H_CAM, fx)
                except Exception as e:
                    res = {"err": f"{type(e).__name__}: {str(e)[:70]}"}
                row = dict(base, pid=spec[0], pipeline=spec[1], mode=mode, **res)
                annotate(row, t)
                rows.append(row)
        for pid, pname, pooling in DINO:
            for mode, mk in (("as_built", masks.get("hsv")), ("geo", geo)):
                try:
                    feats = fr.extract(rgb, mk, f"ko7_{key_of(p)}_{mode}")
                    v = float(math.exp(fit[pooling](feats[pooling][None, :].astype(float))[0]))
                    row = dict(base, pid=pid, pipeline=pname, mode=mode, vol_L=round(v, 4),
                               note="learned plant-volume regression; gives no dimensions")
                except Exception as e:
                    row = dict(base, pid=pid, pipeline=pname, mode=mode, err=f"{type(e).__name__}: {str(e)[:70]}")
                annotate(row, t)
                rows.append(row)
        print(f"{name}: done", flush=True)
    write(rows, "ko7_pipelines")


def annotate(row, t):
    if row.get("vol_L") is not None:
        row["vol_ratio"] = round(row["vol_L"] / t["hand_vol_L"], 4)
    for k, tv in (("L_cm", t["hand_L_cm"]), ("B_cm", t["hand_B_cm"]), ("H_p95_cm", t["hand_H_cm"])):
        if row.get(k) is not None:
            row[k.split("_")[0] + "_err_pct"] = round(100 * (row[k] - tv) / tv, 1)


if __name__ == "__main__":
    main()
