#!/usr/bin/env python3
"""Inputs for the new pipelines (2026-10-11, Hemanth: "test as like p1 to p7 on all").

Writes, for every target scored in the paper (16 known objects, 37 plant captures), the SAME photo
preprocessing (load_photo, 1920 px long side) and the SAME mask that P1 to P7 used:
  objects  Experiments 6 and 7: the verified geometric mask (results/appl/ko7_masks/*_geo.png)
           Experiment 3 (July):   known_object_validation.reference_mask
  plants   ExG-ExR (Otsu), segmenters.segment(..., "exgr"), the P18 / P21-P25 plant mask
plus the nominal camera height (1.00 m for objects, pipeline_heights H_m for plants) and the
pinhole focal length the old pipelines assumed. The GPU stage (newpipe_gpu.py, conda env p8env)
reads only these files, so both environments see identical pixels.

Writes results/appl/newpipe/inputs/<id>_rgb.png, <id>_mask.png and results/appl/newpipe/manifest.json
Usage: venv/bin/python experiments/newpipe_manifest.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import segmenters as sg                                                  # noqa: E402
from known_object_validation import photo_and_fx, reference_mask         # noqa: E402
from ko7_depths import key_of                                            # noqa: E402
from ko7_masks import OUT as MASK_DIR                                    # noqa: E402
from unified_image_volumes import load_photo                             # noqa: E402

A = ROOT / "results" / "appl"
OUT = A / "newpipe"
INP = OUT / "inputs"
S3PHOTO = {"S3-01": "Small box (July, ultrawide)", "S3-02": "Large box (July)", "S3-03": "Orange (July)"}


def save(tid, rgb, mask):
    cv2.imwrite(str(INP / f"{tid}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(INP / f"{tid}_mask.png"), mask.astype(np.uint8) * 255)


def main():
    INP.mkdir(parents=True, exist_ok=True)
    split = json.load(open(A / "split_7030.json"))
    man = []
    # Experiment 6 (7 Files) and Experiment 7 (New 5 Objects): photos + verified geometric masks
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")) + sorted(glob.glob("New 5 Objects/photos_jpg/*.jpg")):
        name = Path(p).stem
        rgb, fx, _ = load_photo(p)
        m = cv2.imread(str(MASK_DIR / f"{key_of(p)}_geo.png"), 0)
        assert m is not None and m.shape == rgb.shape[:2], (p, None if m is None else m.shape, rgb.shape)
        tid = "obj_" + name.replace(" ", "_")
        save(tid, rgb, m > 0)
        man.append({"id": tid, "kind": "object", "name": name, "group": "objects", "split": split["objects"][name],
                    "H_nom_m": 1.00, "fx_assumed": fx})
    # Experiment 3 (July, dark table)
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    for sid, name in S3PHOTO.items():
        rgb, fx, _ = photo_and_fx(inv[sid]["photo"])
        m = reference_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        tid = "obj_" + sid
        save(tid, rgb, m)
        man.append({"id": tid, "kind": "object", "name": name, "group": "objects", "split": split["objects"][name],
                    "H_nom_m": 1.00, "fx_assumed": fx})
    # plants: every capture that P1 to P7 were run on
    for s in json.load(open(A / "pipeline_heights.json")):
        sid = s["subject_id"]
        rgb, fx, _ = load_photo(inv[sid]["photo"])
        m = sg.segment(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "exgr")[0].astype(bool)
        tid = "pl_" + sid
        save(tid, rgb, m)
        man.append({"id": tid, "kind": "plant", "name": sid, "group": None, "split": split["plants"].get(sid),
                    "H_nom_m": s["H_m"], "fx_assumed": fx})
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
    print(len(man), "targets:", sum(m["kind"] == "object" for m in man), "objects,",
          sum(m["kind"] == "plant" for m in man), "plant captures")


if __name__ == "__main__":
    main()
