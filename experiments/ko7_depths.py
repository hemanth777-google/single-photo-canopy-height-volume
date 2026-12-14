#!/usr/bin/env python3
"""Step 1 of the 2026-09-23 known-object study: depth for the eight new photos.

Eight rigid objects (seven with a LiDAR scan, plus an orange) photographed straight
down from 100 cm on a concrete floor, iPhone 16 Pro Max main lens, ProRAW DNG
decoded to 8064 x 6048 JPEG in `7 Files/photos_jpg/` (rawpy, camera white balance).
8064 x 6048 is a native size, so `load_photo` applies the calibrated main-lens fx
unchanged (1384.2 px at the 1920 px working size).

Runs every depth backbone the pipeline registry uses and caches it under
results/depth_cache/ko7_<stem>_<backbone>. Nothing is fitted here.

Usage: venv/bin/python experiments/ko7_depths.py
"""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import depth_backends as db                     # noqa: E402
from unified_image_volumes import load_photo    # noqa: E402

BACKBONES = ["metric3d", "zoedepth", "dav2_indoor", "dav2_outdoor", "dav2_rel"]


def key_of(path):
    return "ko7_" + Path(path).stem.replace(" ", "_")


if __name__ == "__main__":
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        rgb, fx, cropped = load_photo(p)
        for b in BACKBONES:
            t0 = time.time()
            d, kind, hit = db.get_depth(rgb, fx, key_of(p), b)
            print(f"{Path(p).stem:30s} {b:13s} fx={fx:.1f} cropped={cropped} "
                  f"{'cache' if hit else 'computed'} median={float(d[d > 0].mean()):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
