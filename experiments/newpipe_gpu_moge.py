#!/usr/bin/env python3
"""GPU stage of the new pipelines: MoGe-2 metric point maps (run in conda env p8env, RTX 4090).

MoGe-2 (Wang et al., 2025, NeurIPS; model Ruicheng/moge-2-vitl-normal) predicts, from one RGB image, a metric
3D point for every pixel in the camera frame, a validity mask and the camera intrinsics. Nothing about the
camera is given to it: no focal length and no camera height.

Input : results/appl/newpipe/manifest.json + inputs/<id>_rgb.png (written by newpipe_manifest.py)
Output: results/appl/newpipe/moge/<id>.npz  (points float32 HxWx3 in metres, valid bool, intrinsics 3x3 normalised)
Usage : ~/miniconda3/envs/p8env/bin/python experiments/newpipe_gpu_moge.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from moge.model.v2 import MoGeModel

ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results" / "appl" / "newpipe"
OUT = NP / "moge"
DEV = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")   # PyTorch orders the cards fastest first, so cuda:1 is the RTX 3090 here


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(DEV).eval()
    print("device", torch.cuda.get_device_name(DEV))
    man = json.load(open(NP / "manifest.json"))
    for i, t in enumerate(man, 1):
        f = OUT / f"{t['id']}.npz"
        if f.exists():
            continue
        t0 = time.time()
        rgb = cv2.cvtColor(cv2.imread(str(NP / "inputs" / f"{t['id']}_rgb.png")), cv2.COLOR_BGR2RGB)
        x = torch.tensor(rgb / 255.0, dtype=torch.float32, device=DEV).permute(2, 0, 1)
        with torch.no_grad():
            o = model.infer(x)
        pts = o["points"].float().cpu().numpy()
        valid = o["mask"].cpu().numpy().astype(bool)
        K = o["intrinsics"].float().cpu().numpy()
        np.savez_compressed(f, points=pts.astype(np.float32), valid=valid, intrinsics=K)
        print(f"[{i:2d}/{len(man)}] {t['id']:32s} median depth {np.median(pts[valid][:, 2]):.3f} m  "
              f"fx/W {K[0, 0]:.3f}  ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
