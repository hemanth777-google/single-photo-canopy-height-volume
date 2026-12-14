#!/usr/bin/env python3
"""GPU stage of N10 (paper label P10): TRELLIS closed 3D shape of each target from one photograph.

TRELLIS (Xiang et al., 2025, CVPR; microsoft/TRELLIS-image-large, MIT licence) generates a complete mesh,
including the hidden side, from one image of an object on a transparent background. It is shown the photo
cut out with the target blob (newpipe_geometry.target_blob: the verified mask for objects, the central
matched-operator blob for plants). Its mesh has no real-world size or fixed orientation; newpipe_shape.py
finds the view that matches the photograph and the scale from the metric footprint.

Hunyuan3D 2.0 was not used: its licence excludes South Korea, and this project is funded there.

Input : results/appl/newpipe/inputs/<id>_rgb.png, <id>_blob.png
Output: results/appl/newpipe/trellis/<id>.npz (vertices float32 Nx3, faces int32 Mx3), <id>_input.png
Usage : ATTN_BACKEND=xformers SPCONV_ALGO=native ~/miniconda3/envs/p8env/bin/python experiments/newpipe_gpu_trellis.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
import cv2                                                        # noqa: E402
import numpy as np                                                # noqa: E402
import torch                                                      # noqa: E402
from PIL import Image                                             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results" / "appl" / "newpipe"
OUT = NP / "trellis"
sys.path.insert(0, str(ROOT / "third_party" / "trellis"))     # github.com/microsoft/TRELLIS (MIT)
sys.path.insert(0, str(ROOT / "third_party" / "shims"))      # kaolin check_tensor stand-in
from trellis.pipelines import TrellisImageTo3DPipeline           # noqa: E402


def cutout(tid):
    rgb = cv2.cvtColor(cv2.imread(str(NP / "inputs" / f"{tid}_rgb.png")), cv2.COLOR_BGR2RGB)
    m = cv2.imread(str(NP / "inputs" / f"{tid}_blob.png"), 0) > 0
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = int(max(np.ptp(ys), np.ptp(xs)) * 0.6) + 4
    y0, x0 = int(max(0, cy - half)), int(max(0, cx - half))
    y1, x1 = int(min(m.shape[0], cy + half)), int(min(m.shape[1], cx + half))
    rgba = np.dstack([rgb[y0:y1, x0:x1], (m[y0:y1, x0:x1] * 255).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.cuda()
    man = json.load(open(NP / "manifest.json"))
    for i, t in enumerate(man, 1):
        f = OUT / f"{t['id']}.npz"
        if f.exists():
            continue
        t0 = time.time()
        img = cutout(t["id"])
        img.save(OUT / f"{t['id']}_input.png")
        out = pipe.run(img, seed=2026, formats=["mesh"], preprocess_image=True)
        mesh = out["mesh"][0]
        v = mesh.vertices.detach().float().cpu().numpy()
        fc = mesh.faces.detach().cpu().numpy().astype(np.int32)
        np.savez_compressed(f, vertices=v, faces=fc)
        print(f"[{i:2d}/{len(man)}] {t['id']:32s} {len(v):7d} vertices  extent {np.ptp(v, 0).round(3)}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
