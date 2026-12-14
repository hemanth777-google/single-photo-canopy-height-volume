#!/usr/bin/env python3
"""GPU stage for the image-to-3D generators without a camera model (2026-10-17): Hunyuan3D 2.1 and TRELLIS.2.

Both generate a closed mesh, hidden side included, from one image of the target on a transparent background,
in their own unit box with no real-world size or camera pose. They are shown the photo cut out with the SAM 3
target blob (<id>_blob_sam3.png), the same pixels SAM 3D is shown. Size and pose come afterwards, from the
metric point map (newpipe_anchor.py).

  hy3d     Hunyuan3D 2.1 shape model (Tencent; tencent/Hunyuan3D-2.1, shape stage only, no texture).
           Licence excludes the EU, UK and South Korea; run in the US at UF for a research comparison only,
           with Hemanth's approval (2026-10-17).
  trellis2 TRELLIS.2-4B (Xiang et al., 2025; microsoft/TRELLIS.2-4B, MIT licence), mesh output.

Output: results/appl/newpipe/<model>/<id>.npz (vertices float32 Nx3, faces int32 Mx3), <id>_input.png
Usage : PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/hy3denv/bin/python experiments/newpipe_gpu_gen3d.py hy3d
        PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 ATTN_BACKEND=xformers ~/miniconda3/envs/trellis2env/bin/python \
            experiments/newpipe_gpu_gen3d.py trellis2
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results" / "appl" / "newpipe"
MODEL = sys.argv[1]
ONLY = set(sys.argv[2:])


def cutout(tid):
    """square RGBA crop around the blob, 10 percent margin (as the TRELLIS P10 stage)"""
    rgb = cv2.cvtColor(cv2.imread(str(NP / "inputs" / f"{tid}_rgb.png")), cv2.COLOR_BGR2RGB)
    m = cv2.imread(str(NP / "inputs" / f"{tid}_blob_sam3.png"), 0) > 0
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = int(max(np.ptp(ys), np.ptp(xs)) * 0.6) + 4
    y0, x0 = int(max(0, cy - half)), int(max(0, cx - half))
    y1, x1 = int(min(m.shape[0], cy + half)), int(min(m.shape[1], cx + half))
    rgba = np.dstack([rgb[y0:y1, x0:x1], (m[y0:y1, x0:x1] * 255).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def load():
    if MODEL == "hy3d":
        sys.path.insert(0, str(ROOT / "third_party" / "Hunyuan3D-2.1" / "hy3dshape"))
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")

        def run(img):
            g = torch.Generator("cuda").manual_seed(2026)
            m = pipe(image=img, generator=g)[0]
            return np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)
        return run
    if MODEL == "trellis2":
        os.environ.setdefault("ATTN_BACKEND", "xformers")
        os.environ["TRELLIS2_NO_REMBG"] = "1"            # inputs carry the mask as alpha
        # 10-18: official gated DINOv3 now accessible; it is bit-identical to third_party/dinov3_hf (0.0 max diff)
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        sys.path.insert(0, str(ROOT / "third_party" / "TRELLIS.2"))
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        pipe.cuda()

        def run(img):
            # 10-18: '512' (not the default '1024_cascade', 1.15 M vertices, process killed on the 31 GB shared box)
            m = pipe.run(img, seed=2026, pipeline_type=os.environ.get("TRELLIS2_TYPE", "512"))[0]
            return (m.vertices.detach().float().cpu().numpy(), m.faces.detach().cpu().numpy().astype(np.int32))
        return run
    raise SystemExit(f"unknown model {MODEL}")


def main():
    out = NP / MODEL
    out.mkdir(parents=True, exist_ok=True)
    run = load()
    man = json.load(open(NP / "manifest.json"))
    for i, t in enumerate(man, 1):
        f = out / f"{t['id']}.npz"
        if f.exists() or (ONLY and t["id"] not in ONLY):
            continue
        t0 = time.time()
        img = cutout(t["id"])
        img.save(out / f"{t['id']}_input.png")
        v, fc = run(img)
        np.savez_compressed(f, vertices=v, faces=fc)
        print(f"[{i:2d}/{len(man)}] {t['id']:32s} {len(v):7d} vertices  extent {np.ptp(v, 0).round(3)}  "
              f"({time.time() - t0:.0f} s)", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
