#!/usr/bin/env python3
"""SAM 3 plant masks for the new pipelines (2026-10-17, Hemanth: "SAM3 SAM3D TRELLIS 2 and Hunyuan3D 2.1").

SAM 3 (Carion et al., 2025; facebook/sam3, SAM licence) segments every instance of a text concept. Rule
(fixed before any score was looked at):
  plants   prompt "plant"; union of every instance with score >= 0.5. If none, or the union covers under
           0.5 percent of the frame, prompt "weed", "grass", "potted plant", "leaves" in turn. If all miss, the
           single highest-scoring instance over all prompts; ExG-ExR only if SAM 3 returns nothing at all.
           (Rule amended once, 2026-10-17, after the first run showed weed 4 at 0.3 percent and indoor plant 2
           empty, by eye on the masks, before any volume or height was scored.) The matched operator downstream
           still keeps only the central blob within 45 cm, so neighbouring plants at the frame edge drop out.
  objects  the verified geometric masks are kept unchanged (they are already checked by eye), so only the
           plant mask changes and every object number stays identical.

Input : results/appl/newpipe/inputs/<id>_rgb.png (newpipe_manifest.py)
Output: results/appl/newpipe/inputs/<id>_mask_sam3.png, results/appl/newpipe/sam3_masks.json
Usage : PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/sam3env/bin/python experiments/newpipe_gpu_sam3.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results" / "appl" / "newpipe"
INP = NP / "inputs"
PROMPTS = ("plant", "weed", "grass", "potted plant", "leaves")
THR = 0.5
MIN_FRAC = 0.005


def main():
    proc = Sam3Processor(build_sam3_image_model())
    log = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for t in json.load(open(NP / "manifest.json")):
            out = INP / f"{t['id']}_mask_sam3.png"
            if t["kind"] == "object":
                shutil.copy(INP / f"{t['id']}_mask.png", out)
                log.append({"id": t["id"], "source": "verified object mask"})
                continue
            im = Image.open(INP / f"{t['id']}_rgb.png").convert("RGB")
            st = proc.set_image(im)
            u, used, n, top = None, None, 0, (-1.0, None, None)
            for pr in PROMPTS:
                o = proc.set_text_prompt(state=st, prompt=pr)
                sc = o["scores"].float().cpu().numpy()
                ms = o["masks"][:, 0].cpu().numpy().astype(bool)
                if len(sc) and sc.max() > top[0]:
                    top = (float(sc.max()), ms[int(sc.argmax())], pr)
                keep = sc >= THR
                if keep.any() and ms[keep].any(0).mean() >= MIN_FRAC:
                    u, used, n = ms[keep].any(0), pr, int(keep.sum())
                    break
            exg = cv2.imread(str(INP / f"{t['id']}_mask.png"), 0) > 0
            if u is None and top[1] is not None:
                u, used, n = top[1], f"top instance '{top[2]}' {top[0]:.2f}", 1
            if u is None:
                u, used = exg, "fallback ExG-ExR"
            cv2.imwrite(str(out), u.astype(np.uint8) * 255)
            iou = float((u & exg).sum() / max((u | exg).sum(), 1))
            log.append({"id": t["id"], "source": used, "instances": n, "frac": round(float(u.mean()), 4),
                        "iou_vs_exgr": round(iou, 3)})
            print(f"{t['id']:24s} {used:18s} n={n:3d} cover {u.mean():.3f}  IoU vs ExG-ExR {iou:.2f}", flush=True)
    json.dump(log, open(NP / "sam3_masks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
