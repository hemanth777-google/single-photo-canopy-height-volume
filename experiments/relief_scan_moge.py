#!/usr/bin/env python3
"""MoGe-2 (same checkpoint and call as pm_mogek) on the near-nadir LiDAR scan frames, given each frame's own ARKit
focal length. Writes results/appl/newpipe/scan_mogek/<subject>_<frame>.npz (points, valid, intrinsics).
Usage: ~/miniconda3/envs/p8env/bin/python experiments/relief_scan_moge.py
"""
import json, math, os, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/appl/newpipe/scan_mogek"
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device(os.environ.get("NP_DEV", "cuda:0"))
from moge.model.v2 import MoGeModel
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(DEV).eval()
frames = json.load(open(ROOT / "results/dataset/multiview_frames.json"))
inv = {r["subject_id"]: r for r in json.load(open(ROOT / "results/dataset/inventory.json"))}
for f in frames:
    sid = f["subject_id"]; scan = ROOT / inv[sid]["scan_dir"]
    o = OUT / f"{sid}_{f['frame']}.npz"
    if o.exists():
        continue
    rgb = np.asarray(Image.open(scan / f"{f['frame']}.jpg").convert("RGB"))
    K = np.array(json.load(open(scan / f"{f['frame']}.json"))["intrinsics"], float).reshape(3, 3)
    w = rgb.shape[1]
    x = torch.tensor(rgb / 255.0, dtype=torch.float32, device=DEV).permute(2, 0, 1)
    with torch.no_grad():
        r = model.infer(x, fov_x=math.degrees(2 * math.atan(w / 2 / K[0, 0])))
    np.savez_compressed(o, points=r["points"].float().cpu().numpy(), valid=r["mask"].cpu().numpy().astype(bool),
                        intrinsics=r["intrinsics"].float().cpu().numpy())
    print(sid, f["frame"], rgb.shape, flush=True)
