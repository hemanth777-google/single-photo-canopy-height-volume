#!/usr/bin/env python3
"""GPU stage of SAM 3D Objects (2026-10-17): a closed 3D shape of each target, placed in METRIC camera space.

SAM 3D Objects (SAM 3D Team, 2025; facebook/sam-3d-objects, SAM licence) generates the whole object, hidden
side included, from one photo and a mask, and predicts its rotation, translation and size in the camera frame
of a point map. It is normally run on its own MoGe point map. Here it is given OUR point map instead:
MoGe-2 with the given focal length, rescaled so the camera-to-ground distance equals the nominal camera
height (the P8 point map, geometry_mogek_sam3.json scale). The shape therefore comes out in metres, with the
same information P1 to P8 are given (focal length and camera height).

Mask: the SAM 3 target blob (<id>_blob_sam3.png: verified mask for objects, central matched-operator blob for
plants), so every 3D stage sees the same single target.

Output: results/appl/newpipe/sam3d/<id>.npz
  mesh_v_local, mesh_f   decoded mesh in the model's local frame
  gs_xyz_local, gs_opa   Gaussian centres and opacities, local frame
  quat, trans, scale     local -> PyTorch3D camera frame (as returned by the model)
  mesh_v_cam, gs_xyz_cam the same points in the OpenCV camera frame (x right, y down, z forward), metres
Usage: PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/s3denv/bin/python experiments/newpipe_gpu_sam3d.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S3D = ROOT / "third_party" / "sam-3d-objects"
os.environ.setdefault("CONDA_PREFIX", sys.prefix)
os.environ["LIDRA_SKIP_INIT"] = "true"
sys.path.insert(0, str(S3D))
sys.path.insert(0, str(S3D / "notebook"))

import cv2                                                         # noqa: E402
import numpy as np                                                 # noqa: E402
import torch                                                       # noqa: E402
from inference import Inference                                    # noqa: E402
from sam3d_objects.utils.visualization import SceneVisualizer      # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"
OUT = NP / "sam3d"
FLIP = np.array([-1.0, -1.0, 1.0])                                 # OpenCV <-> PyTorch3D camera axes


def to_cam(pts_local, out):
    pc = SceneVisualizer.object_pointcloud(points_local=pts_local.unsqueeze(0), quat_l2c=out["rotation"],
                                           trans_l2c=out["translation"], scale_l2c=out["scale"])
    return pc.points_list()[0].detach().float().cpu().numpy() * FLIP


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    inf = Inference(str(S3D / "checkpoints" / "hf" / "pipeline.yaml"), compile=False)
    geo = {r["id"]: r for r in json.load(open(NP / "geometry_mogek_sam3.json"))}
    man = json.load(open(NP / "manifest.json"))
    for i, t in enumerate(man, 1):
        tid = t["id"]
        f = OUT / f"{tid}.npz"
        if f.exists() or (only and tid not in only):
            continue
        t0 = time.time()
        rgb = cv2.cvtColor(cv2.imread(str(NP / "inputs" / f"{tid}_rgb.png")), cv2.COLOR_BGR2RGB)
        blob = cv2.imread(str(NP / "inputs" / f"{tid}_blob_sam3.png"), 0) > 0
        z = np.load(NP / "pm_mogek" / f"{tid}.npz")
        s = t["H_nom_m"] / geo[tid]["H_est_m"]                     # P8 scale: camera height = nominal
        P = np.where(z["valid"][..., None], z["points"] * s, np.nan) * FLIP
        out = inf(rgb, blob, seed=2026, pointmap=torch.from_numpy(P.astype(np.float32)))
        mesh = out["mesh"][0]
        gs = out["gaussian"][0]
        rec = {"mesh_v_local": mesh.vertices.detach().float().cpu().numpy(),
               "mesh_f": mesh.faces.detach().cpu().numpy().astype(np.int32),
               "gs_xyz_local": gs.get_xyz.detach().float().cpu().numpy(),
               "gs_opa": gs.get_opacity.detach().float().cpu().numpy().ravel(),
               "quat": out["rotation"].detach().float().cpu().numpy(),
               "trans": out["translation"].detach().float().cpu().numpy(),
               "scale": out["scale"].detach().float().cpu().numpy(), "pm_scale": s}
        rec["mesh_v_cam"] = to_cam(mesh.vertices.detach().float(), out)
        rec["gs_xyz_cam"] = to_cam(gs.get_xyz.detach().float(), out)
        np.savez_compressed(f, **rec)
        ext = np.ptp(rec["mesh_v_cam"], 0) * 100
        print(f"[{i:2d}/{len(man)}] {tid:32s} {len(rec['mesh_v_local']):7d} v  extent {ext.round(1)} cm  "
              f"({time.time() - t0:.0f} s)", flush=True)
        del out
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(set(sys.argv[1:]) or None)
