#!/usr/bin/env python3
"""GPU stage for more candidate new pipelines (2026-10-12; Hemanth: "look for another pipeline and get results,
find the best one"). Open-weight, ungated backbones only, run through the SAME ground-plane geometry as N9.

Each backbone writes a camera-frame point map in the newpipe_gpu_moge.py format
(points HxWx3 metres, valid bool, intrinsics 3x3 normalised by W and H) to results/appl/newpipe/pm_<key>/<id>.npz:
  mogek   MoGe-2 (Ruicheng/moge-2-vitl-normal) given the focal length P1 to P7 assume (fov_x), not its own
  dpro    Depth Pro (apple/DepthPro-hf, Bochkovskii et al., 2025): metric depth + its own focal length
  dprok   Depth Pro depth, unprojected with the assumed focal length
  dav2    Depth Anything V2 Metric Outdoor Large (Yang et al., 2024), unprojected with the assumed focal length
2026-10-12 (later, Hemanth: "run and update docs"), each in its own clone of p8env:
  da3n    Depth Anything 3 Nested Giant-Large (DA3NESTED-GIANT-LARGE, metric, own focal)      env da3env
  da3nk   the same depth, unprojected with the assumed focal length                           env da3env
  da3m    DA3METRIC-LARGE: metric depth = focal x output / 300 with the assumed focal          env da3env
  uni     UniDepth V2 ViT-L (lpiccinelli/unidepth-v2-vitl14), own camera                      env unienv
  unik    UniDepth V2 ViT-L given the assumed pinhole camera                                  env unienv
2026-10-13 (Hemanth: "use new models like MoGe-3, MetricAnything, Depth Anything 3 Metric-Large"):
  moge3l / moge3lk   MoGe-3 ViT-L (Ruicheng/moge-3-vitl) own focal / given focal               env moge3env
  moge3g / moge3gk   MoGe-3 ViT-G (Ruicheng/moge-3-vitg) own focal / given focal               env moge3env
  map / mapk         MetricAnything student point map (yjh001/metricanything_student_pointmap, MoGe-2
                     architecture) own focal / given focal                                     env p8env
  madk               MetricAnything student depth map (yjh001/metricanything_student_depthmap, DINOv3
                     ViT-H+), given focal                                                       env p8env
  MoGe-3 needs triton >= 3.4 (torch 2.8), so it has its own env; run with PYTHONNOUSERSITE=1 because an old
  triton in ~/.local shadows the env's copy.
DA3 runs at its published processing size (504 px long side); depth is resized to the photo, focal scaled with it.

Input : results/appl/newpipe/manifest.json + inputs/<id>_rgb.png (newpipe_manifest.py)
Usage : ~/miniconda3/envs/p8env/bin/python experiments/newpipe_gpu_backbones.py [key ...]
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results" / "appl" / "newpipe"
import os as _os
DEV = torch.device(_os.environ.get("NP_DEV", "cuda:0"))                       # PyTorch orders the cards fastest first: cuda:0 is the RTX 4090


def unproject(depth, fx, fy=None):
    h, w = depth.shape
    fy = fx if fy is None else fy
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pts = np.stack([(u - w / 2) / fx * depth, (v - h / 2) / fy * depth, depth], -1).astype(np.float32)
    K = np.array([[fx / w, 0, 0.5], [0, fy / h, 0.5], [0, 0, 1]], np.float32)
    return pts, K


def mogek():
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(DEV).eval()

    def run(rgb, t):
        w = rgb.shape[1]
        x = torch.tensor(rgb / 255.0, dtype=torch.float32, device=DEV).permute(2, 0, 1)
        with torch.no_grad():
            o = model.infer(x, fov_x=math.degrees(2 * math.atan(w / 2 / t["fx_assumed"])))
        return (o["points"].float().cpu().numpy(), o["mask"].cpu().numpy().astype(bool),
                o["intrinsics"].float().cpu().numpy())
    return run


def moge_v(repo, version, given):
    """MoGe-3 (moge.model.v3) or a MoGe-2-architecture checkpoint (MetricAnything point map)"""
    if version == 3:
        from moge.model.v3 import MoGeModel
    else:
        from moge.model.v2 import MoGeModel
    if repo.startswith("yjh001/"):                    # the MetricAnything repo stores student_pointmap.pt, not model.pt
        from huggingface_hub import hf_hub_download
        repo = hf_hub_download(repo, "student_pointmap.pt")
    model = MoGeModel.from_pretrained(repo).to(DEV).eval()

    def run(rgb, t):
        w = rgb.shape[1]
        x = torch.tensor(rgb / 255.0, dtype=torch.float32, device=DEV).permute(2, 0, 1)
        kw = {"fov_x": math.degrees(2 * math.atan(w / 2 / t["fx_assumed"]))} if given else {}
        with torch.no_grad():
            o = model.infer(x, **kw)
        return (o["points"].float().cpu().numpy(), o["mask"].cpu().numpy().astype(bool),
                o["intrinsics"].float().cpu().numpy())
    return run


def ma_depthmap():
    import os
    d = ROOT / "third_party" / "metric_anything" / "models" / "student_depthmap"
    sys.path.insert(0, str(d))
    cwd = os.getcwd()
    os.chdir(d)                                       # its ViT factory loads the DINOv3 code from ./network
    from depth_model import MetricAnythingDepthMap
    model = MetricAnythingDepthMap.from_pretrained("yjh001/metricanything_student_depthmap",
                                                   filename="student_depthmap.pt").to(DEV).eval()
    os.chdir(cwd)
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV)[:, None, None]

    def run(rgb, t):
        x = ((torch.tensor(rgb / 255.0, dtype=torch.float32, device=DEV).permute(2, 0, 1) - mean) / std)[None]
        with torch.no_grad():
            o = model.infer(x, f_px=t["fx_assumed"])
        depth = o["depth"].float().squeeze().cpu().numpy()
        assert depth.shape == rgb.shape[:2]
        pts, K = unproject(depth, t["fx_assumed"])
        return pts, np.isfinite(depth) & (depth > 0), K
    return run


def depth_pro(own_focal):
    from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast
    proc = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
    model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(DEV).eval()

    def run(rgb, t):
        h, w = rgb.shape[:2]
        inp = proc(images=rgb, return_tensors="pt").to(DEV)
        with torch.no_grad():
            out = model(**inp)
        pp = proc.post_process_depth_estimation(out, target_sizes=[(h, w)])[0]
        depth = pp["predicted_depth"].float().cpu().numpy()
        fx = float(pp["focal_length"]) if own_focal else t["fx_assumed"]
        pts, K = unproject(depth, fx)
        return pts, np.isfinite(depth) & (depth > 0), K
    return run


def dav2():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    name = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForDepthEstimation.from_pretrained(name).to(DEV).eval()

    def run(rgb, t):
        h, w = rgb.shape[:2]
        inp = proc(images=rgb, return_tensors="pt").to(DEV)
        with torch.no_grad():
            d = model(**inp).predicted_depth
        depth = F.interpolate(d[:, None], size=(h, w), mode="bicubic", align_corners=False)[0, 0].float().cpu().numpy()
        pts, K = unproject(depth, t["fx_assumed"])
        return pts, np.isfinite(depth) & (depth > 0), K
    return run


def da3(name, mode):
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(f"depth-anything/{name}").to(DEV).eval()

    def run(rgb, t):
        h, w = rgb.shape[:2]
        with torch.no_grad():
            pr = model.inference([rgb])
        d = pr.depth[0].astype(np.float32)
        hp, wp = d.shape
        if mode == "metric_given":                     # DA3METRIC-LARGE: metres = focal (processed px) x output / 300
            d = d * (t["fx_assumed"] * wp / w) / 300.0
        depth = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        fx = float(pr.intrinsics[0][0, 0]) * w / wp if mode == "own" else t["fx_assumed"]
        fy = float(pr.intrinsics[0][1, 1]) * h / hp if mode == "own" else t["fx_assumed"]
        pts, K = unproject(depth, fx, fy)
        return pts, np.isfinite(depth) & (depth > 0), K
    return run


def unidepth(given):
    from unidepth.models import UniDepthV2
    model = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").to(DEV).eval()

    def run(rgb, t):
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).permute(2, 0, 1).to(DEV)
        cam = None
        if given:
            f = t["fx_assumed"]
            cam = torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=torch.float32, device=DEV)
        with torch.no_grad():
            o = model.infer(x, cam)
        depth = o["depth"][0, 0].float().cpu().numpy()
        Kp = o["intrinsics"][0].float().cpu().numpy()
        assert depth.shape == (h, w)
        pts, K = unproject(depth, float(Kp[0, 0]), float(Kp[1, 1]))
        return pts, np.isfinite(depth) & (depth > 0), K
    return run


BACKBONES = {"mogek": mogek, "dpro": lambda: depth_pro(True), "dprok": lambda: depth_pro(False), "dav2": dav2,
             "da3n": lambda: da3("DA3NESTED-GIANT-LARGE", "own"), "da3nk": lambda: da3("DA3NESTED-GIANT-LARGE", "given"),
             "da3m": lambda: da3("DA3METRIC-LARGE", "metric_given"),
             "uni": lambda: unidepth(False), "unik": lambda: unidepth(True),
             "moge3l": lambda: moge_v("Ruicheng/moge-3-vitl", 3, False), "moge3lk": lambda: moge_v("Ruicheng/moge-3-vitl", 3, True),
             "moge3g": lambda: moge_v("Ruicheng/moge-3-vitg", 3, False), "moge3gk": lambda: moge_v("Ruicheng/moge-3-vitg", 3, True),
             "map": lambda: moge_v("yjh001/metricanything_student_pointmap", 2, False),
             "mapk": lambda: moge_v("yjh001/metricanything_student_pointmap", 2, True),
             "madk": ma_depthmap}


def main():
    keys = sys.argv[1:] or list(BACKBONES)
    man = json.load(open(NP / "manifest.json"))
    print("device", torch.cuda.get_device_name(DEV))
    for key in keys:
        out = NP / f"pm_{key}"
        out.mkdir(parents=True, exist_ok=True)
        run = BACKBONES[key]()
        for i, t in enumerate(man, 1):
            f = out / f"{t['id']}.npz"
            if f.exists():
                continue
            t0 = time.time()
            rgb = cv2.cvtColor(cv2.imread(str(NP / "inputs" / f"{t['id']}_rgb.png")), cv2.COLOR_BGR2RGB)
            pts, valid, K = run(rgb, t)
            assert pts.shape[:2] == rgb.shape[:2]
            np.savez_compressed(f, points=pts.astype(np.float32), valid=valid, intrinsics=K)
            print(f"{key} [{i:2d}/{len(man)}] {t['id']:32s} median depth {np.median(pts[valid][:, 2]):.3f} m  "
                  f"fx/W {K[0, 0]:.3f}  ({time.time() - t0:.1f} s)", flush=True)
        del run
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
