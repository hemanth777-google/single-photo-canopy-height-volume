#!/usr/bin/env python3
"""Depth backbones and input framings for the 2026-09-23 known-object height study.

Separate from depth_backends.py so the frozen plant caches are untouched. Adds:

  m3d_large   Metric3D v2 ViT-Large (the project has only ever run ViT-Small)
  depthpro    Apple Depth Pro (registered before, never run: CPU cost)
  plus the existing m3d_small, zoedepth, dav2_indoor, dav2_outdoor

and three ways to frame the photo for the network:

  full   the 1920 px working image, as every pipeline does today. Metric3D pads to
         616 x 1064, so a PORTRAIT photo reaches it at only 462 x 616.
  land   portrait photos rotated to landscape first (depth rotated back), so the
         network sees 616 x 821 instead of 462 x 616. Nothing else changes.
  roi    a square crop around the object at NATIVE resolution (8064 px long side),
         side = 3 x the object's larger extent (at least 1400 native px), resized
         to 1064 px. Focal length scales with the resize, so metric depth stays
         consistent. The crop keeps a floor ring around the object for the anchor.

Every call caches to results/depth_cache/ko7x_<key>_<backbone>_<framing>.npy.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

CACHE = Path("results/depth_cache")
_models = {}


def _m3d(variant, rgb, fx):
    import torch
    from volume_estimator import config
    if variant not in _models:
        m = torch.hub.load(config.METRIC3D_HUB_REPO, variant, pretrain=True, trust_repo=True)
        from mono.model.decode_heads.RAFTDepthNormalDPTDecoder5 import RAFTDepthNormalDPT5
        if not getattr(RAFTDepthNormalDPT5.get_bins, "_patched", False):
            def get_bins(self, bins_num):
                dev = next(self.parameters()).device
                v = torch.linspace(math.log(self.min_val), math.log(self.max_val), bins_num, device=dev)
                return torch.exp(v)
            get_bins._patched = True
            RAFTDepthNormalDPT5.get_bins = get_bins
        _models[variant] = m.eval()
    model = _models[variant]
    h, w = rgb.shape[:2]
    ih, iw = 616, 1064
    s = min(ih / h, iw / w)
    r = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ph, pw = ih - r.shape[0], iw - r.shape[1]
    pt, pl = ph // 2, pw // 2
    pad = cv2.copyMakeBorder(r, pt, ph - pt, pl, pw - pl, cv2.BORDER_CONSTANT, value=[123.675, 116.28, 103.53])
    mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
    t = ((torch.from_numpy(pad.transpose(2, 0, 1)).float() - mean) / std)[None]
    with torch.no_grad():
        pred, _, _ = model.inference({"input": t})
    pred = pred.squeeze().cpu().numpy()[pt:pt + r.shape[0], pl:pl + r.shape[1]]
    pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_CUBIC)
    # Metric3D canonical camera: focal 1000 at the network input scale
    return pred * (fx * s / 1000.0)


def _hf(backbone, rgb, fx):
    import torch
    from depth_backends import _load_hf
    proc, model = _load_hf(backbone)
    inp = proc(images=rgb, return_tensors="pt")
    with torch.no_grad():
        out = model(**inp)
    if backbone == "depthpro":
        # this transformers version takes no focal length: Depth Pro uses its own
        # field-of-view estimate. Harmless here, every anchor is scale-free.
        res = proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])
        return res[0]["predicted_depth"].cpu().float().numpy()
    d = out.predicted_depth.detach().squeeze().cpu().float().numpy()
    return cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)


RUN = {
    "m3d_small": lambda rgb, fx: _m3d("metric3d_vit_small", rgb, fx),
    "m3d_large": lambda rgb, fx: _m3d("metric3d_vit_large", rgb, fx),
    "depthpro": lambda rgb, fx: _hf("depthpro", rgb, fx),
    "zoedepth": lambda rgb, fx: _hf("zoedepth", rgb, fx),
    "dav2_indoor": lambda rgb, fx: _hf("dav2_indoor", rgb, fx),
    "dav2_outdoor": lambda rgb, fx: _hf("dav2_outdoor", rgb, fx),
}


def depth(rgb, fx, key, backbone, framing):
    """rgb is the frame to run on (already cropped for roi); returns depth at rgb size."""
    f = CACHE / f"ko7x_{key}_{backbone}_{framing}.npy"
    if f.exists():
        d = np.load(f).astype(np.float32)
        if d.shape == rgb.shape[:2]:
            return d
    if framing == "land" and rgb.shape[0] > rgb.shape[1]:
        d = RUN[backbone](np.ascontiguousarray(np.rot90(rgb, -1)), fx)
        d = np.ascontiguousarray(np.rot90(d, 1))
    else:
        d = RUN[backbone](rgb, fx)
    d = np.asarray(d, np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, d.astype(np.float16))
    return d
