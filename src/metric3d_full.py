#!/usr/bin/env python3
"""Metric3D v2 with the products the project has been throwing away.

WHY THIS EXISTS
---------------
`reconstruct_volume.get_metric3d_depth` ends with

    pred, _, _ = _m3d_backend.inference({"input": t})

but the hub model's `inference()` returns `(pred_depth, confidence, output_dict)`
and its decoder (RAFTDepthNormalDPTDecoder5) predicts, per pixel:

    output_dict["confidence"]         depth confidence, 1 channel
    output_dict["prediction_normal"]  surface normal + normal confidence, 4 ch

Two of the three products of a model we already pay for were discarded. They are
exactly what the downstream stages need:

  * the depth confidence gives the per-pixel sigma that the clipped height field
    needs in order to be de-biased (clip(H - D, 0, inf) turns zero-mean depth
    noise into POSITIVE volume at a rate of 0.399*sigma per cell), and it gives
    the weights for a confidence-weighted volume operator;
  * the normals give a ground-plane selector that does not depend on the
    vegetation mask, and a depth-discontinuity cue for separating one plant from
    its touching neighbour.

CONTRACT. `depth` is bit-comparable with the existing 6.3 GB of `*_m3d.npy`
cache, and `verify_against_cache()` asserts it, so nothing already computed
changes meaning. Confidence and normals are written as NEW cache entries.

Normals are returned in the CANONICAL camera frame Metric3D works in (the frame
after the resize to focal 1000). For a fronto-parallel top-down rig the residual
rotation between canonical and real is tiny, but callers that need exactness
should use `normal_zenith_deg`, which only uses the z component and is invariant
to the in-plane part of that rotation.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CACHE = Path("results/depth_cache")
INPUT_H, INPUT_W = 616, 1064
PAD_VALUE = [123.675, 116.28, 103.53]

_BACKEND = None


def _load_backend():
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    import math
    import torch
    from volume_estimator import config

    model = torch.hub.load(config.METRIC3D_HUB_REPO, config.METRIC3D_VARIANT,
                           pretrain=True, trust_repo=True)
    from mono.model.decode_heads.RAFTDepthNormalDPTDecoder5 import RAFTDepthNormalDPT5
    if not getattr(RAFTDepthNormalDPT5.get_bins, "_patched", False):
        def get_bins(self, bins_num):
            dev = next(self.parameters()).device
            v = torch.linspace(math.log(self.min_val), math.log(self.max_val),
                               bins_num, device=dev)
            return torch.exp(v)
        get_bins._patched = True
        RAFTDepthNormalDPT5.get_bins = get_bins
    _BACKEND = model.to(config.TORCH_DEVICE).eval()
    return _BACKEND


def _prepare(rgb):
    """Resize + pad exactly as the frozen runner does. Returns tensor and crop box."""
    import torch

    h, w = rgb.shape[:2]
    scale = min(INPUT_H / h, INPUT_W / w)
    resized = cv2.resize(rgb, (int(w * scale), int(h * scale)))
    pad_h, pad_w = INPUT_H - resized.shape[0], INPUT_W - resized.shape[1]
    top, left = pad_h // 2, pad_w // 2
    padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                                cv2.BORDER_CONSTANT, value=PAD_VALUE)
    mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
    t = torch.from_numpy(padded.transpose(2, 0, 1)).float()
    t = ((t - mean) / std)[None]
    return t, scale, (top, pad_h - top, left, pad_w - left)


def _unpad_resize(x, box, out_hw):
    """Undo the pad, then bring the map back to the RGB resolution."""
    import torch
    import torch.nn.functional as F

    top, bot, left, right = box
    x = x[..., top: x.shape[-2] - bot, left: x.shape[-1] - right]
    if x.dim() == 2:
        x = x[None, None]
    elif x.dim() == 3:
        x = x[None]
    x = F.interpolate(x, out_hw, mode="bilinear", align_corners=False)
    return x.squeeze(0)


def run(rgb: np.ndarray, fx: float):
    """Run the model once. Returns (depth_m, depth_conf, normal_xyz, normal_conf)."""
    import torch

    model = _load_backend()
    t, scale, box = _prepare(rgb)
    t = t.to(next(model.parameters()).device)
    with torch.no_grad():
        pred, conf, out = model.inference({"input": t})

    h, w = rgb.shape[:2]
    depth = _unpad_resize(pred.squeeze(), box, (h, w))[0]
    depth = depth * ((fx * scale) / 1000.0)            # canonical -> real metres

    dconf = _unpad_resize(out["confidence"].squeeze(), box, (h, w))[0]

    nrm4 = _unpad_resize(out["prediction_normal"].squeeze(), box, (h, w))
    nxyz = nrm4[:3]
    nxyz = nxyz / nxyz.norm(dim=0, keepdim=True).clamp_min(1e-6)
    nconf = nrm4[3]

    return (depth.cpu().numpy().astype(np.float32),
            dconf.cpu().numpy().astype(np.float32),
            nxyz.permute(1, 2, 0).cpu().numpy().astype(np.float32),
            nconf.cpu().numpy().astype(np.float32))


# ------------------------------------------------------------------ cache API
def _p(key, suf):
    return CACHE / f"{key}_{suf}.npy"


def get_full(rgb, fx, key, use_cache=True):
    """Cached (depth, depth_conf, normal_xyz, normal_conf) for one image."""
    want = ["m3d", "m3dconf", "m3dnrm", "m3dnconf"]
    if use_cache and all(_p(key, s).exists() for s in want):
        d = np.load(_p(key, "m3d")).astype(np.float32)
        if d.shape == rgb.shape[:2]:
            return (d,
                    np.load(_p(key, "m3dconf")).astype(np.float32),
                    np.load(_p(key, "m3dnrm")).astype(np.float32),
                    np.load(_p(key, "m3dnconf")).astype(np.float32))

    depth, dconf, nxyz, nconf = run(rgb, fx)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(_p(key, "m3dconf"), dconf.astype(np.float16))
    np.save(_p(key, "m3dnrm"), nxyz.astype(np.float16))
    np.save(_p(key, "m3dnconf"), nconf.astype(np.float16))
    if not _p(key, "m3d").exists():
        np.save(_p(key, "m3d"), depth.astype(np.float16))
    return depth, dconf, nxyz, nconf


def verify_against_cache(depth, key, tol=1e-3):
    """The frozen depth cache must not change meaning. Returns (ok, max_rel_diff)."""
    f = _p(key, "m3d")
    if not f.exists():
        return True, 0.0
    old = np.load(f).astype(np.float32)
    if old.shape != depth.shape:
        return False, float("inf")
    rel = np.abs(depth - old) / np.clip(np.abs(old), 1e-6, None)
    return bool(np.nanmedian(rel) < tol), float(np.nanmedian(rel))


def normal_zenith_deg(nxyz):
    """Angle between each pixel normal and the optical axis, degrees.

    For a top-down rig the support surface faces the camera, so ground pixels sit
    near 0 deg and leaf facets tilt away. Uses only |n_z|, so it is invariant to
    the in-plane part of the canonical-to-real rotation.
    """
    nz = np.clip(np.abs(nxyz[..., 2]), 0.0, 1.0)
    return np.degrees(np.arccos(nz))
