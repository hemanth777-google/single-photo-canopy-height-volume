#!/usr/bin/env python3
"""One interface over every monocular depth model, so pipelines differ by DESIGN.

WHY THIS EXISTS
---------------
The 2026-08-29 comparison ran two "pipelines" (Metric3D v2 and Depth Anything V2)
that were byte-identical except for one function call, and unsurprisingly the
paired Wilcoxon could not tell them apart (p = 0.615). That is a backbone ablation,
not a comparison of methods, and it is not enough to carry a benchmark section.

A real comparison needs stacks that differ in KIND. This module supplies the
geometry stage of those stacks and, critically, records what KIND of quantity each
model returns, because that changes what the next stage is allowed to do:

  kind = "metric_m"    the model claims metres. A 1-DOF scale anchor (fit the
                       ground to the known rig height) is legitimate.
  kind = "disparity"   the model returns inverse depth up to an unknown affine
                       transform. A 1-DOF scale anchor is NOT legitimate -- it
                       silently treats disparity as depth. These need the 2-DOF
                       affine fit in geometry_ops.anchor_affine_disparity.

Mixing those two up is the single easiest way to make a relative-depth model look
artificially bad, so the kind travels with the array rather than living in a
caller's assumption.

MODELS
------
  metric3d      Metric3D v2 (ViT-L, torch.hub). Metric, needs fx. The incumbent.
  dav2_indoor   Depth Anything V2 metric-indoor-small. The incumbent's twin.
  dav2_outdoor  Depth Anything V2 metric-OUTDOOR-large. The indoor head was
                always the wrong prior for a field scene; this is the fair
                version of that backbone and it is 25x the parameters.
  depthpro      Apple Depth Pro. Sharp boundaries and a predicted focal length,
                which matters here because thin leaves are most of the signal.
  zoedepth      ZoeDepth NYU-KITTI. Older metric-depth design (bins + metric
                head), included so the family is represented by more than the
                two 2024-25 models that happen to share an architecture.
  dav2_rel      Depth Anything V2 Large, RELATIVE. Best-in-class ordinal depth,
                deliberately paired with the affine anchor.

All results are cached as float16 .npy keyed by (key, backbone). Depth maps are
resampled to the RGB frame so every downstream stage sees one shape.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CACHE = Path("results/depth_cache")

# kind of quantity each backbone returns; see module docstring
KIND = {
    "metric3d": "metric_m",
    "dav2_indoor": "metric_m",
    "dav2_outdoor": "metric_m",
    "depthpro": "metric_m",
    "zoedepth": "metric_m",
    "dav2_rel": "disparity",
}

HF_ID = {
    "dav2_indoor": "depth-anything/Depth-Anything-V2-metric-indoor-small-hf",
    "dav2_outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
    "depthpro": "apple/DepthPro-hf",
    "zoedepth": "Intel/zoedepth-nyu-kitti",
    "dav2_rel": "depth-anything/Depth-Anything-V2-Large-hf",
}

# suffix used by the caches that already exist on disk, so 5.6 GB of previously
# computed Metric3D / DAv2-indoor maps is reused rather than recomputed
LEGACY_SUFFIX = {"metric3d": "m3d", "dav2_indoor": "dav2"}

_MODELS: dict = {}


def _cache_path(key: str, backbone: str) -> Path:
    suf = LEGACY_SUFFIX.get(backbone, backbone)
    return CACHE / f"{key}_{suf}.npy"


def _load_hf(backbone: str):
    """Lazy-load and memoise a HuggingFace depth model on CPU."""
    if backbone in _MODELS:
        return _MODELS[backbone]
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    mid = HF_ID[backbone]
    proc = AutoImageProcessor.from_pretrained(mid)
    model = AutoModelForDepthEstimation.from_pretrained(mid).eval()
    torch.set_grad_enabled(False)
    _MODELS[backbone] = (proc, model)
    return proc, model


def _run_hf(backbone: str, rgb: np.ndarray) -> np.ndarray:
    """Run a HF depth model and return a map at the RGB resolution."""
    import torch

    proc, model = _load_hf(backbone)
    inp = proc(images=rgb, return_tensors="pt")
    with torch.no_grad():
        out = model(**inp)

    # Depth Pro reports metres in `predicted_depth`; DAv2-metric heads do too;
    # DAv2-relative reports disparity in the same field. ZoeDepth also uses it.
    d = out.predicted_depth
    d = d.detach().squeeze().cpu().float().numpy()
    return cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)


def _run_metric3d(rgb: np.ndarray, fx: float) -> np.ndarray:
    from reconstruct_volume import get_metric3d_depth
    return get_metric3d_depth(rgb, fx)


def get_depth(rgb: np.ndarray, fx: float, key: str, backbone: str,
              use_cache: bool = True) -> tuple[np.ndarray, str, bool]:
    """Return (depth_map, kind, cache_hit) for one image and one backbone.

    `key` identifies the image for caching and must be stable across runs.
    `fx` is only consumed by Metric3D, which is camera-conditioned; the others
    infer or ignore focal length, which is itself a difference worth reporting.
    """
    if backbone not in KIND:
        raise ValueError(f"unknown backbone {backbone!r}; have {sorted(KIND)}")

    f = _cache_path(key, backbone)
    if use_cache and f.exists():
        d = np.load(f)
        if d.shape == rgb.shape[:2]:
            return d.astype(np.float32), KIND[backbone], True

    if backbone == "metric3d":
        d = _run_metric3d(rgb, fx)
    else:
        d = _run_hf(backbone, rgb)

    d = np.asarray(d, np.float32)
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)

    CACHE.mkdir(parents=True, exist_ok=True)
    # float16 halves the cache; depth precision here is ~1e-3 m, far above the
    # ~5 cm noise floor the field diagnosis measured, so this loses nothing real.
    np.save(f, d.astype(np.float16) if backbone not in LEGACY_SUFFIX else d)
    return d, KIND[backbone], False


def available() -> list[str]:
    return list(KIND)
