"""Metric3D v2 backend (torch.hub, metric_depth_vit_small).

Metric3D v2's RAFT decode head hardcodes ``device="cuda"`` inside
``RAFTDepthNormalDPT5.get_bins``, which crashes on CPU-only machines. We patch
that single method after loading the model to use the model's actual device.
"""

import math

import cv2
import numpy as np
import torch

from .. import config
from .base import DepthBackend


def _patch_cpu_get_bins() -> None:
    """Make ``RAFTDepthNormalDPT5.get_bins`` device-agnostic instead of hardcoded to CUDA."""
    from mono.model.decode_heads.RAFTDepthNormalDPTDecoder5 import RAFTDepthNormalDPT5

    if getattr(RAFTDepthNormalDPT5.get_bins, "_device_patched", False):
        return

    def get_bins(self, bins_num):
        device = next(self.parameters()).device
        depth_bins_vec = torch.linspace(math.log(self.min_val), math.log(self.max_val), bins_num, device=device)
        return torch.exp(depth_bins_vec)

    get_bins._device_patched = True
    RAFTDepthNormalDPT5.get_bins = get_bins


class Metric3DBackend(DepthBackend):
    """Metric (meters) depth via Metric3D v2 ViT-Small."""

    name = "metric3d"
    higher_value_means_closer = False

    def __init__(self) -> None:
        self._model = None

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def _load(self) -> None:
        if self._model is not None:
            return
        model = torch.hub.load(
            config.METRIC3D_HUB_REPO,
            config.METRIC3D_VARIANT,
            pretrain=True,
            trust_repo=True,
        )
        _patch_cpu_get_bins()
        self._model = model.to(config.TORCH_DEVICE).eval()

    def get_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        self._load()
        height, width = image_rgb.shape[:2]
        input_height, input_width = config.METRIC3D_INPUT_SIZE

        scale = min(input_height / height, input_width / width)
        resized = cv2.resize(image_rgb, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_LINEAR)
        focal_px = config.ASSUMED_FOCAL_LENGTH_PX * scale

        pad_value = [123.675, 116.28, 103.53]
        resized_h, resized_w = resized.shape[:2]
        pad_h, pad_w = input_height - resized_h, input_width - resized_w
        pad_top, pad_left = pad_h // 2, pad_w // 2
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_h - pad_top, pad_left, pad_w - pad_left, cv2.BORDER_CONSTANT, value=pad_value
        )

        mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
        std = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]
        tensor = torch.from_numpy(padded.transpose((2, 0, 1))).float()
        tensor = ((tensor - mean) / std)[None].to(config.TORCH_DEVICE)

        with torch.no_grad():
            pred_depth, _confidence, _output_dict = self._model.inference({"input": tensor})

        pred_depth = pred_depth.squeeze()
        pred_depth = pred_depth[
            pad_top : pred_depth.shape[0] - (pad_h - pad_top),
            pad_left : pred_depth.shape[1] - (pad_w - pad_left),
        ]
        pred_depth = torch.nn.functional.interpolate(pred_depth[None, None], (height, width), mode="bilinear").squeeze()

        canonical_to_real_scale = focal_px / 1000.0
        pred_depth = pred_depth * canonical_to_real_scale
        return pred_depth.cpu().numpy().astype(np.float32)
