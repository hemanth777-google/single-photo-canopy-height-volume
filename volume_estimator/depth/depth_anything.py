"""Depth Anything V2 backend (transformers depth-estimation pipeline)."""

import cv2
import numpy as np
from PIL import Image
from transformers import pipeline as hf_pipeline

from .. import config
from .base import DepthBackend


class DepthAnythingBackend(DepthBackend):
    """Relative (disparity-like) depth via Depth Anything V2 Large."""

    name = "depth_anything"
    higher_value_means_closer = True

    def __init__(self) -> None:
        self._pipe = None

    def is_available(self) -> tuple[bool, str]:
        return True, ""

    def _load(self) -> None:
        if self._pipe is None:
            self._pipe = hf_pipeline(
                "depth-estimation",
                model=config.DEPTH_ANYTHING_MODEL_ID,
                device=config.TRANSFORMERS_DEVICE,
            )

    def get_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        self._load()
        height, width = image_rgb.shape[:2]
        result = self._pipe(Image.fromarray(image_rgb))
        depth = np.array(result["depth"], dtype=np.float32)
        return cv2.resize(depth, (width, height))
