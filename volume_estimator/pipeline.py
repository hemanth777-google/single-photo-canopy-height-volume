"""Run one image through one depth backend: scale, segmentation, depth, volume."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config
from .depth.base import DepthBackend
from .scale import compute_cm_per_pixel
from .segmentation import segment_plant
from .volume import compute_relative_volume, fit_calibration_k


@dataclass
class PipelineResult:
    method: str
    cm_per_pixel: float
    area_cm2: float
    relative_volume_index: float
    calibration_k: float
    calibrated_volume_cm3: float
    depth_map: np.ndarray
    plant_mask: np.ndarray
    image_bgr: np.ndarray


def run_pipeline(
    image_path: Path,
    backend: DepthBackend,
    known_volume_cm3: float = config.KNOWN_VOLUME_CM3,
) -> PipelineResult:
    """Run the full scale -> segmentation -> depth -> volume pipeline for one backend."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    height, width = image_bgr.shape[:2]

    cm_per_pixel = compute_cm_per_pixel(image_bgr)
    plant_mask = segment_plant(image_bgr)

    depth = backend.get_depth(image_rgb)
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height))

    area_cm2, relative_volume_index = compute_relative_volume(
        depth, plant_mask, cm_per_pixel, backend.higher_value_means_closer
    )
    calibration_k = fit_calibration_k(relative_volume_index, known_volume_cm3)
    calibrated_volume_cm3 = relative_volume_index * calibration_k

    return PipelineResult(
        method=backend.name,
        cm_per_pixel=cm_per_pixel,
        area_cm2=area_cm2,
        relative_volume_index=relative_volume_index,
        calibration_k=calibration_k,
        calibrated_volume_cm3=calibrated_volume_cm3,
        depth_map=depth,
        plant_mask=plant_mask,
        image_bgr=image_bgr,
    )


def save_depth_visualization(result: PipelineResult, output_path: Path) -> None:
    """Save a colorized depth map for visual inspection."""
    normalized = cv2.normalize(result.depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(output_path), colored)


def save_overlay_visualization(result: PipelineResult, output_path: Path) -> None:
    """Save the input image with the plant mask tinted and outlined."""
    mask_u8 = result.plant_mask.astype(np.uint8)
    tinted = result.image_bgr.copy()
    tinted[result.plant_mask] = (0, 255, 0)
    overlay = cv2.addWeighted(result.image_bgr, 0.7, tinted, 0.3, 0)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 2)
    cv2.imwrite(str(output_path), overlay)
