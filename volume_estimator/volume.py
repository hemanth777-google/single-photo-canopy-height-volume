"""Height integration over the plant mask and calibration against a known volume."""

import numpy as np


def compute_relative_volume(
    depth: np.ndarray,
    plant_mask: np.ndarray,
    cm_per_pixel: float,
    higher_value_means_closer: bool,
) -> tuple[float, float]:
    """Integrate plant height over its mask to get area and a relative volume index.

    Args:
        depth: HxW depth/disparity map.
        plant_mask: HxW boolean mask of plant pixels.
        cm_per_pixel: checkerboard-derived scale factor.
        higher_value_means_closer: orientation of ``depth`` (see ``DepthBackend``).

    Returns:
        ``(area_cm2, relative_volume_index)``. The volume index is in
        depth-units * cm^2 and is only meaningful after calibration against a
        known reference volume (see ``fit_calibration_k``).
    """
    table_value = np.median(depth[~plant_mask])
    if higher_value_means_closer:
        height_rel = np.clip(depth - table_value, 0, None)
    else:
        height_rel = np.clip(table_value - depth, 0, None)

    pixel_area_cm2 = cm_per_pixel * cm_per_pixel
    area_cm2 = float(plant_mask.sum()) * pixel_area_cm2
    relative_volume_index = float(np.sum(height_rel[plant_mask])) * pixel_area_cm2
    return area_cm2, relative_volume_index


def fit_calibration_k(relative_volume_index: float, known_volume_cm3: float) -> float:
    """Return k such that ``relative_volume_index * k == known_volume_cm3``."""
    if relative_volume_index == 0:
        return float("nan")
    return known_volume_cm3 / relative_volume_index
