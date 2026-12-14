"""Checkerboard-based pixel-to-centimeter scale estimation."""

import cv2
import numpy as np

from . import config


def compute_cm_per_pixel(image_bgr: np.ndarray) -> float:
    """Detect the in-frame checkerboard and return the cm/pixel scale factor.

    Raises:
        RuntimeError: if the checkerboard cannot be located.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray,
        (config.INNER_COLS, config.INNER_ROWS),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        raise RuntimeError("Checkerboard not found")

    corners = cv2.cornerSubPix(
        gray,
        corners,
        (11, 11),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    ).reshape(-1, 2)

    edge_lengths_px = []
    for row in range(config.INNER_ROWS):
        row_corners = corners[row * config.INNER_COLS : (row + 1) * config.INNER_COLS]
        edge_lengths_px += [
            np.linalg.norm(row_corners[i + 1] - row_corners[i])
            for i in range(config.INNER_COLS - 1)
        ]

    return config.SQUARE_CM / np.mean(edge_lengths_px)
