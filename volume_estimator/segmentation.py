"""Plant mask segmentation by color (green foliage + red/white fruit/flowers)."""

import cv2
import numpy as np

from . import config


def segment_plant(image_bgr: np.ndarray) -> np.ndarray:
    """Return a boolean mask of the largest green/red plant blob below the
    checkerboard zone."""
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    green = cv2.inRange(hsv, (25, 30, 30), (95, 255, 255))
    red_low = cv2.inRange(hsv, (0, 70, 50), (12, 255, 255))
    red_high = cv2.inRange(hsv, (165, 70, 50), (180, 255, 255))
    color_mask = cv2.bitwise_or(green, cv2.bitwise_or(red_low, red_high))

    roi = np.zeros((height, width), np.uint8)
    roi[int(height * config.CHECKERBOARD_ZONE_FRACTION) :, :] = 255
    color_mask = cv2.bitwise_and(color_mask, roi)

    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(color_mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        color_mask = np.uint8(labels == largest_label) * 255

    return color_mask > 0
