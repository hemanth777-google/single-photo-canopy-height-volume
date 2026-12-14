"""Abstract interface that every depth backend implements."""

from abc import ABC, abstractmethod

import numpy as np


class DepthBackend(ABC):
    """A monocular depth estimator usable by the volume pipeline.

    Implementations must set the class attributes ``name`` and
    ``higher_value_means_closer``, and implement ``is_available`` and
    ``get_depth``. The pipeline, segmentation, and volume math are identical
    across backends; only the depth map and its orientation convention differ.
    """

    name: str

    #: True if larger values in ``get_depth``'s output mean "closer to the
    #: camera" (disparity-like, e.g. Depth Anything V2, PlantMDE). False if
    #: larger values mean "farther from the camera" (metric depth, e.g.
    #: Metric3D v2). ``volume.py`` uses this to orient height integration.
    higher_value_means_closer: bool

    @abstractmethod
    def is_available(self) -> tuple[bool, str]:
        """Check whether this backend can run.

        Returns:
            ``(True, "")`` if ready, or ``(False, instructions)`` where
            ``instructions`` explains what to do (e.g. exact commands to
            fetch a missing checkpoint).
        """

    @abstractmethod
    def get_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return a float32 depth/disparity map at the input image's resolution.

        Args:
            image_rgb: HxWx3 uint8 RGB image.

        Returns:
            HxW float32 array. Orientation follows ``higher_value_means_closer``.
        """
