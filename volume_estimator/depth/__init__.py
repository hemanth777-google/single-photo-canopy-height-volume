"""Monocular depth backends sharing a common DepthBackend interface."""

from .base import DepthBackend
from .depth_anything import DepthAnythingBackend
from .metric3d import Metric3DBackend
from .plantmde import PlantMDEBackend

BACKENDS: dict[str, type[DepthBackend]] = {
    DepthAnythingBackend.name: DepthAnythingBackend,
    Metric3DBackend.name: Metric3DBackend,
    PlantMDEBackend.name: PlantMDEBackend,
}

__all__ = [
    "DepthBackend",
    "DepthAnythingBackend",
    "Metric3DBackend",
    "PlantMDEBackend",
    "BACKENDS",
]
