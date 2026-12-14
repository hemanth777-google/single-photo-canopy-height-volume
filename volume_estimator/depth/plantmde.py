"""PlantMDE backend (PEESEgroup/PlantMDE, DPT + DINOv2 ViT-S, disparity output)."""

import sys
from collections import OrderedDict

import cv2
import numpy as np
import torch

from .. import config
from .base import DepthBackend

_MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


class PlantMDEBackend(DepthBackend):
    """Relative (disparity) depth via PlantMDE's DPT/DINOv2-ViT-S model."""

    name = "plantmde"
    higher_value_means_closer = True

    def __init__(self) -> None:
        self._model = None

    def is_available(self) -> tuple[bool, str]:
        if not config.PLANTMDE_REPO_DIR.exists():
            return False, (
                "PlantMDE source not found. Fetch it with:\n"
                f"  git clone https://github.com/PEESEgroup/PlantMDE.git {config.PLANTMDE_REPO_DIR}"
            )
        if not config.PLANTMDE_CHECKPOINT.exists():
            return False, (
                "PlantMDE checkpoint not found. Fetch it with:\n"
                "  pip install gdown\n"
                f"  gdown {config.PLANTMDE_GDRIVE_FILE_ID} -O {config.PLANTMDE_CHECKPOINT}"
            )
        return True, ""

    def _load(self) -> None:
        if self._model is not None:
            return
        available, message = self.is_available()
        if not available:
            raise RuntimeError(message)

        repo_path = str(config.PLANTMDE_REPO_DIR)
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from dpt.dpt import DPTModel  # noqa: E402 (path mutated above)

        state_dict = torch.load(config.PLANTMDE_CHECKPOINT, map_location="cpu")["model"]
        # Checkpoint was saved from a DataParallel-wrapped model: strip the "module." prefix.
        stripped_state_dict = OrderedDict((key[len("module.") :], value) for key, value in state_dict.items())

        model = DPTModel(**_MODEL_CONFIGS[config.PLANTMDE_ENCODER])
        model.load_state_dict(stripped_state_dict)
        self._model = model.to(config.TORCH_DEVICE).eval()

    def get_depth(self, image_rgb: np.ndarray) -> np.ndarray:
        self._load()
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        with torch.no_grad():
            depth = self._model.infer_image(image_bgr, input_size=config.PLANTMDE_INPUT_SIZE)
        return depth.astype(np.float32)
