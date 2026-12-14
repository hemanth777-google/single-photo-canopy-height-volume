"""Project-wide constants: paths, checkerboard geometry, and camera assumptions."""

from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input image (top-down RGB photo with the checkerboard in frame).
INPUT_IMAGE = PROJECT_ROOT / "TestImage.jpg"

RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"

# Checkerboard: 7x7 INNER corners (8x8 squares), each square 2.5625 cm.
SQUARE_CM = 2.5625
INNER_COLS = 7
INNER_ROWS = 7

# Fraction of the image height (from the top) treated as the checkerboard
# zone and excluded from plant segmentation.
CHECKERBOARD_ZONE_FRACTION = 0.33

# Water-displacement reference volume used to fit each backend's calibration
# constant k (+/-5% measurement uncertainty).
KNOWN_VOLUME_CM3 = 236.0

# Assumed camera focal length in pixels, used only by Metric3D's canonical ->
# metric depth rescaling. 1000.0 is Metric3D's canonical focal length, i.e. no
# rescale is applied. The exact value barely matters here: each backend's
# calibration constant k absorbs any constant scale factor.
ASSUMED_FOCAL_LENGTH_PX = 1000.0

CUDA_AVAILABLE = torch.cuda.is_available()
TRANSFORMERS_DEVICE = 0 if CUDA_AVAILABLE else -1
TORCH_DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"

# --- Depth Anything V2 ---
DEPTH_ANYTHING_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"

# --- Metric3D v2 ---
METRIC3D_HUB_REPO = "yvanyin/metric3d"
METRIC3D_VARIANT = "metric3d_vit_small"
METRIC3D_INPUT_SIZE = (616, 1064)  # (height, width) expected by the ViT backbone

# --- PlantMDE ---
PLANTMDE_REPO_DIR = THIRD_PARTY_DIR / "PlantMDE"
PLANTMDE_CHECKPOINT = CHECKPOINTS_DIR / "plantmde.pth"
PLANTMDE_GDRIVE_FILE_ID = "1DL8ER3Tl2bZzm0CNcrFrrOoiIn_tTnuh"
PLANTMDE_ENCODER = "vits"
PLANTMDE_INPUT_SIZE = 518
