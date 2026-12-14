#!/usr/bin/env python3
"""
Single-image 2D-to-3D plant volume estimator.

Pipeline:
  RGB image
    -> depth estimation (Metric3D v2  OR  Depth Anything V2)
    -> HSV green/red plant mask
    -> 3D point cloud  (x,y = image plane, z = height above soil)
    -> volume integration

Metric mode  (--metric, default for robot camera):
  Uses Metric3D v2 with actual camera focal length → absolute depth in metres
  → no k calibration needed.
  volume_cm3 = Σ (depth_soil - depth_plant) × (depth_soil / fx)² × 1e6

Relative mode  (--relative):
  Uses Depth Anything V2 disparity map → needs --k calibration factor.
  volume_cm3 = k × Σ height_above_soil   (plant pixels)

Usage:
    # metric (no calibration needed — uses robot camera intrinsics)
    python reconstruct_volume.py image.jpg --viz
    python reconstruct_volume.py image.jpg --fx 604 --viz

    # relative (needs k)
    python reconstruct_volume.py image.jpg --relative --load-k k.json --viz
    python reconstruct_volume.py --calibrate img1.jpg:10.0 img2.jpg:8.72 --save-k k.json
"""

import sys
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Robot camera intrinsics from calib_color.npz
ROBOT_FX = 604.08
ROBOT_FY = 602.77
ROBOT_CX = 304.01
ROBOT_CY = 252.41

K_DEFAULT = 3.133405e-08   # from potted-plant calibration (relative mode only)
OZ_TO_CM3 = 29.5735


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_image(path: str) -> np.ndarray:
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return bgr


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

# Morphology kernel sizes were tuned on the 5712 px fixed-height photos. They are
# scaled to the image so a smaller frame gets a proportionally smaller kernel.
# Left as absolute numbers they are a silent resolution trap: on a 1400 px copy of
# the same photo the 25 px close kernel is ~4x too large relative to the content,
# which merges floor speckle into one blob big enough to beat the plant in the
# largest-component step below. On `Small fake 1` that put the mask on the
# concrete floor at the frame edge instead of on the plant. Full-resolution
# behaviour is unchanged, because the reference length IS the full resolution.
_MORPH_REF_LONG_PX = 5712
_CLOSE_AT_REF = 25
_OPEN_AT_REF = 9


def _morph_kernels(shape):
    s = max(shape[:2]) / _MORPH_REF_LONG_PX
    close_k = max(3, int(round(_CLOSE_AT_REF * s)) | 1)
    open_k = max(3, int(round(_OPEN_AT_REF * s)) | 1)
    return np.ones((close_k, close_k), np.uint8), np.ones((open_k, open_k), np.uint8)


def segment_plant(image_bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of plant pixels via HSV colour thresholding."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    green   = cv2.inRange(hsv, (25, 30, 30),   (95, 255, 255))
    red_lo  = cv2.inRange(hsv, (0,  70, 50),   (12, 255, 255))
    red_hi  = cv2.inRange(hsv, (165, 70, 50),  (180, 255, 255))
    mask = cv2.bitwise_or(green, cv2.bitwise_or(red_lo, red_hi))
    close_kernel, open_kernel = _morph_kernels(mask.shape)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  open_kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.uint8(labels == largest) * 255
    return mask > 0


# ---------------------------------------------------------------------------
# Depth backends (lazy-loaded singletons)
# ---------------------------------------------------------------------------

_da_backend = None
_m3d_backend = None


def get_da_backend():
    global _da_backend
    if _da_backend is None:
        from volume_estimator.depth.depth_anything import DepthAnythingBackend
        _da_backend = DepthAnythingBackend()
    return _da_backend


def get_metric3d_depth(image_rgb: np.ndarray, fx: float) -> np.ndarray:
    """Run Metric3D v2 with the given focal length; returns metric depth (m)."""
    global _m3d_backend
    import math, torch
    from volume_estimator import config

    if _m3d_backend is None:
        model = torch.hub.load(
            config.METRIC3D_HUB_REPO,
            config.METRIC3D_VARIANT,
            pretrain=True,
            trust_repo=True,
        )
        # patch CUDA-hardcoded get_bins so it runs on CPU
        from mono.model.decode_heads.RAFTDepthNormalDPTDecoder5 import RAFTDepthNormalDPT5
        if not getattr(RAFTDepthNormalDPT5.get_bins, "_patched", False):
            def get_bins(self, bins_num):
                dev = next(self.parameters()).device
                v = torch.linspace(math.log(self.min_val), math.log(self.max_val), bins_num, device=dev)
                return torch.exp(v)
            get_bins._patched = True
            RAFTDepthNormalDPT5.get_bins = get_bins
        _m3d_backend = model.to(config.TORCH_DEVICE).eval()

    height, width = image_rgb.shape[:2]
    input_h, input_w = 616, 1064
    scale = min(input_h / height, input_w / width)
    resized = cv2.resize(image_rgb, (int(width * scale), int(height * scale)))

    pad_h = input_h - resized.shape[0]
    pad_w = input_w - resized.shape[1]
    pad_top, pad_left = pad_h // 2, pad_w // 2
    padded = cv2.copyMakeBorder(resized, pad_top, pad_h - pad_top,
                                pad_left, pad_w - pad_left,
                                cv2.BORDER_CONSTANT,
                                value=[123.675, 116.28, 103.53])

    mean = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    std  = torch.tensor([58.395,  57.12,  57.375]).float()[:, None, None]
    t = torch.from_numpy(padded.transpose(2, 0, 1)).float()
    t = ((t - mean) / std)[None].to(next(_m3d_backend.parameters()).device)

    with torch.no_grad():
        pred, _, _ = _m3d_backend.inference({"input": t})

    pred = pred.squeeze()
    pred = pred[pad_top: pred.shape[0] - (pad_h - pad_top),
                pad_left: pred.shape[1] - (pad_w - pad_left)]
    import torch.nn.functional as F
    pred = F.interpolate(pred[None, None], (height, width), mode="bilinear").squeeze()

    # scale to real metric depth using actual focal length
    canonical_to_real = (fx * scale) / 1000.0
    return (pred * canonical_to_real).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Volume: metric mode (no k needed)
# ---------------------------------------------------------------------------

def metric_volume(depth_m: np.ndarray, plant_mask: np.ndarray, fx: float) -> dict:
    """
    Compute canopy volume in cm³ from metric depth map.

    depth_m[plant] < depth_m[soil]  (Metric3D: higher value = farther away)
    height_above_soil = depth_soil - depth_plant  (metres)
    pixel_area_m2 = (depth_soil / fx)^2   (perspective-correct)
    volume_m3 = Σ height × pixel_area
    """
    bg = ~plant_mask
    if not bg.any():
        return {'error': 'no background pixels for soil reference'}
    depth_soil = float(np.median(depth_m[bg]))

    height_m = np.clip(depth_soil - depth_m, 0.0, None)
    height_m[~plant_mask] = 0.0

    pixel_area_m2 = (depth_soil / fx) ** 2
    volume_m3 = float(np.sum(height_m[plant_mask])) * pixel_area_m2
    volume_cm3 = volume_m3 * 1e6

    return {
        'mode': 'metric',
        'depth_soil_m': round(depth_soil, 3),
        'camera_height_est_m': round(depth_soil, 3),
        'pixel_size_mm': round(depth_soil / fx * 1000, 2),
        'plant_pixels': int(plant_mask.sum()),
        'volume_cm3': round(volume_cm3, 1),
        'volume_oz': round(volume_cm3 / OZ_TO_CM3, 3),
    }


# ---------------------------------------------------------------------------
# Volume: relative mode (needs k)
# ---------------------------------------------------------------------------

def relative_volume(depth_disp: np.ndarray, plant_mask: np.ndarray, k: float) -> dict:
    """Depth Anything V2 disparity → relative volume index × k."""
    bg = ~plant_mask
    soil_level = float(np.median(depth_disp[bg])) if bg.any() else float(depth_disp.min())
    height = np.clip(depth_disp - soil_level, 0.0, None).astype(np.float32)
    height[~plant_mask] = 0.0
    rvi = float(np.sum(height[plant_mask]))
    vol_oz = k * rvi
    vol_cm3 = vol_oz * OZ_TO_CM3
    return {
        'mode': 'relative',
        'relative_volume_index': round(rvi, 2),
        'k': k,
        'plant_pixels': int(plant_mask.sum()),
        'volume_oz': round(vol_oz, 3),
        'volume_cm3': round(vol_cm3, 1),
    }, height


# ---------------------------------------------------------------------------
# 3D point cloud
# ---------------------------------------------------------------------------

def build_pointcloud(height_map: np.ndarray, plant_mask: np.ndarray,
                     subsample: int = 5):
    H, W = height_map.shape
    ys, xs = np.where(plant_mask)
    idx = np.arange(len(xs))[::subsample]
    x = xs[idx] / W
    y = (H - ys[idx]) / H
    z = height_map[ys[idx], xs[idx]]
    return x, y, z


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_visualization(image_bgr, depth, plant_mask, height_map, result, out_path):
    fig = plt.figure(figsize=(16, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    ax1.set_title('Input RGB', fontsize=12)
    ax1.axis('off')

    ax2 = fig.add_subplot(2, 2, 2)
    cmap = 'plasma_r' if result.get('mode') == 'metric' else 'plasma'
    im2 = ax2.imshow(depth, cmap=cmap)
    label = 'Metric3D v2 (metres)' if result.get('mode') == 'metric' else 'Depth Anything V2 (disparity)'
    ax2.set_title(f'Depth Map  [{label}]', fontsize=11)
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(2, 2, 3)
    overlay = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).copy()
    overlay[plant_mask] = (
        overlay[plant_mask] * 0.4 + np.array([0, 220, 60]) * 0.6
    ).clip(0, 255).astype(np.uint8)
    ax3.imshow(overlay)
    ax3.set_title(f'Plant Mask  ({result["plant_pixels"]:,} px)', fontsize=12)
    ax3.axis('off')

    ax4 = fig.add_subplot(2, 2, 4, projection='3d')
    x, y, z = build_pointcloud(height_map, plant_mask)
    ax4.scatter(x, y, z, c=z, cmap='YlGn', s=0.8, alpha=0.7)
    ax4.set_title('3D Point Cloud  (plant canopy)', fontsize=12)
    ax4.set_xlabel('X'); ax4.set_ylabel('Y')
    zlabel = 'Height (m)' if result.get('mode') == 'metric' else 'Height (disp)'
    ax4.set_zlabel(zlabel)
    ax4.tick_params(labelsize=7)

    vol = result.get('volume_cm3', '?')
    oz  = result.get('volume_oz',  '?')
    h   = result.get('camera_height_est_m')
    htxt = f'  |  Est. camera height: {h:.2f} m' if h else ''
    fig.suptitle(
        f'{result.get("image", "")}  |  Volume: {vol} cm³  ({oz} oz){htxt}',
        fontsize=12, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out_path}')


# ---------------------------------------------------------------------------
# Single image processing
# ---------------------------------------------------------------------------

def process_image(path: str, use_metric: bool, fx: float, k: float,
                  save_viz: bool) -> dict:
    bgr = load_image(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    print(f'[{Path(path).name}] depth estimation ({("metric3d" if use_metric else "depth_anything")})...')

    plant_mask = segment_plant(bgr)
    if not plant_mask.any():
        print('  WARNING: no plant pixels — using full image')
        plant_mask = np.ones(bgr.shape[:2], bool)

    if use_metric:
        depth = get_metric3d_depth(rgb, fx)
        res = metric_volume(depth, plant_mask, fx)
        # height_map for 3D viz: soil - plant depth (metres, clipped)
        soil = res.get('depth_soil_m', float(np.median(depth[~plant_mask])))
        height_map = np.clip(soil - depth, 0.0, None).astype(np.float32)
        height_map[~plant_mask] = 0.0
    else:
        depth = get_da_backend().get_depth(rgb)
        res, height_map = relative_volume(depth, plant_mask, k)

    res['image'] = Path(path).name

    if save_viz:
        stem = Path(path).stem.replace(' ', '_')
        mode = 'metric' if use_metric else 'rel'
        out_path = Path('results') / f'{stem}_{mode}_3d.png'
        save_visualization(bgr, depth, plant_mask, height_map, res, out_path)

    return res


# ---------------------------------------------------------------------------
# Calibration (relative mode only)
# ---------------------------------------------------------------------------

def calibrate(pairs: list[tuple[str, float]]) -> float:
    feats, gts = [], []
    for path, gt_oz in pairs:
        bgr = load_image(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        print(f'Processing {Path(path).name}...')
        depth = get_da_backend().get_depth(rgb)
        plant_mask = segment_plant(bgr)
        if not plant_mask.any():
            print('  WARNING: no plant pixels, skipping')
            continue
        res, _ = relative_volume(depth, plant_mask, 1.0)
        rvi = res['volume_cm3'] / OZ_TO_CM3   # k=1 → volume_oz = rvi
        feats.append(rvi)
        gts.append(gt_oz)
        print(f'  RVI={rvi:.2e},  GT={gt_oz} oz')

    feats_a = np.array(feats)
    gts_a   = np.array(gts)
    k = float(np.dot(feats_a, gts_a) / np.dot(feats_a, feats_a))
    preds = k * feats_a
    errs  = np.abs(preds - gts_a) / gts_a * 100
    print(f'\nFitted k = {k:.6e}')
    print(f'MAPE     = {errs.mean():.1f}%')
    for (path, gt), pred, err in zip(pairs, preds, errs):
        print(f'  {Path(path).name:<40}  GT={gt:.2f}  Pred={pred:.2f}  Err={err:.1f}%')
    return k


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Single-image 2D→3D plant volume estimator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('images', nargs='+',
                        help='Image files (or img:gt_oz pairs for --calibrate)')
    parser.add_argument('--metric', action='store_true', default=True,
                        help='Use Metric3D v2 for absolute volume (default)')
    parser.add_argument('--relative', action='store_true',
                        help='Use Depth Anything V2 + k factor instead')
    parser.add_argument('--fx', type=float, default=ROBOT_FX,
                        help=f'Camera focal length in pixels (default={ROBOT_FX})')
    parser.add_argument('--k', type=float, default=K_DEFAULT,
                        help=f'Relative-mode calibration constant (default={K_DEFAULT})')
    parser.add_argument('--load-k', type=str, metavar='FILE',
                        help='Load k from JSON (relative mode)')
    parser.add_argument('--save-k', type=str, metavar='FILE',
                        help='Save fitted k to JSON')
    parser.add_argument('--calibrate', action='store_true',
                        help='Fit k from img:gt_oz pairs (relative mode)')
    parser.add_argument('--viz', action='store_true',
                        help='Save 4-panel visualisation to results/')
    args = parser.parse_args()

    use_metric = not args.relative

    if args.calibrate:
        pairs = []
        for item in args.images:
            parts = item.rsplit(':', 1)
            if len(parts) != 2:
                parser.error(f'--calibrate expects img:gt_oz pairs, got: {item}')
            pairs.append((parts[0], float(parts[1])))
        k = calibrate(pairs)
        if args.save_k:
            with open(args.save_k, 'w') as f:
                json.dump({'k': k}, f, indent=2)
            print(f'Saved k -> {args.save_k}')
        return

    k = args.k
    if args.load_k:
        try:
            with open(args.load_k) as f:
                k = json.load(f)['k']
            print(f'Loaded k={k:.6e} from {args.load_k}')
        except Exception as e:
            print(f'WARNING: could not load k: {e}')

    for path in args.images:
        result = process_image(path, use_metric, args.fx, k, args.viz)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
