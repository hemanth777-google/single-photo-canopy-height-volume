#!/usr/bin/env python3
"""
Single-image top-canopy 3D reconstruction + metric volume, for a FIXED robot camera.

Design (calibration-free / general across plants):
  A fixed top-down camera sees the soil plane at a KNOWN distance H (the rig's
  mounting height, measured once with a tape). Because H is a fixed physical
  constant -- not a per-plant learned factor -- we can anchor the monocular
  depth map to it and get metric volume for ANY plant with no per-species
  tuning.

Pipeline:
  RGB
    -> segment canopy (HSV; swap in a weed detector later)
    -> Metric3D v2 depth  (metric structure, but global scale is unreliable)
    -> anchor: rescale so median(soil depth) == H     [the calibration-free step]
    -> back-project to a metric 3D point cloud (intrinsics)
    -> volume = sum over canopy of  (H - depth) * per-pixel ground footprint

Why this is honest about its limits:
  * A single top view can only reconstruct the visible canopy SURFACE. The
    reported volume is the solid between that surface and the soil plane
    (a height-field / extruded-surface volume), not the occluded interior.
  * Anchoring fixes Metric3D's absolute scale error using the soil plane, but
    the model's *relative* canopy shape can still carry texture-driven bias
    (documented Phase-1 finding). Diagnostics below expose that.

Usage:
  python canopy_volume.py IMAGE --height 0.45 --viz --ply
  python canopy_volume.py IMAGE --height 0.45 --fx 604.08 --fy 602.77 \
      --cx 304.01 --cy 252.41 --viz --ply
"""

import sys
import json
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the tested Metric3D runner and helpers from the existing pipeline.
from reconstruct_volume import get_metric3d_depth, segment_plant, load_image

# --- Fixed robot-camera intrinsics (from calib_color.npz) -------------------
ROBOT_FX = 604.08
ROBOT_FY = 602.77
ROBOT_CX = 304.01
ROBOT_CY = 252.41

# Loud placeholder: the rig height MUST be measured. Nothing should silently
# fabricate metric scale, so we refuse to guess and force --height instead.
HEIGHT_PLACEHOLDER = None

OZ_TO_CM3 = 29.5735


# ---------------------------------------------------------------------------
# Metric anchoring + volume
# ---------------------------------------------------------------------------

def anchor_and_measure(depth_m, mask, H, fx, fy):
    """Anchor Metric3D depth to the known soil distance H, then integrate volume.

    depth_m: HxW metric depth (m), higher = farther (Metric3D convention).
    mask:    boolean canopy mask.
    H:       known camera->soil distance (m).
    Returns (result_dict, height_map_m, depth_corr_m).
    """
    bg = ~mask
    if bg.sum() < 0.02 * mask.size:
        raise ValueError(
            "Too few background/soil pixels to establish the soil reference "
            f"({int(bg.sum())} px). The plant nearly fills the frame."
        )

    soil_raw = float(np.median(depth_m[bg]))
    if soil_raw <= 0:
        raise ValueError(f"Non-positive soil depth from model: {soil_raw}")

    # The whole calibration-free step: one global scale so soil sits at H.
    scale = H / soil_raw
    depth_corr = depth_m * scale

    # Soil-fit spread: how flat/consistent the soil region is after anchoring.
    # A tight spread means the anchor is trustworthy; a wide one warns you the
    # soil estimate (and thus absolute scale) is shaky.
    soil_vals = depth_corr[bg]
    soil_spread_cm = float(np.percentile(np.abs(soil_vals - H), 90)) * 100

    # Canopy height above the soil plane (m), clipped to physical (>=0).
    height_map = np.clip(H - depth_corr, 0.0, None).astype(np.float32)
    height_map[bg] = 0.0

    # Per-pixel ground footprint at each pixel's own depth (perspective-correct).
    footprint = (depth_corr / fx) * (depth_corr / fy)  # m^2 per pixel

    vol_m3 = float(np.sum(height_map[mask] * footprint[mask]))
    vol_cm3 = vol_m3 * 1e6

    canopy_h = height_map[mask]
    result = {
        "mode": "fixed_camera_metric",
        "soil_distance_m": round(H, 4),
        "scale_correction": round(scale, 4),
        "soil_fit_spread_cm_p90": round(soil_spread_cm, 2),
        "pixel_size_mm_at_soil": round(H / fx * 1000, 3),
        "canopy_pixels": int(mask.sum()),
        "canopy_height_mean_cm": round(float(canopy_h.mean()) * 100, 2),
        "canopy_height_max_cm": round(float(canopy_h.max()) * 100, 2),
        "volume_cm3": round(vol_cm3, 1),
        "volume_oz": round(vol_cm3 / OZ_TO_CM3, 3),
    }
    return result, height_map, depth_corr


# ---------------------------------------------------------------------------
# Metric 3D point cloud (back-projection through intrinsics)
# ---------------------------------------------------------------------------

def backproject(depth_corr, mask, H, fx, fy, cx, cy):
    """Return metric canopy points (N,3) in camera frame + per-point height (m).

    X right, Y down, Z = depth along optical axis. Height above soil = H - Z.
    """
    ys, xs = np.where(mask)
    z = depth_corr[ys, xs]
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    height = (H - z).astype(np.float32)
    return pts, height


def write_ply(path, pts, colors):
    """Write an ASCII PLY point cloud. colors: (N,3) uint8 RGB."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(pts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (px, py, pz), (r, g, b) in zip(pts, colors):
            f.write(f"{px:.5f} {py:.5f} {pz:.5f} {int(r)} {int(g)} {int(b)}\n")
    print(f"Saved point cloud -> {path}  ({len(pts):,} points)")


def height_to_colors(height):
    """Map per-point height (m) to a YlGn colour ramp -> (N,3) uint8."""
    hmax = float(height.max()) if height.size and height.max() > 0 else 1.0
    norm = np.clip(height / hmax, 0, 1)
    cmap = plt.get_cmap("YlGn")
    return (cmap(norm)[:, :3] * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_visualization(image_bgr, height_map, mask, pts, pt_height, result, out_path):
    fig = plt.figure(figsize=(16, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    ax1.set_title("Input RGB", fontsize=12)
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 2, 2)
    im2 = ax2.imshow(height_map * 100, cmap="YlGn")
    ax2.set_title("Canopy height above soil (cm)", fontsize=11)
    ax2.axis("off")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = fig.add_subplot(2, 2, 3)
    overlay = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).copy()
    overlay[mask] = (overlay[mask] * 0.4 + np.array([0, 220, 60]) * 0.6).clip(0, 255).astype(np.uint8)
    ax3.imshow(overlay)
    ax3.set_title(f"Canopy mask ({result['canopy_pixels']:,} px)", fontsize=12)
    ax3.axis("off")

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    step = max(1, len(pts) // 8000)
    p = pts[::step]
    h = pt_height[::step]
    # X vs Y(image plane) with height as Z, in cm, centred.
    ax4.scatter((p[:, 0] - p[:, 0].mean()) * 100,
                (p[:, 1] - p[:, 1].mean()) * 100,
                h * 100, c=h, cmap="YlGn", s=1.0, alpha=0.7)
    ax4.set_title("Metric 3D canopy", fontsize=12)
    ax4.set_xlabel("X (cm)"); ax4.set_ylabel("Y (cm)"); ax4.set_zlabel("Height (cm)")
    ax4.tick_params(labelsize=7)

    fig.suptitle(
        f"{result.get('image','')}  |  Volume: {result['volume_cm3']} cm³ "
        f"({result['volume_oz']} oz)  |  H={result['soil_distance_m']} m  "
        f"|  soil spread(p90)={result['soil_fit_spread_cm_p90']} cm",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visualisation -> {out_path}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def process(path, H, fx, fy, cx, cy, save_viz, save_ply):
    bgr = load_image(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    stem = Path(path).stem.replace(" ", "_")

    print(f"[{Path(path).name}] segmenting canopy...")
    mask = segment_plant(bgr)
    if not mask.any():
        raise ValueError("No canopy pixels found by segmentation.")

    print(f"[{Path(path).name}] Metric3D v2 depth (CPU, ~slow)...")
    depth_m = get_metric3d_depth(rgb, fx)

    result, height_map, depth_corr = anchor_and_measure(depth_m, mask, H, fx, fy)
    result["image"] = Path(path).name

    pts, pt_height = backproject(depth_corr, mask, H, fx, fy, cx, cy)

    if result["soil_fit_spread_cm_p90"] > 5.0:
        print(f"  WARNING: soil spread {result['soil_fit_spread_cm_p90']} cm is "
              "large -> soil reference (and absolute scale) may be unreliable.")

    if save_ply:
        write_ply(Path("results") / f"{stem}_canopy.ply", pts, height_to_colors(pt_height))
    if save_viz:
        save_visualization(bgr, height_map, mask, pts, pt_height, result,
                           Path("results") / f"{stem}_canopy_3d.png")
    return result


def main():
    ap = argparse.ArgumentParser(
        description="Single-image top-canopy 3D reconstruction + metric volume (fixed camera).",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("images", nargs="+", help="RGB image file(s)")
    ap.add_argument("--height", type=float, default=HEIGHT_PLACEHOLDER,
                    help="REQUIRED: camera->soil distance H in metres (measure the rig once)")
    ap.add_argument("--fx", type=float, default=ROBOT_FX)
    ap.add_argument("--fy", type=float, default=ROBOT_FY)
    ap.add_argument("--cx", type=float, default=ROBOT_CX)
    ap.add_argument("--cy", type=float, default=ROBOT_CY)
    ap.add_argument("--viz", action="store_true", help="Save 4-panel visualisation")
    ap.add_argument("--ply", action="store_true", help="Export metric .ply point cloud")
    args = ap.parse_args()

    if args.height is None:
        ap.error("--height is required (camera->soil distance in metres). "
                 "This is the fixed rig constant that sets metric scale; "
                 "measure it once with a tape. Refusing to guess.")

    for path in args.images:
        try:
            res = process(path, args.height, args.fx, args.fy, args.cx, args.cy,
                          args.viz, args.ply)
            print(json.dumps(res, indent=2))
        except Exception as e:
            print(f"ERROR on {path}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
