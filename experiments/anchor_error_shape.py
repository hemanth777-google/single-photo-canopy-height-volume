#!/usr/bin/env python3
"""What SHAPE is the background-depth error? (tilt vs bowl vs noise)

Context: the median anchor assumes the background is one flat level at H, and
reports `soil_fit_spread_cm_p90` as a trust diagnostic. That spread is large for
BOTH backbones -- 12-19 cm for Metric3D, 32-43 cm for DA-V2 -- on a table that is
physically flat to a few mm. Before concluding "DA-V2 is the worse backbone" we
need to know whether that spread is structured error the anchor could remove or
genuine per-pixel noise it cannot.

So we decompose the background depth field into nested model fits:

  const     depth = c                (what the median anchor assumes)
  plane     depth = ax + by + c      (camera not perpendicular / table tilted)
  quad      depth = quadratic(x,y)   (radial bowl -- a model-side artifact)

and report the p90 residual of each. If plane << const the error is a fixable
TILT. If quad << plane there is a bowl. If all three are similar the error is
unstructured noise and no anchor can rescue it.

Reads only cached depth maps -- no model inference.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, ROOT
from reconstruct_volume import segment_plant, load_image
from segment_object import segment_object

CACHE = Path("results/depth_cache")
ND = ROOT / "new dataset"

# (display name, image path, m3d cache stem, dav2 cache stem, is_known_object)
ITEMS = [
    ("Large box", ND / "Largebox_39cmx27.5cmx21.5cm.jpeg",
     "Largebox_39cmx27.5cmx21.5cm_m3d", "Large_box_dav2", True),
    ("Orange", ND / "orange_8.72 OZ.jpeg",
     "orange_8.72_OZ_m3d", "Orange_dav2", True),
]
for _p in sorted(ROOT.glob("*.JPG")):
    _stem = _p.stem.replace(" ", "_")
    ITEMS.append((_p.stem, _p, f"{_stem}_m3d", f"{_stem}_dav2", False))


def fit_residual_p90(depth, bg, design):
    """Robust-ish LSQ fit of `design` to background depth; p90 |residual| in cm.

    Trims the outer 15% of depths first so the floor (a genuinely different
    surface that also lands in the background mask) does not drag the fit.
    """
    ys, xs = np.where(bg)
    z = depth[bg]
    lo, hi = np.percentile(z, [15, 85])
    keep = (z >= lo) & (z <= hi)
    xs, ys, z = xs[keep], ys[keep], z[keep]

    # normalise coords so the quadratic terms stay well conditioned
    h, w = depth.shape
    u = (xs - w / 2) / w
    v = (ys - h / 2) / h
    one = np.ones_like(u, dtype=np.float64)

    cols = {"const": [one],
            "plane": [u, v, one],
            "quad":  [u * u, v * v, u * v, u, v, one]}[design]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    resid = z - A @ coef
    return float(np.percentile(np.abs(resid), 90)), coef


def tilt_cm(coef, depth_shape):
    """Peak-to-peak height swing (cm) the fitted plane spans across the frame."""
    a, b, _ = coef
    return float(abs(a) + abs(b)) * 100


def analyse(depth_raw, mask, label):
    """Anchor to H by the median (as the pipeline does), then decompose."""
    bg = ~mask
    scale = RIG_HEIGHT_M / float(np.median(depth_raw[bg]))
    depth = depth_raw * scale  # metres, background centred on H

    r_const, _ = fit_residual_p90(depth, bg, "const")
    r_plane, c_plane = fit_residual_p90(depth, bg, "plane")
    r_quad, _ = fit_residual_p90(depth, bg, "quad")

    # the number the pipeline actually prints (deviation from H, not from a fit)
    pipeline_spread = float(np.percentile(np.abs(depth[bg] - RIG_HEIGHT_M), 90)) * 100

    return {
        "backbone": label,
        "pipeline_spread_cm": round(pipeline_spread, 1),
        "resid_const_cm": round(r_const * 100, 1),
        "resid_plane_cm": round(r_plane * 100, 1),
        "resid_quad_cm": round(r_quad * 100, 1),
        "plane_tilt_cm": round(tilt_cm(c_plane, depth.shape), 1),
        "explained_by_plane_pct": round(100 * (1 - r_plane / r_const), 0) if r_const else None,
        "explained_by_quad_pct": round(100 * (1 - r_quad / r_const), 0) if r_const else None,
    }


def main():
    rows = []
    print(f"{'item':<26}{'model':<7}{'pipe':>7}{'const':>7}{'plane':>7}{'quad':>7}"
          f"{'tilt':>7}{'pl.expl':>9}{'qd.expl':>9}")
    print("-" * 86)

    for name, path, m3d_key, dav2_key, is_known in ITEMS:
        bgr = load_image(str(path))
        mask = segment_object(bgr, use_sam=True) if is_known else segment_plant(bgr)

        for label, key in (("M3D", m3d_key), ("DAv2", dav2_key)):
            f = CACHE / f"{key}.npy"
            if not f.exists():
                print(f"{name:<26}{label:<7}  (no cached depth: {f.name})")
                continue
            depth = np.load(f)
            if depth.shape != mask.shape:
                depth = cv2.resize(depth, (mask.shape[1], mask.shape[0]))
            r = analyse(depth, mask, label)
            r["item"] = name
            r["type"] = "known" if is_known else "plant"
            rows.append(r)
            print(f"{name:<26}{label:<7}{r['pipeline_spread_cm']:>7.1f}"
                  f"{r['resid_const_cm']:>7.1f}{r['resid_plane_cm']:>7.1f}"
                  f"{r['resid_quad_cm']:>7.1f}{r['plane_tilt_cm']:>7.1f}"
                  f"{r['explained_by_plane_pct']:>8.0f}%{r['explained_by_quad_pct']:>8.0f}%")

    print("\nColumns: pipe = spread the pipeline reports (|depth-H|). const/plane/quad = p90")
    print("residual after fitting that model to the background. tilt = peak-to-peak swing of")
    print("the fitted plane. *.expl = how much of the const residual that model removes.")

    out = Path("results/anchor_error_shape.json")
    json.dump(rows, open(out, "w"), indent=2)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
