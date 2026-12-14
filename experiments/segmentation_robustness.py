#!/usr/bin/env python3
"""Which segmentation survives a change of lighting, camera, and background?

Why segmentation is the right thing to stress
---------------------------------------------
Every result in this project so far was obtained on five plants photographed on
one board, under one light, with one camera. The depth stage has been stress
tested (sensitivity_headline.py swept six knobs and the ranking held). The
segmentation stage has not been stressed at all, and it is the stage most likely
to break first outdoors, because `segment_plant()` is a fixed HSV colour box:

    green: H in [25, 95], S >= 30, V >= 30      (plus two red bands)

Fixed thresholds on H, S and V are thresholds on the CAPTURED colour, which moves
with exposure, white balance, and time of day. Nothing in the pipeline notices if
the mask silently shrinks, but volume scales with mask area, so a mask error is a
volume error of at least the same size.

What is compared
----------------
  hsv       the current fixed HSV box (reconstruct_volume.segment_plant)
  exg       Excess Green, ExG = 2G - R - B, thresholded by Otsu. The classic
            vegetation index. Otsu adapts the threshold to each image, so it
            follows a global brightness change instead of being fixed to it.
  exg_chrom Excess Green computed on CHROMATICITY, r = R/(R+G+B) etc, so
            ExG = 2r - g - b, again with Otsu. Dividing by the per-pixel sum
            cancels any factor that multiplies all three channels equally, which
            is what an exposure change is to first order. This is the variant we
            expect to be most illumination invariant, and the point of the test
            is to check that expectation rather than assume it.

Perturbations, all applied to the already-captured photo
--------------------------------------------------------
  exposure       multiply all channels by g (under and over exposure)
  white balance  multiply R and B by opposite factors (warm and cool light)
  gamma          nonlinear tone change, as from a different camera pipeline
  jpeg           recompression, as from a lower-bandwidth robot camera
These are not a substitute for genuinely new photographs. They test only
photometric transfer, not new species, poses, or backgrounds, and the report says
so. They are still the strongest transfer evidence obtainable from the five
images we currently have.

Metrics
-------
  mask IoU     overlap of the perturbed mask with the same method's own
               unperturbed mask. Measures stability of the region itself.
  area drift   median percentage change in canopy area, the quantity volume is
               most directly proportional to.
  Spearman     rank correlation of the five plants' volumes against the LiDAR
               reference, recomputed under the perturbation. This is the number
               the robot actually depends on, so it is the headline.

Everything is computed at reduced resolution (long side RES_LONG) so that the
full grid is affordable; the baseline row is also computed at full resolution to
confirm the reduction does not change the conclusion.

Output: results/segmentation_robustness.{csv,json}
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, ROOT
from reconstruct_volume import segment_plant, load_image, get_metric3d_depth, _morph_kernels
from support_surface_anchor import anchor_and_measure_support

CACHE = Path("results/depth_cache")
RES_LONG = 1400          # long side used for the perturbation grid


# ---------------------------------------------------------------------------
# Segmentation methods
# ---------------------------------------------------------------------------

def _cleanup(mask_u8, scale=1.0):
    """Shared morphology + largest-blob, so methods differ ONLY in their colour rule.

    Kernel sizes come from reconstruct_volume._morph_kernels, which derives them
    from the image size, so every method here uses the exact same cleanup as the
    production segment_plant(). The `scale` argument is accepted and ignored, kept
    so existing callers do not have to change.
    """
    close_kernel, open_kernel = _morph_kernels(mask_u8.shape)
    m = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, open_kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        m = np.uint8(labels == largest) * 255
    return m > 0


def seg_hsv(bgr, scale=1.0):
    """The production rule itself, so the baseline row is the real pipeline."""
    return segment_plant(bgr)


def _otsu_on(index_f32):
    """Otsu threshold on an arbitrary float index, keeping the HIGH side."""
    lo, hi = np.percentile(index_f32, [1, 99])
    if hi <= lo:
        return np.zeros(index_f32.shape, np.uint8)
    u8 = np.clip((index_f32 - lo) / (hi - lo), 0, 1)
    u8 = (u8 * 255).astype(np.uint8)
    _, th = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def seg_exg(bgr, scale=1.0):
    b, g, r = [c.astype(np.float32) for c in cv2.split(bgr)]
    return _cleanup(_otsu_on(2 * g - r - b), scale)


def seg_exg_chrom(bgr, scale=1.0):
    b, g, r = [c.astype(np.float32) for c in cv2.split(bgr)]
    s = r + g + b + 1e-6
    return _cleanup(_otsu_on(2 * (g / s) - (r / s) - (b / s)), scale)


def grey_world(bgr):
    """Rescale each channel to a common mean: the standard grey-world white balance.

    Added because the HSV box's one catastrophic failure below is a white-balance
    shift, and a hue threshold is only meaningful once the illuminant colour has
    been divided out. This is one line of preprocessing with a specific job, not
    a general-purpose enhancement.
    """
    f = bgr.astype(np.float32)
    means = f.reshape(-1, 3).mean(0) + 1e-6
    f *= means.mean() / means
    return np.clip(f, 0, 255).astype(np.uint8)


def seg_hsv_gw(bgr, scale=1.0):
    return seg_hsv(grey_world(bgr), scale)


def seg_support_contrast(bgr, scale=1.0):
    """Colour-agnostic: whatever sits on the support surface and differs from it.

    This is the SAM 2 prompt stage on its own (segment_plant_sam.
    find_support_and_objects), evaluated separately so we can tell how much of any
    improvement comes from the prompt rule and how much from SAM 2 itself.
    """
    from segment_plant_sam import find_support_and_objects
    _board, objects = find_support_and_objects(bgr)
    return _cleanup(objects.astype(np.uint8) * 255, scale)


def seg_sam2(bgr, scale=1.0):
    """SAM 2, prompted from the support-contrast rule. No colour rule at all."""
    from segment_plant_sam import segment_plant_sam
    return segment_plant_sam(bgr, fallback=seg_support_contrast(bgr, scale))


METHODS = {"hsv": seg_hsv, "hsv_greyworld": seg_hsv_gw,
           "exg": seg_exg, "exg_chrom": seg_exg_chrom,
           "support_contrast": seg_support_contrast, "sam2": seg_sam2}


# ---------------------------------------------------------------------------
# Perturbations
# ---------------------------------------------------------------------------

def p_identity(bgr):
    return bgr


def p_exposure(bgr, g):
    return np.clip(bgr.astype(np.float32) * g, 0, 255).astype(np.uint8)


def p_wb(bgr, f):
    """Warm (f>1) or cool (f<1) light: push R up and B down, or the reverse."""
    out = bgr.astype(np.float32)
    out[..., 2] *= f          # R
    out[..., 0] /= f          # B
    return np.clip(out, 0, 255).astype(np.uint8)


def p_gamma(bgr, gam):
    lut = (np.linspace(0, 1, 256) ** gam * 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)


def p_jpeg(bgr, q):
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else bgr


PERTURBATIONS = [("baseline", "-", p_identity)]
PERTURBATIONS += [("exposure", f"x{g}", (lambda b, g=g: p_exposure(b, g))) for g in (0.6, 0.8, 1.25, 1.6)]
PERTURBATIONS += [("white balance", f"f={f}", (lambda b, f=f: p_wb(b, f))) for f in (0.85, 1.15, 1.3)]
PERTURBATIONS += [("gamma", f"g={g}", (lambda b, g=g: p_gamma(b, g))) for g in (0.7, 1.4)]
PERTURBATIONS += [("jpeg", f"q={q}", (lambda b, q=q: p_jpeg(b, q))) for q in (50, 20)]


# ---------------------------------------------------------------------------

def load_all():
    """Reduced-resolution image, cached depth, scaled fx, and LiDAR truth per plant."""
    ref = {r["mesh"]: r["plant_L"] for r in json.load(open("results/mesh_plant_volume.json"))}
    out = []
    for photo in sorted(ROOT.glob("*.JPG")):
        stem = photo.stem.replace(" ", "_")
        bgr = load_image(str(photo))
        fx, fy, _, _, _ = intrinsics_for(str(photo))
        s = RES_LONG / max(bgr.shape[:2])
        small = cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)))
        depth = np.load(CACHE / f"{stem}_m3d.npy")
        depth = cv2.resize(depth, (small.shape[1], small.shape[0]))
        out.append({"name": photo.stem, "bgr": small, "depth": depth,
                    "fx": fx * s, "scale": s, "lidar": ref[PAIRING[photo.name]]})
    return out


def volume_L(depth, mask, fx):
    if mask.sum() < 50:
        return float("nan")
    try:
        r, _, _ = anchor_and_measure_support(depth, mask, RIG_HEIGHT_M, fx, fx)
        return r["volume_cm3"] / 1000.0
    except Exception:
        return float("nan")


def main():
    plants = load_all()
    lid = [p["lidar"] for p in plants]

    # Full-resolution baseline, to confirm the reduction is harmless.
    print("Checking that the reduced resolution does not change the baseline ...")
    full = []
    for photo in sorted(ROOT.glob("*.JPG")):
        stem = photo.stem.replace(" ", "_")
        bgr = load_image(str(photo))
        fx, _, _, _, _ = intrinsics_for(str(photo))
        full.append(volume_L(np.load(CACHE / f"{stem}_m3d.npy"), segment_plant(bgr), fx))
    sp_full = float(spearmanr(full, lid).correlation)

    base_masks, base_vols = {}, {}
    for m_name, fn in METHODS.items():
        masks = [fn(p["bgr"], p["scale"]) for p in plants]
        base_masks[m_name] = masks
        base_vols[m_name] = [volume_L(p["depth"], mk, p["fx"]) for p, mk in zip(plants, masks)]
    sp_red = float(spearmanr(base_vols["hsv"], lid).correlation)
    print(f"  full resolution HSV baseline Spearman = {sp_full:.3f}")
    print(f"  reduced ({RES_LONG}px) HSV baseline Spearman = {sp_red:.3f}")
    print(f"  -> reduction is {'harmless' if abs(sp_full - sp_red) < 1e-6 else 'NOT harmless, treat with care'}\n")

    print("=" * 100)
    print("Segmentation robustness. Spearman is against the plant-only LiDAR reference, n=5.")
    print("IoU is each method's perturbed mask against its OWN unperturbed mask (1.000 = unchanged).")
    print("=" * 100)
    header = f"{'perturbation':<22}"
    for m_name in METHODS:
        header += f"{m_name + ' IoU':>14}{m_name + ' rho':>14}"
    print(header)
    print("-" * len(header))

    rows = []
    for p_name, p_arg, p_fn in PERTURBATIONS:
        line = f"{p_name + ' ' + p_arg:<22}"
        rec = {"perturbation": p_name, "setting": p_arg}
        for m_name, fn in METHODS.items():
            ious, vols, areas = [], [], []
            for i, pl in enumerate(plants):
                mk = fn(p_fn(pl["bgr"]), pl["scale"])
                b = base_masks[m_name][i]
                inter = np.logical_and(mk, b).sum()
                union = np.logical_or(mk, b).sum()
                ious.append(inter / union if union else 0.0)
                areas.append(mk.sum() / max(b.sum(), 1))
                vols.append(volume_L(pl["depth"], mk, pl["fx"]))
            good = [v for v in vols if np.isfinite(v)]
            rho = float(spearmanr(vols, lid).correlation) if len(good) == len(vols) else float("nan")
            iou = float(np.mean(ious))
            rec[f"{m_name}_iou"] = round(iou, 3)
            rec[f"{m_name}_spearman"] = round(rho, 3) if np.isfinite(rho) else None
            rec[f"{m_name}_area_ratio"] = round(float(np.median(areas)), 3)
            line += f"{iou:>14.3f}" + (f"{rho:>14.3f}" if np.isfinite(rho) else f"{'fail':>14}")
        rows.append(rec)
        print(line)

    print("-" * len(header))
    print(f"\n{'method':<12}{'mean IoU':>11}{'worst IoU':>12}{'median area drift':>20}"
          f"{'rho held?':>12}{'worst rho':>11}")
    print("-" * 78)
    summary = {}
    non_base = [r for r in rows if r["perturbation"] != "baseline"]
    for m_name in METHODS:
        ious = [r[f"{m_name}_iou"] for r in non_base]
        rhos = [r[f"{m_name}_spearman"] for r in non_base if r[f"{m_name}_spearman"] is not None]
        drifts = [abs(1 - r[f"{m_name}_area_ratio"]) for r in non_base]
        held = sum(1 for r in rhos if r >= 0.999)
        summary[m_name] = {"mean_iou": round(float(np.mean(ious)), 3),
                           "worst_iou": round(float(np.min(ious)), 3),
                           "median_area_drift_pct": round(float(np.median(drifts)) * 100, 1),
                           "n_variants": len(non_base),
                           "n_rho_perfect": held,
                           "worst_spearman": round(float(np.min(rhos)), 3) if rhos else None}
        s = summary[m_name]
        print(f"{m_name:<12}{s['mean_iou']:>11.3f}{s['worst_iou']:>12.3f}"
              f"{s['median_area_drift_pct']:>19.1f}%{f'{held}/{len(non_base)}':>12}"
              f"{s['worst_spearman']:>11.3f}")

    json.dump({"rows": rows, "summary": summary,
               "baseline_spearman_full_res": round(sp_full, 3),
               "baseline_spearman_reduced": round(sp_red, 3),
               "res_long": RES_LONG},
              open("results/segmentation_robustness.json", "w"), indent=2)
    with open("results/segmentation_robustness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/segmentation_robustness.{csv,json}")


if __name__ == "__main__":
    main()
