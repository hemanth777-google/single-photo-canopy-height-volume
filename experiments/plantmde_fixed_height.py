#!/usr/bin/env python3
"""Bring PlantMDE into the corrected fixed-height pipeline and grade it fairly.

Why this script exists
----------------------
PlantMDE (PEESEgroup, "Generalizable Plant Monocular Depth Estimation via
Dataset Mixing") is the only PLANT-SPECIFIC depth model in this project, and it
is the only one whose stated selling point is cross-dataset generalisation --
which is our central research question. But it has never been evaluated on the
current footing:

  * Its only recorded numbers (results/plantmde_calibration.csv, June) came from
    the checkerboard pipeline and were graded against WATER-DISPLACEMENT volume,
    which measures solid tissue (~250 cm3) while the pipeline measures a canopy
    envelope (~10 L). Those are different physical quantities, so the implied
    calibration constant k had to scatter, and it did: 0.079 -> 1.92, a 24x
    spread. That number says nothing about PlantMDE.
  * depth_backbone_compare.py deliberately excluded it, on the stated grounds
    that "a single soil-scale cannot remove the affine ambiguity of relative
    disparity". That is true but it is not a dead end -- it is a calibration
    problem with a clean solution, implemented below.

The affine problem, and how we solve it
---------------------------------------
PlantMDE is trained in DISPARITY space, so its output d relates to metric depth
z by an affine map in inverse depth:

    d = alpha / z + beta

The support-surface anchor (support_surface_anchor.py) already rescales depth so
the support plane sits at the known rig height H. A pure multiplicative factor is
therefore absorbed for free. What the anchor CANNOT absorb is beta, the disparity
offset -- with beta != 0 the map is not a similarity and heights come out wrong.

So exactly one number has to be recovered: the dimensionless offset ratio
r = beta / alpha. We recover it from RIGID OBJECTS OF KNOWN HEIGHT ONLY (the two
cardboard boxes), never from plants. Each box gives two disparities at two known
depths:

    support ring -> z = H            -> d_s
    box top face -> z = H - h_box    -> d_t

    d_t - d_s = alpha * (1/(H-h) - 1/H)   ->  alpha,  then  beta = d_s - alpha/H

Two boxes of different heights (21.5 cm and 11.5 cm) give two independent
estimates, so we can cross-validate: calibrate on one box, predict the other.
The 5 plants stay a clean test set, which is what PREREGISTRATION.md requires.

Stage 1 below is a prerequisite check that has to pass before any of this is
meaningful: all 8 photos were shot with the same camera at the same 100 cm from
the same board, so the support ring is the SAME physical surface at the SAME
distance every time. If PlantMDE's disparity is on a globally consistent scale,
the ring medians must agree across images. If they do not, no single global
calibration can exist and cross-image volume comparison needs an in-frame
reference object. Metric3D is run as the control.

Outputs
-------
    results/plantmde_scale_consistency.{csv,json}   Stage 1
    results/plantmde_affine_calib.json              Stage 2
    results/plantmde_fixed_height.{csv,json}        Stage 3 + 4
"""
import csv
import json
import statistics as st
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr, pearsonr

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, gt_oz, ROOT
from reconstruct_volume import segment_plant, load_image, get_metric3d_depth
from support_surface_anchor import anchor_and_measure_support, support_ring
from segment_object import segment_object
from canopy_volume import OZ_TO_CM3

CACHE = Path("results/depth_cache")
CACHE.mkdir(parents=True, exist_ok=True)
ND = ROOT / "new dataset"

# Known rigid objects. The vertical dimension is the LAST one in the filename,
# consistent with how depth_backbone_compare.py already treats these (footprint
# 39x27.5 cm, height 21.5 cm), and with the top-down capture geometry.
KNOWN = [
    # display name,      path,                                        h_cm,  true_L
    ("Large box", ND / "Largebox_39cmx27.5cmx21.5cm.jpeg", 21.5, 39 * 27.5 * 21.5 / 1000),
    ("Small box", ND / "smallbox_20.9cmx13.5cmx11.5cm.jpeg", 11.5, 20.9 * 13.5 * 11.5 / 1000),
    ("Orange", ND / "orange_8.72 OZ.jpeg", None, 8.72 * OZ_TO_CM3 / 1000),
]

_pmde = None


def plantmde_disparity(rgb, cache_key):
    """PlantMDE raw disparity at full image resolution. Higher = closer."""
    cpath = CACHE / f"{cache_key}_pmde.npy"
    if cpath.exists():
        return np.load(cpath)
    global _pmde
    if _pmde is None:
        from volume_estimator.depth.plantmde import PlantMDEBackend
        print("  loading PlantMDE (DPT + DINOv2 ViT-S, CPU) ...")
        _pmde = PlantMDEBackend()
    d = _pmde.get_depth(rgb).astype(np.float32)
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]))
    np.save(cpath, d)
    return d


def m3d_depth(rgb, fx, cache_key):
    cpath = CACHE / f"{cache_key}.npy"
    if cpath.exists():
        return np.load(cpath)
    d = get_metric3d_depth(rgb, fx)
    np.save(cpath, d)
    return d


def _mask_for(path, is_plant):
    bgr = load_image(str(path))
    return bgr, (segment_plant(bgr) if is_plant else segment_object(bgr, use_sam=True))


def _ring_median(depth, mask):
    """Median depth/disparity over the support ring -- the board next to the object."""
    ring = support_ring(mask)
    return float(np.median(depth[ring])), int(ring.sum())


def _top_face_value(disp, mask, pct=60):
    """Robust disparity of the object's TOP surface.

    A box viewed top-down is dominated by its top face, but the mask edges bleed
    onto the board. We take a percentile of the disparity inside an ERODED mask:
    higher disparity = closer = the top face.
    """
    k = max(3, int(0.05 * np.sqrt(mask.sum())) | 1)
    er = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    if er.sum() < 100:
        er = mask
    return float(np.percentile(disp[er], pct))


# ---------------------------------------------------------------------------
# Stage 1: is PlantMDE's disparity on a globally consistent scale?
# ---------------------------------------------------------------------------

def stage1_scale_consistency(items):
    print("\n" + "=" * 78)
    print("STAGE 1  cross-image scale consistency of the support surface")
    print("All 8 photos: same camera, same 100 cm rig height, same board.")
    print("The support ring is therefore the SAME surface at the SAME depth every time.")
    print("=" * 78)
    print(f"{'image':<34}{'PlantMDE_ring':>15}{'M3D_ring_m':>13}{'ring_px':>10}")
    print("-" * 72)

    rows = []
    for name, path, is_plant, stem in items:
        bgr, mask = _mask_for(path, is_plant)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fx, fy, _, _, _ = intrinsics_for(str(path))
        disp = plantmde_disparity(rgb, stem)
        m3d = m3d_depth(rgb, fx, f"{stem}_m3d")
        if m3d.shape != mask.shape:
            m3d = cv2.resize(m3d, (mask.shape[1], mask.shape[0]))
        p_ring, npx = _ring_median(disp, mask)
        m_ring, _ = _ring_median(m3d, mask)
        rows.append({"image": name, "plantmde_ring_disp": round(p_ring, 4),
                     "m3d_ring_depth_m": round(m_ring, 4), "ring_px": npx})
        print(f"{name:<34}{p_ring:>15.4f}{m_ring:>13.4f}{npx:>10d}")

    def spread(vals):
        return max(vals) / min(vals), st.pstdev(vals) / st.mean(vals) * 100

    p_vals = [r["plantmde_ring_disp"] for r in rows]
    m_vals = [r["m3d_ring_depth_m"] for r in rows]
    p_ratio, p_cv = spread(p_vals)
    m_ratio, m_cv = spread(m_vals)

    print("-" * 72)
    print(f"PlantMDE disparity on a constant surface: max/min={p_ratio:.2f}x  CV={p_cv:.0f}%")
    print(f"Metric3D  depth     on a constant surface: max/min={m_ratio:.2f}x  CV={m_cv:.0f}%  (control)")
    verdict = ("globally consistent" if p_cv < 10 else
               "per-image affine ambiguity -- NO single global calibration exists")
    print(f"\nVERDICT: PlantMDE is {verdict}.")

    out = {"rows": rows,
           "plantmde_maxmin": round(p_ratio, 3), "plantmde_cv_pct": round(p_cv, 1),
           "m3d_maxmin": round(m_ratio, 3), "m3d_cv_pct": round(m_cv, 1),
           "verdict": verdict}
    json.dump(out, open("results/plantmde_scale_consistency.json", "w"), indent=2)
    with open("results/plantmde_scale_consistency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return out


# ---------------------------------------------------------------------------
# Stage 2: recover the affine offset from known-height boxes only
# ---------------------------------------------------------------------------

def stage2_affine_calibration():
    """Solve d = alpha/z + beta from each box; return the offset ratio r=beta/alpha.

    r is the only quantity the support anchor cannot absorb, and it is
    dimensionless, so it is the thing worth carrying between images.
    """
    print("\n" + "=" * 78)
    print("STAGE 2  affine calibration on KNOWN-HEIGHT RIGID OBJECTS ONLY")
    print("d = alpha/z + beta, solved from two known depths per box.")
    print("No plant is used here, so the 5 plants remain a clean test set.")
    print("=" * 78)

    H = RIG_HEIGHT_M
    cal = []
    for name, path, h_cm, _true_L in KNOWN:
        if h_cm is None:
            continue  # the orange has no flat top face of known height
        bgr, mask = _mask_for(path, is_plant=False)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        disp = plantmde_disparity(rgb, path.stem.replace(" ", "_"))
        d_s, _ = _ring_median(disp, mask)
        d_t = _top_face_value(disp, mask)
        z_t = H - h_cm / 100.0
        denom = (1.0 / z_t) - (1.0 / H)
        alpha = (d_t - d_s) / denom
        beta = d_s - alpha / H
        cal.append({"object": name, "h_cm": h_cm, "d_support": round(d_s, 4),
                    "d_top": round(d_t, 4), "z_top_m": round(z_t, 4),
                    "alpha": round(alpha, 4), "beta": round(beta, 4),
                    "offset_ratio_r": round(beta / alpha, 4) if alpha else float("nan")})
        print(f"  {name:<12} h={h_cm:>5.1f} cm  d_support={d_s:7.4f}  d_top={d_t:7.4f}"
              f"  -> alpha={alpha:8.4f}  beta={beta:8.4f}  r=beta/alpha={beta/alpha:7.4f}")

    # Cross-validation: calibrate on one box, predict the other box's height.
    print("\n  Leave-one-out check (calibrate on one box, predict the other's height):")
    xval = []
    for i, c in enumerate(cal):
        other = cal[1 - i]
        a, b = c["alpha"], c["beta"]
        z_pred = a / (other["d_top"] - b)
        h_pred_cm = (H - z_pred) * 100
        err = h_pred_cm - other["h_cm"]
        xval.append({"calibrated_on": c["object"], "predicted": other["object"],
                     "true_h_cm": other["h_cm"], "pred_h_cm": round(h_pred_cm, 2),
                     "err_cm": round(err, 2),
                     "rel_err_pct": round(100 * err / other["h_cm"], 1)})
        print(f"    calib on {c['object']:<10} -> {other['object']:<10} "
              f"true {other['h_cm']:>5.1f} cm, predicted {h_pred_cm:>6.2f} cm "
              f"({100*err/other['h_cm']:+.1f}%)")

    r_vals = [c["offset_ratio_r"] for c in cal]
    r_mean = float(np.mean(r_vals))
    print(f"\n  offset ratio r: {r_vals[0]:.4f} and {r_vals[1]:.4f}  -> adopted mean r = {r_mean:.4f}")
    print("  (r=0 would mean pure inverse-depth disparity, z proportional to 1/d.)")

    out = {"per_object": cal, "cross_validation": xval, "r_adopted": round(r_mean, 5),
           "note": "r = beta/alpha, the dimensionless disparity offset the anchor cannot absorb"}
    json.dump(out, open("results/plantmde_affine_calib.json", "w"), indent=2)
    return out


def disparity_to_depth(disp, r):
    """z = alpha/(d - beta) with beta = r*alpha; alpha cancels in the anchor.

    We return alpha=1 units: z_rel = 1/(d - r). The support anchor multiplies by
    whatever constant puts the support plane at H, which is exactly alpha.
    """
    den = disp - r
    # Disparity at or below the offset means "at or beyond infinity"; clamp to a
    # large finite depth so the anchor's plane fit is not poisoned by inf/NaN.
    floor = 1e-3 * max(1.0, float(np.nanmax(np.abs(den))))
    den = np.where(den < floor, floor, den)
    return (1.0 / den).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 3 + 4: volume evaluation, with and without the offset term
# ---------------------------------------------------------------------------

def stage3_evaluate(r_adopted, items, ref):
    print("\n" + "=" * 78)
    print("STAGE 3  PlantMDE volumes through the SAME support anchor as the others")
    print("STAGE 4  ablation: r = 0 (no offset term) vs the calibrated r")
    print("=" * 78)

    rows = []
    print(f"\n{'item':<26}{'true/LiDAR_L':>13}{'PMDE_L':>9}{'ratio':>8}"
          f"{'PMDE_L(r=0)':>13}{'ratio':>8}{'spread_cm':>11}")
    print("-" * 88)
    for name, path, is_plant, stem, truth in items:
        bgr, mask = _mask_for(path, is_plant)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fx, fy, _, _, _ = intrinsics_for(str(path))
        disp = plantmde_disparity(rgb, stem)

        vals = {}
        for tag, r in (("cal", r_adopted), ("r0", 0.0)):
            z = disparity_to_depth(disp, r)
            res, _, _ = anchor_and_measure_support(z, mask, RIG_HEIGHT_M, fx, fy)
            vals[tag] = (res["volume_cm3"] / 1000.0, res["support_spread_cm_p90"],
                         res["canopy_height_mean_cm"])

        rows.append({
            "item": name, "type": "plant" if is_plant else "known",
            "true_or_lidar_L": round(truth, 3),
            "pmde_L": round(vals["cal"][0], 3),
            "pmde_ratio": round(vals["cal"][0] / truth, 3),
            "pmde_r0_L": round(vals["r0"][0], 3),
            "pmde_r0_ratio": round(vals["r0"][0] / truth, 3),
            "pmde_spread_cm": vals["cal"][1],
            "pmde_height_mean_cm": vals["cal"][2],
        })
        print(f"{name:<26}{truth:>13.3f}{vals['cal'][0]:>9.3f}"
              f"{vals['cal'][0]/truth:>8.2f}{vals['r0'][0]:>13.3f}"
              f"{vals['r0'][0]/truth:>8.2f}{vals['cal'][1]:>11.2f}")

    plants = [r for r in rows if r["type"] == "plant"]
    print("\n  5 plants vs the plant-only LiDAR reference:")
    print(f"  {'variant':<16}{'mean':>7}{'min':>7}{'max':>7}{'CV':>7}{'Spearman':>10}{'Pearson':>9}")
    print("  " + "-" * 63)
    summary = {}
    lid = [p["true_or_lidar_L"] for p in plants]
    for tag, key in (("PlantMDE cal", "pmde_L"), ("PlantMDE r=0", "pmde_r0_L")):
        img = [p[key] for p in plants]
        ratios = np.array(img) / np.array(lid)
        sp = spearmanr(img, lid).correlation
        pe = pearsonr(img, lid)[0]
        summary[tag] = {"mean_ratio": round(float(ratios.mean()), 3),
                        "min": round(float(ratios.min()), 3),
                        "max": round(float(ratios.max()), 3),
                        "cv_pct": round(float(ratios.std() / ratios.mean() * 100), 1),
                        "spearman": round(float(sp), 3), "pearson": round(float(pe), 3)}
        print(f"  {tag:<16}{ratios.mean():>7.2f}{ratios.min():>7.2f}{ratios.max():>7.2f}"
              f"{ratios.std()/ratios.mean()*100:>6.0f}%{sp:>10.3f}{pe:>9.3f}")

    json.dump({"rows": rows, "summary": summary, "r_adopted": r_adopted},
              open("results/plantmde_fixed_height.json", "w"), indent=2)
    with open("results/plantmde_fixed_height.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/plantmde_fixed_height.{json,csv}")
    return rows, summary


def main():
    ref = {r["mesh"]: r["plant_L"] for r in json.load(open("results/mesh_plant_volume.json"))}

    # (display name, path, is_plant, cache stem) for the scale check
    scale_items = [(n, p, False, p.stem.replace(" ", "_")) for n, p, _h, _t in KNOWN]
    for photo in sorted(ROOT.glob("*.JPG")):
        scale_items.append((photo.stem, photo, True, photo.stem.replace(" ", "_")))

    stage1_scale_consistency(scale_items)
    calib = stage2_affine_calibration()

    # (display name, path, is_plant, cache stem, truth_L) for the volume eval
    eval_items = [(n, p, False, p.stem.replace(" ", "_"), t) for n, p, _h, t in KNOWN]
    for photo in sorted(ROOT.glob("*.JPG")):
        eval_items.append((photo.stem, photo, True, photo.stem.replace(" ", "_"),
                           ref[PAIRING[photo.name]]))

    stage3_evaluate(calib["r_adopted"], eval_items, ref)


if __name__ == "__main__":
    main()
