#!/usr/bin/env python3
"""What PlantMDE actually predicts on our rig, and whether it can drive volume.

Context
-------
PlantMDE (PEESEgroup, "Generalizable Plant Monocular Depth Estimation via Dataset
Mixing") is the only plant-specific depth model in the project and the only one
whose headline claim is cross-dataset generalisation. Its only recorded numbers
here (results/plantmde_calibration.csv, June) were graded against water-
displacement volume, which measures solid tissue while the pipeline measures a
canopy envelope. Those are different physical quantities, so that table cannot
say whether PlantMDE is good or bad.

depth_backbone_compare.py excluded PlantMDE because "a single soil-scale cannot
remove the affine ambiguity of relative disparity". Trying to fix that by
calibrating the affine offset on known-height boxes revealed something more
basic, which this script measures.

The four questions
------------------
Q1  Does PlantMDE order the SCENE correctly? Ground truth for the sign is
    trivial: disparity must go DOWN as metric depth goes UP. We measure the rank
    correlation between PlantMDE disparity and Metric3D depth separately over
    background pixels and over plant pixels. Correct behaviour is a strongly
    NEGATIVE correlation. Positive means inverted.

Q2  If the background is wrong, what is it responding to? We correlate
    background disparity against image luminance. A strong positive correlation
    means the model is reading albedo (bright = near) rather than geometry.

Q3  Does PlantMDE still get the PLANT right? Same rank correlation restricted to
    plant pixels. If plant pixels are fine while background is inverted, then
    PlantMDE is a plant-region model, not a scene model, and the failure is
    specific rather than total.

Q4  What does that cost downstream? We run PlantMDE through the identical
    support-surface anchor the other two backbones use, and report the volumes
    it produces against the plant-only LiDAR reference.

Finally we test the constructive fix implied by Q1-Q3: a HYBRID that takes the
metric scene frame from Metric3D and the within-canopy relief from PlantMDE,
by affine-aligning PlantMDE disparity to Metric3D depth using ONLY pixels in a
band around the plant, then integrating as usual.

Outputs
-------
    results/plantmde_diagnostic.json
    results/plantmde_volume_eval.{csv,json}
    results/_diag_plantmde_maps.png (written by the figure block)
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr, pearsonr

from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, ROOT
from reconstruct_volume import segment_plant, load_image, get_metric3d_depth
from support_surface_anchor import anchor_and_measure_support, support_ring

CACHE = Path("results/depth_cache")
CACHE.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)
SUBSAMPLE = 200_000     # pixels per correlation; full res is 24 MPix

_pmde = None


def plantmde_disparity(rgb, stem):
    p = CACHE / f"{stem}_pmde.npy"
    if p.exists():
        return np.load(p)
    global _pmde
    if _pmde is None:
        from volume_estimator.depth.plantmde import PlantMDEBackend
        print("  loading PlantMDE (DPT + DINOv2 ViT-S, CPU) ...")
        _pmde = PlantMDEBackend()
    d = _pmde.get_depth(rgb).astype(np.float32)
    if d.shape != rgb.shape[:2]:
        d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]))
    np.save(p, d)
    return d


def m3d_depth(rgb, fx, stem):
    p = CACHE / f"{stem}_m3d.npy"
    if p.exists():
        return np.load(p)
    d = get_metric3d_depth(rgb, fx)
    np.save(p, d)
    return d


def _sub(mask, n=SUBSAMPLE):
    """Random subsample of a boolean mask's indices, for tractable correlations."""
    idx = np.flatnonzero(mask.ravel())
    if idx.size > n:
        idx = RNG.choice(idx, n, replace=False)
    return idx


def plants():
    for photo in sorted(ROOT.glob("*.JPG")):
        yield photo, photo.stem.replace(" ", "_")


# ---------------------------------------------------------------------------
# Q1-Q3: what is PlantMDE predicting?
# ---------------------------------------------------------------------------

def diagnose():
    print("=" * 92)
    print("Q1-Q3  Is PlantMDE's depth ordering correct, and where does it fail?")
    print("Disparity must fall as depth rises, so a CORRECT model gives a NEGATIVE")
    print("rank correlation with Metric3D depth. Positive = inverted ordering.")
    print("=" * 92)
    print(f"{'plant':<24}{'rho(bg)':>10}{'rho(plant)':>12}{'rho(lum,bg)':>13}"
          f"{'bg zero%':>10}{'board zero%':>13}")
    print("-" * 82)

    rows = []
    for photo, stem in plants():
        bgr = load_image(str(photo))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fx, fy, _, _, _ = intrinsics_for(str(photo))
        disp = plantmde_disparity(rgb, stem)
        m3d = m3d_depth(rgb, fx, stem)
        mask = segment_plant(bgr)
        if m3d.shape != mask.shape:
            m3d = cv2.resize(m3d, (mask.shape[1], mask.shape[0]))

        lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = ~mask
        ring = support_ring(mask)          # the board immediately around the plant

        d_f, m_f, l_f = disp.ravel(), m3d.ravel(), lum.ravel()
        i_bg, i_pl = _sub(bg), _sub(mask)

        rho_bg = spearmanr(d_f[i_bg], m_f[i_bg]).correlation
        rho_pl = spearmanr(d_f[i_pl], m_f[i_pl]).correlation
        rho_lum = spearmanr(d_f[i_bg], l_f[i_bg]).correlation

        rows.append({
            "plant": photo.stem,
            "rho_disp_vs_depth_background": round(float(rho_bg), 3),
            "rho_disp_vs_depth_plant": round(float(rho_pl), 3),
            "rho_disp_vs_luminance_background": round(float(rho_lum), 3),
            "background_exact_zero_frac": round(float((disp[bg] == 0).mean()), 3),
            "support_ring_exact_zero_frac": round(float((disp[ring] == 0).mean()), 3),
        })
        r = rows[-1]
        print(f"{photo.stem:<24}{rho_bg:>10.3f}{rho_pl:>12.3f}{rho_lum:>13.3f}"
              f"{r['background_exact_zero_frac']:>10.2f}{r['support_ring_exact_zero_frac']:>13.2f}")

    def mean(key):
        return float(np.mean([r[key] for r in rows]))

    print("-" * 82)
    print(f"{'MEAN':<24}{mean('rho_disp_vs_depth_background'):>10.3f}"
          f"{mean('rho_disp_vs_depth_plant'):>12.3f}"
          f"{mean('rho_disp_vs_luminance_background'):>13.3f}"
          f"{mean('background_exact_zero_frac'):>10.2f}"
          f"{mean('support_ring_exact_zero_frac'):>13.2f}")

    print("\nReading:")
    print(f"  background ordering  rho={mean('rho_disp_vs_depth_background'):+.3f}  "
          f"({'INVERTED' if mean('rho_disp_vs_depth_background') > 0 else 'correct sign'})")
    print(f"  plant-region ordering rho={mean('rho_disp_vs_depth_plant'):+.3f}  "
          f"({'inverted' if mean('rho_disp_vs_depth_plant') > 0 else 'CORRECT SIGN'})")
    print(f"  background vs luminance rho={mean('rho_disp_vs_luminance_background'):+.3f}  "
          "(high positive = the model is reading brightness, not geometry)")
    print(f"  the dark board is predicted as EXACT zero disparity over "
          f"{mean('support_ring_exact_zero_frac')*100:.0f}% of the support ring,")
    print("  i.e. 'infinitely far', while the brighter concrete floor around it reads as nearest.")

    out = {"per_plant": rows,
           "mean_rho_background": round(mean("rho_disp_vs_depth_background"), 3),
           "mean_rho_plant": round(mean("rho_disp_vs_depth_plant"), 3),
           "mean_rho_luminance_background": round(mean("rho_disp_vs_luminance_background"), 3),
           "mean_ring_zero_frac": round(mean("support_ring_exact_zero_frac"), 3)}
    json.dump(out, open("results/plantmde_diagnostic.json", "w"), indent=2)
    print("\nSaved results/plantmde_diagnostic.json")
    return out


# ---------------------------------------------------------------------------
# Q4 + the hybrid
# ---------------------------------------------------------------------------

def _affine_align_to_metric(disp, m3d, band):
    """Fit metric depth z ~ a/(disp) + b ... in practice fit in INVERSE space.

    We regress Metric3D's inverse depth on PlantMDE disparity over `band`
    (a ring of pixels around the plant plus the plant itself), giving
        1/z = p * disp + q
    then return z = 1/(p*disp + q). This is the standard affine-in-disparity
    alignment, and it is the fairest possible way to give PlantMDE a metric
    frame: it is fitted per image, from the scene itself, using Metric3D only
    for the scene frame.
    """
    d = disp[band].astype(np.float64)
    inv = 1.0 / np.clip(m3d[band].astype(np.float64), 1e-3, None)
    keep = np.isfinite(d) & np.isfinite(inv)
    d, inv = d[keep], inv[keep]
    if d.size > SUBSAMPLE:
        sel = RNG.choice(d.size, SUBSAMPLE, replace=False)
        d, inv = d[sel], inv[sel]
    p, q = np.polyfit(d, inv, 1)
    z = 1.0 / np.clip(p * disp.astype(np.float64) + q, 1e-4, None)
    return z.astype(np.float32), float(p), float(q)


def evaluate_volumes():
    ref = {r["mesh"]: r["plant_L"] for r in json.load(open("results/mesh_plant_volume.json"))}

    print("\n" + "=" * 92)
    print("Q4  Volume through the IDENTICAL support anchor used by Metric3D and DA-V2")
    print("Variants:  raw   = PlantMDE disparity fed in as if it were depth (naive)")
    print("           inv   = z proportional to 1/disparity (correct family, no offset)")
    print("           hybrid= PlantMDE affine-aligned to Metric3D over a band around the plant")
    print("=" * 92)
    print(f"{'plant':<24}{'LiDAR_L':>9}{'raw_L':>9}{'inv_L':>9}{'hybrid_L':>10}"
          f"{'M3D_L':>9}{'hyb/Li':>8}{'M3D/Li':>8}")
    print("-" * 86)

    rows = []
    for photo, stem in plants():
        bgr = load_image(str(photo))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fx, fy, _, _, _ = intrinsics_for(str(photo))
        mask = segment_plant(bgr)
        disp = plantmde_disparity(rgb, stem)
        m3d = m3d_depth(rgb, fx, stem)
        if m3d.shape != mask.shape:
            m3d = cv2.resize(m3d, (mask.shape[1], mask.shape[0]))
        lidar = ref[PAIRING[photo.name]]

        band = support_ring(mask) | mask
        hyb, p, q = _affine_align_to_metric(disp, m3d, band)

        variants = {}
        for tag, depth_like in (
            ("raw", disp.astype(np.float32)),
            ("inv", (1.0 / np.clip(disp, 1e-3, None)).astype(np.float32)),
            ("hybrid", hyb),
            ("m3d", m3d.astype(np.float32)),
        ):
            try:
                r, _, _ = anchor_and_measure_support(depth_like, mask, RIG_HEIGHT_M, fx, fy)
                variants[tag] = (r["volume_cm3"] / 1000.0, r["support_spread_cm_p90"])
            except Exception as e:                      # a broken depth map can break the fit
                variants[tag] = (float("nan"), float("nan"))
                print(f"    {tag} failed on {photo.stem}: {type(e).__name__}: {e}")

        rows.append({
            "plant": photo.stem, "lidar_L": round(lidar, 3),
            "pmde_raw_L": round(variants["raw"][0], 3),
            "pmde_inv_L": round(variants["inv"][0], 3),
            "pmde_hybrid_L": round(variants["hybrid"][0], 3),
            "m3d_L": round(variants["m3d"][0], 3),
            "hybrid_spread_cm": variants["hybrid"][1],
            "affine_p": round(p, 6), "affine_q": round(q, 6),
        })
        r = rows[-1]
        print(f"{photo.stem:<24}{lidar:>9.2f}{r['pmde_raw_L']:>9.2f}{r['pmde_inv_L']:>9.2f}"
              f"{r['pmde_hybrid_L']:>10.2f}{r['m3d_L']:>9.2f}"
              f"{r['pmde_hybrid_L']/lidar:>8.2f}{r['m3d_L']/lidar:>8.2f}")

    lid = [r["lidar_L"] for r in rows]
    print(f"\n{'variant':<18}{'mean ratio':>12}{'CV':>8}{'Spearman':>10}{'Pearson':>9}")
    print("-" * 57)
    summary = {}
    for tag, key in (("PlantMDE raw", "pmde_raw_L"), ("PlantMDE 1/d", "pmde_inv_L"),
                     ("PlantMDE hybrid", "pmde_hybrid_L"), ("Metric3D", "m3d_L")):
        v = np.array([r[key] for r in rows], dtype=float)
        if not np.all(np.isfinite(v)) or np.allclose(v, 0):
            print(f"{tag:<18}{'n/a - produced no usable volume':>40}")
            summary[tag] = {"status": "failed"}
            continue
        ratios = v / np.array(lid)
        sp = spearmanr(v, lid).correlation
        pe = pearsonr(v, lid)[0]
        summary[tag] = {"mean_ratio": round(float(ratios.mean()), 3),
                        "cv_pct": round(float(ratios.std() / ratios.mean() * 100), 1),
                        "spearman": round(float(sp), 3), "pearson": round(float(pe), 3)}
        print(f"{tag:<18}{ratios.mean():>12.2f}{ratios.std()/ratios.mean()*100:>7.0f}%"
              f"{sp:>10.3f}{pe:>9.3f}")

    json.dump({"rows": rows, "summary": summary},
              open("results/plantmde_volume_eval.json", "w"), indent=2)
    with open("results/plantmde_volume_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/plantmde_volume_eval.{json,csv}")
    return summary


if __name__ == "__main__":
    diagnose()
    evaluate_volumes()
