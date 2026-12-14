#!/usr/bin/env python3
"""Stress-test the Spearman 1.00 / Pearson 0.98 headline before anyone quotes it.

The result rests on n=5 and on several hand-picked constants (ring padding, the
Otsu separation threshold, the LiDAR crop radius, the min-height cutoff). A
correlation of 1.00 on five items is exactly the kind of number that evaporates
when a knob moves, so this sweeps each knob independently and reports whether the
ranking survives.

It also runs a leave-one-out check: with n=5, dropping any single plant leaves 4,
and if the perfect ranking depends on one particular plant that is worth knowing.
"""
import json
import itertools
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy import ndimage
from scipy.stats import spearmanr, pearsonr

import support_surface_anchor as ssa
import mesh_plant_volume as mpv
from fixed_height_pipeline import intrinsics_for, RIG_HEIGHT_M, PAIRING, ROOT
from reconstruct_volume import segment_plant, load_image

CACHE = Path("results/depth_cache")

# Cache the per-image inputs once; the sweeps only change cheap post-processing.
_IMG = {}
for _p in sorted(ROOT.glob("*.JPG")):
    _bgr = load_image(str(_p))
    _fx, _fy, _, _, _ = intrinsics_for(str(_p))
    _mask = segment_plant(_bgr)
    _d = np.load(CACHE / f"{_p.stem.replace(' ', '_')}_m3d.npy")
    if _d.shape != _mask.shape:
        _d = cv2.resize(_d, (_mask.shape[1], _mask.shape[0]))
    _IMG[_p.name] = (_d, _mask, _fx, _fy)

_MESH = {}
for _d in sorted(ROOT.glob("2026*")):
    if _d.is_dir():
        _MESH[_d.name] = (trimesh.load(_d / "export_refined.obj", force="mesh"), _d)


def image_volumes(ring_pad=None, sep_frac=None, use_plane=True):
    old_pad, old_sep = ssa.RING_PAD, ssa.SEP_FRAC
    if ring_pad is not None:
        ssa.RING_PAD = ring_pad
    if sep_frac is not None:
        ssa.SEP_FRAC = sep_frac
    try:
        out = {}
        for name, (d, mask, fx, fy) in _IMG.items():
            r, _, _ = ssa.anchor_and_measure_support(d, mask, RIG_HEIGHT_M, fx, fy,
                                                     use_plane=use_plane)
            out[name] = r["volume_cm3"] / 1000
        return out
    finally:
        ssa.RING_PAD, ssa.SEP_FRAC = old_pad, old_sep


def lidar_volumes(crop_r=None, min_h=None, cell_m=None):
    old = (mpv.CROP_R, mpv.MIN_H, mpv.CELL_M)
    if crop_r is not None:
        mpv.CROP_R = crop_r
    if min_h is not None:
        mpv.MIN_H = min_h
    if cell_m is not None:
        mpv.CELL_M = cell_m
    try:
        return {k: mpv.plant_heightfield(m, d)["plant_L"] for k, (m, d) in _MESH.items()}
    finally:
        mpv.CROP_R, mpv.MIN_H, mpv.CELL_M = old


def score(img, lid):
    names = sorted(_IMG)
    a = [img[n] for n in names]
    b = [lid[PAIRING[n]] for n in names]
    return spearmanr(a, b).correlation, pearsonr(a, b)[0], np.array(a), np.array(b)


def line(tag, img, lid):
    s, p, a, b = score(img, lid)
    r = a / b
    flag = "" if s >= 0.999 else "   <-- ranking changed"
    print(f"{tag:<34}{s:>9.3f}{p:>9.3f}{r.mean():>9.2f}{r.std()/r.mean()*100:>7.0f}%{flag}")


def main():
    base_img, base_lid = image_volumes(), lidar_volumes()
    print(f"{'variant':<34}{'Spearman':>9}{'Pearson':>9}{'ratio':>9}{'CV':>8}")
    print("-" * 70)
    line("BASELINE", base_img, base_lid)

    print("\n-- image-side knobs --")
    for pad in (0.35, 0.45, 0.60, 0.80, 1.00):
        line(f"ring_pad={pad}", image_volumes(ring_pad=pad), base_lid)
    for sep in (0.03, 0.06, 0.10, 0.20):
        line(f"otsu_sep_frac={sep}", image_volumes(sep_frac=sep), base_lid)
    line("support median (no plane fit)", image_volumes(use_plane=False), base_lid)

    print("\n-- LiDAR-reference knobs --")
    for cr in (0.30, 0.35, 0.45, 0.60):
        line(f"crop_R={cr}m", base_img, lidar_volumes(crop_r=cr))
    for mh in (0.01, 0.02, 0.04, 0.06):
        line(f"min_h={mh*100:.0f}cm", base_img, lidar_volumes(min_h=mh))
    for cm in (0.005, 0.01, 0.02, 0.03):
        line(f"cell={cm*100:.1f}cm", base_img, lidar_volumes(cell_m=cm))

    print("\n-- leave-one-out (n=4) --")
    names = sorted(_IMG)
    a = np.array([base_img[n] for n in names])
    b = np.array([base_lid[PAIRING[n]] for n in names])
    for i, n in enumerate(names):
        k = [j for j in range(len(names)) if j != i]
        s = spearmanr(a[k], b[k]).correlation
        p = pearsonr(a[k], b[k])[0]
        print(f"{'drop ' + n[:26]:<34}{s:>9.3f}{p:>9.3f}")

    print("\n-- how likely is Spearman 1.00 by chance with n=5? --")
    perms = list(itertools.permutations(range(5)))
    exact = sum(1 for p in perms if spearmanr(p, range(5)).correlation >= 0.999)
    print(f"   {exact}/{len(perms)} random orderings score 1.000  ->  p = {exact/len(perms):.4f}")


if __name__ == "__main__":
    main()
