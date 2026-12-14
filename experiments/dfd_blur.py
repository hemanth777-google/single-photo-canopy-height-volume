#!/usr/bin/env python3
"""Defocus blur measurement for the defocus-anchored relief study (2026-10-20).

Sparse blur at image edges by the re-blur gradient ratio (Zhuo and Sim 2011): an edge blurred by a Gaussian of
width s, re-blurred by s0, has gradient ratio R = sqrt((s^2 + s0^2) / s^2), so s = s0 / sqrt(R^2 - 1).
Run on the full-resolution photo reduced by an integer factor (noise), on strong edges only.

blur_map(path) -> dict with the blur map (sigma in FULL-resolution pixels, NaN where not measured) at the 1920 px
working frame, plus the photo's optics from EXIF.
"""
from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
ET = ROOT / "third_party/exiftool_dl/exiftool-master/exiftool"


@lru_cache(maxsize=None)
def exif(path: str) -> dict:
    j = json.loads(subprocess.run(["perl", str(ET), "-j", "-n", "-FNumber", "-FocalLength", "-AFMeasuredDepth",
                                   "-FocusPosition", "-ImageWidth", "-ImageHeight", "-LensModel", "-Model",
                                   "-FocusDistanceRange", path], capture_output=True, text=True).stdout)[0]
    return j


def load_gray(path: str, red: int):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    if red > 1:
        g = cv2.resize(g, (g.shape[1] // red, g.shape[0] // red), interpolation=cv2.INTER_AREA)
    return g, im.size


def blur_sigma(g, s0=2.0, pre=0.7, edge_pct=85.0):
    """sigma (pixels of g) at strong edges, NaN elsewhere"""
    gs = cv2.GaussianBlur(g, (0, 0), pre) if pre > 0 else g
    gx, gy = cv2.Sobel(gs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gs, cv2.CV_32F, 0, 1, ksize=3)
    b = cv2.GaussianBlur(gs, (0, 0), s0)
    bx, by = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    G, B = np.hypot(gx, gy), np.hypot(bx, by)
    # edges: local maxima of the RE-BLURRED gradient (stable for blurred edges too), strong contrast only
    Bm = cv2.dilate(B, np.ones((3, 3), np.uint8))
    thr = np.percentile(B, edge_pct)
    e = (B >= Bm - 1e-9) & (B > thr)
    R = G / np.maximum(B, 1e-6)
    s = np.full(g.shape, np.nan, np.float32)
    ok = e & (R > 1.02)
    s[ok] = s0 / np.sqrt(R[ok] ** 2 - 1.0)
    # total blur includes the pre-filter: remove it in quadrature
    s = np.sqrt(np.clip(s ** 2 - pre ** 2, 0, None))
    return s


def blur_sigma_ms(g, s0s=(1.0, 2.0, 4.0, 8.0), pre=0.7, edge_pct=85.0):
    """multi-scale: at every edge pixel keep the estimate from the re-blur width closest to the measured blur
    (the ratio method is well conditioned when s0 is near sigma and saturates when sigma >> s0)"""
    est = [blur_sigma(g, s0, pre, edge_pct) for s0 in s0s]
    out = np.full(g.shape, np.nan, np.float32)
    best = np.full(g.shape, np.inf, np.float32)
    for s0, s in zip(s0s, est):
        cond = np.abs(np.log(np.maximum(s, 1e-3) / s0))             # distance of sigma from s0 in log units
        take = np.isfinite(s) & (cond < best)
        out[take], best[take] = s[take], cond[take]
    return out


def blur_map(path: str, frame_hw, red=2, s0=2.0, pre=0.7, edge_pct=85.0, multiscale=True):
    g, (W, H) = load_gray(path, red)
    s = (blur_sigma_ms(g, pre=pre, edge_pct=edge_pct) if multiscale else blur_sigma(g, s0, pre, edge_pct)) * red
    # nearest-sample onto the working frame: keep the measured pixel with the median value per cell
    h1, w1 = frame_hw
    ys, xs = np.nonzero(np.isfinite(s))
    fy, fx = (ys * h1 / g.shape[0]).astype(int), (xs * w1 / g.shape[1]).astype(int)
    out = np.full((h1, w1), np.nan, np.float32)
    vals = s[ys, xs]
    order = np.argsort(vals)
    idx = fy[order] * w1 + fx[order]
    # median per cell via sorting: take the middle entry of each cell's run
    uniq, start, cnt = np.unique(idx, return_index=True, return_counts=True)
    out.flat[uniq] = vals[order][start + cnt // 2]
    return out, (W, H)
