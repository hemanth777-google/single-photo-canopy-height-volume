#!/usr/bin/env python3
"""Every segmentation rule the benchmark can put in front of a geometry stage.

The project has used an ad-hoc HSV box since the beginning and has measured it
badly (recall 0.95-0.97, precision 0.075 on crops and 0.006 on weeds against the
projected-LiDAR masks). It has never been compared against the rules the
precision-agriculture literature actually uses, which are colour INDICES with a
data-driven threshold rather than a hand-placed hue window. That is a gap a
benchmark section cannot have.

Rules provided
--------------
  hsv              the incumbent hand-tuned HSV box (frozen code, imported)
  support_contrast the 2026-08-10 learn-the-support-colour rule (frozen code)
  sam2             SAM 2 with the support-contrast geometric prompt (frozen code)
  exg              Excess Green, ExG = 2g - r - b on chromatic coordinates, with
                   an Otsu threshold. Woebbecke et al. 1995; still the default
                   vegetation index in agricultural machine vision.
  exgr             ExG - ExR. Meyer & Neto 2008. Suppresses the reddish soil that
                   pure ExG leaves behind, which is the dominant HSV failure here.
  cive             Colour Index of Vegetation Extraction, Kataoka et al. 2003.
                   A different linear discriminant fitted for crop/soil.
  otsu_lab_a       Otsu on the Lab a* channel: green-magenta opponency, no
                   assumption about brightness or saturation.

All indices are computed on CHROMATIC coordinates (r = R/(R+G+B), etc.) so a
white-balance shift scales all three channels alike and cancels. That is the
specific failure the 2026-08-11 robustness test found in the HSV box, where a
1.3x white-balance shift kept only 12% of the mask area and collapsed the
ranking from 1.000 to 0.000, so it is the right thing to fix in a challenger.

Every rule returns a boolean mask plus the same `mask_quality` info dict the
frozen gate produces, so the harness can report gate pass/fail identically
across rules.
"""
from __future__ import annotations

import cv2
import numpy as np

from segment_plant_sam import mask_quality, segment_plant_checked

MIN_FRAC = 1e-4      # below this the mask is empty for our purposes


def _chromatic(bgr):
    """r, g, b in [0,1] normalised by intensity -> white-balance robust."""
    x = bgr.astype(np.float32)[..., ::-1] / 255.0          # RGB
    s = x.sum(2, keepdims=True)
    s[s < 1e-6] = 1e-6
    c = x / s
    return c[..., 0], c[..., 1], c[..., 2]


def _otsu_on(index):
    """Otsu threshold on a float index, returned as a boolean mask."""
    fin = index[np.isfinite(index)]
    if fin.size == 0:
        return np.zeros(index.shape, bool)
    lo, hi = np.percentile(fin, [0.5, 99.5])
    if hi - lo < 1e-9:
        return np.zeros(index.shape, bool)
    q = np.clip((index - lo) / (hi - lo), 0, 1)
    u8 = (q * 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return u8 > t


def _clean(mask, shape):
    """Same morphology contract as the frozen segmenter: resolution-relative."""
    ref = 5712.0
    k = max(3, int(round(25 * max(shape[:2]) / ref)) | 1)
    ko = max(3, int(round(9 * max(shape[:2]) / ref)) | 1)
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return m.astype(bool)


def exg(bgr):
    r, g, b = _chromatic(bgr)
    return _clean(_otsu_on(2 * g - r - b), bgr.shape)


def exgr(bgr):
    r, g, b = _chromatic(bgr)
    return _clean(_otsu_on((2 * g - r - b) - (1.4 * r - g)), bgr.shape)


def cive(bgr):
    r, g, b = _chromatic(bgr)
    # CIVE is defined so that LOW values are vegetation; negate for consistency
    return _clean(_otsu_on(-(0.441 * r - 0.811 * g + 0.385 * b + 18.78745)),
                  bgr.shape)


def otsu_lab_a(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    # a* low = green. Negate so vegetation is the high class.
    return _clean(_otsu_on(-lab[..., 1].astype(np.float32)), bgr.shape)


_INDEX = {"exg": exg, "exgr": exgr, "cive": cive, "otsu_lab_a": otsu_lab_a}
FROZEN = {"hsv", "support_contrast", "sam2"}
ALL = sorted(FROZEN | set(_INDEX))


def segment(bgr, method: str):
    """Return (mask, info). `info` always carries the frozen quality gate."""
    if method in FROZEN:
        mask, info = segment_plant_checked(bgr, method=method, return_info=True)
        return mask.astype(bool), info
    if method not in _INDEX:
        raise ValueError(f"unknown segmenter {method!r}; have {ALL}")
    mask = _INDEX[method](bgr)
    if mask.mean() < MIN_FRAC:
        return mask, {"ok": False, "reason": "empty", "frac": float(mask.mean())}
    try:
        info = mask_quality(mask)
    except Exception as e:                       # gate needs a findable support
        info = {"ok": False, "reason": f"gate_error:{type(e).__name__}",
                "frac": float(mask.mean())}
    return mask, info
