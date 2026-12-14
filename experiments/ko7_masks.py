#!/usr/bin/env python3
"""Step 3 of the 2026-09-23 known-object study: object masks.

The plant pipelines' own masks (HSV, ExG, ExG-ExR, CIVE) look for green and are
expected to fail on cardboard, white tins and an orange; they are still run in the
scoring step and reported as such. This step makes two class-agnostic masks:

  geo      the DEPLOYABLE candidate. Metric3D depth, a robust plane fitted to the
           whole frame on inverse depth (src/ground_plane.py, Tukey IRLS, the
           object is a small minority so it is down-weighted as an outlier),
           anchored at H = 1.00 m on the optical axis. Pixels more than 3 cm above
           the plane, opened, largest blob nearest the optical axis, holes filled.
           No colour is used, so shadows and floor stains do not enter.
  geo_sam  geo's bounding box (padded 4 percent) given to SAM 2 as a box prompt,
           which snaps the outline to the image edges. Rejected in favour of geo
           when SAM returns more than 3 times or less than a third of geo's area.

`reference` is the evaluation mask: geo_sam after a check by eye of every overlay
(`results/appl/ko7_masks/*.jpg`). It is NOT a pipeline stage; it lets depth +
anchor + operator be graded on the right pixels.

Writes results/appl/ko7_masks/<stem>_{geo,geo_sam}.png, overlays and a contact sheet.
Usage: venv/bin/python experiments/ko7_masks.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import depth_backends as db                          # noqa: E402
from ground_plane import fit_inverse_depth_plane    # noqa: E402
from ko7_depths import key_of                        # noqa: E402
from segment_object import SAM_LONG, load_sam        # noqa: E402
from unified_image_volumes import load_photo         # noqa: E402

OUT = ROOT / "results" / "appl" / "ko7_masks"
H_CAM = 1.00
MIN_OBJ_H = 0.03


def geo_mask(depth, fx):
    h, w = depth.shape
    Z_ref, info = fit_inverse_depth_plane(depth, np.ones_like(depth, bool), fx, fx)
    k = H_CAM / info["axis_depth_m"]
    hm = (Z_ref - depth) * k
    m = (hm > MIN_OBJ_H).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return m.astype(bool), hm
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    com = np.array(ndimage.center_of_mass(m, lab, range(1, n + 1)))
    cy, cx = com[:, 0], com[:, 1]
    dist = np.hypot(cx - w / 2, cy - h / 2) / max(h, w)
    score = np.log(sizes + 1) - 6.0 * dist          # big and central
    keep = lab == (1 + int(np.argmax(score)))
    return ndimage.binary_fill_holes(keep), hm


def sam_box(bgr, mask):
    H, W = mask.shape
    ys, xs = np.where(mask)
    pad = 0.04 * max(H, W)
    box = [max(0, xs.min() - pad), max(0, ys.min() - pad), min(W - 1, xs.max() + pad), min(H - 1, ys.max() + pad)]
    sc = SAM_LONG / max(H, W)
    small = cv2.resize(bgr, (round(W * sc), round(H * sc)))
    res = load_sam()(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), bboxes=[[c * sc for c in box]], verbose=False)
    md = res[0].masks
    if md is None or md.data is None or len(md.data) == 0:
        return mask, "sam empty, geo kept"
    m = np.any(md.data.cpu().numpy() > 0.5, axis=0).astype(np.uint8)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    r = m.sum() / max(mask.sum(), 1)
    if r > 3 or r < 1 / 3:
        return mask, f"sam area {r:.2f} x geo, geo kept"
    return ndimage.binary_fill_holes(m), f"sam area {r:.2f} x geo"


def overlay(rgb, masks, path):
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for m, col in masks:
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cnts, -1, col, 3)
    cv2.imwrite(str(path), im)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for p in sorted(glob.glob("7 Files/photos_jpg/*.jpg")):
        rgb, fx, _ = load_photo(p)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        d, _, _ = db.get_depth(rgb, fx, key_of(p), "metric3d")
        g, hm = geo_mask(d, fx)
        gs, note = sam_box(bgr, g)
        stem = key_of(p)
        cv2.imwrite(str(OUT / f"{stem}_geo.png"), g.astype(np.uint8) * 255)
        cv2.imwrite(str(OUT / f"{stem}_geo_sam.png"), gs.astype(np.uint8) * 255)
        ov = OUT / f"{stem}_overlay.jpg"
        overlay(rgb, [(g, (0, 0, 255)), (gs, (0, 200, 0))], ov)
        ys, xs = np.where(gs | g)
        y0, y1, x0, x1 = max(0, ys.min() - 60), ys.max() + 60, max(0, xs.min() - 60), xs.max() + 60
        crop = cv2.imread(str(ov))[y0:y1, x0:x1]
        crop = cv2.resize(crop, (360, int(360 * crop.shape[0] / crop.shape[1])))
        cv2.putText(crop, Path(p).stem[:22], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        tiles.append(crop)
        print(f"{Path(p).stem:30s} geo {g.mean()*100:.2f}% of frame  geo_sam {gs.mean()*100:.2f}%  {note}  "
              f"max h in geo {np.percentile(hm[g], 99)*100:.1f} cm", flush=True)
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(str(OUT / "contact_sheet.jpg"), sheet)
    print("wrote", OUT)
