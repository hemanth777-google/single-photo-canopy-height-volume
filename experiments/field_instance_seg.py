#!/usr/bin/env python3
"""Can SAM2 isolate ONE plant in a field, given only what a robot knows?

THE DIAGNOSIS THIS RESPONDS TO (experiments/seg_ceiling.py). Against LiDAR-
projected ground truth, the HSV mask has recall 0.95-0.97 but precision 0.075
on crops and 0.006 on weeds: it finds the target and fails to exclude anything
else, ending up 11x (crops) to 134x (weeds) larger than the plant. The field
problem is INSTANCE DISCRIMINATION, not detection.

WHAT THE ROBOT KNOWS AT INFERENCE. No LiDAR, no mesh, no operator. It knows the
sprayer is aimed at a target, so the target is near the image centre. Every
prompt below uses only that, so each variant is deployable as-is.

VARIANTS
  centre_point   one positive point at the image centre. This is the 2026-08-11
                 failure mode, kept as the baseline: it latched onto a single
                 leaf, 2 % of frame against a ~14 % target.
  multi_pos      5 positives spread over the central disc, no negatives.
  pos_neg        5 central positives + 4 negatives at the frame corners, which
                 are the pixels least likely to belong to a centred target.
  centre_box     a box prompt covering the central half of the frame.
  hsv_box        the bounding box of the HSV mask's centre-connected component.
                 Uses colour only to localise, never to delimit -- the failure
                 measured above is precision, and a box caps the extent.

Scored as IoU / precision / recall against the projected mask. Beating HSV's
0.075 and 0.006 is the bar; the projected mask under-covers the true canopy, so
these IoUs are conservative for every method equally.

Writes results/dataset/field_instance_seg.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from segment_plant_sam import load_sam, segment_plant_checked
from seg_ceiling import plant_blob, projected_mask

ONE_PER_SUBJECT = True          # keep SAM2 runtime sane on CPU


def _largest_at(mask, cx, cy):
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    k = lab[cy, cx]
    if k == 0:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        k = 1 + int(np.argmax(sizes))
    return lab == k


def run_sam(model, rgb, points=None, labels=None, box=None):
    try:
        if box is not None:
            res = model(rgb, bboxes=[box], verbose=False)
        else:
            res = model(rgb, points=[points], labels=[labels], verbose=False)
        m = res[0].masks
        if m is None:
            return None
        a = m.data.cpu().numpy()
        return a.sum(0) > 0 if a.ndim == 3 else a > 0
    except Exception:
        return None


def variants(model, rgb, bgr):
    H, W = rgb.shape[:2]
    cx, cy = W // 2, H // 2
    R = int(0.16 * min(H, W))
    out = {}
    out["centre_point"] = run_sam(model, rgb, [[cx, cy]], [1])
    ang = np.linspace(0, 2 * np.pi, 5)[:4]
    pos = [[cx, cy]] + [[int(cx + R * np.cos(a)), int(cy + R * np.sin(a))] for a in ang]
    out["multi_pos"] = run_sam(model, rgb, pos, [1] * len(pos))
    neg = [[int(0.04 * W), int(0.04 * H)], [int(0.96 * W), int(0.04 * H)],
           [int(0.04 * W), int(0.96 * H)], [int(0.96 * W), int(0.96 * H)]]
    out["pos_neg"] = run_sam(model, rgb, pos + neg, [1] * len(pos) + [0] * len(neg))
    out["centre_box"] = run_sam(model, rgb,
                                box=[W * 0.25, H * 0.25, W * 0.75, H * 0.75])
    try:
        hsv, _ = segment_plant_checked(bgr, method="hsv", return_info=True)
        hsv = _largest_at(hsv.astype(bool), cx, cy)
        ys, xs = np.where(hsv)
        if len(xs) > 100:
            out["hsv_box"] = run_sam(model, rgb,
                                     box=[float(xs.min()), float(ys.min()),
                                          float(xs.max()), float(ys.max())])
    except Exception:
        pass
    return out


def score(m, gt):
    if m is None or m.shape != gt.shape or m.sum() == 0:
        return None
    i = float((m & gt).sum())
    return {"iou": round(i / float((m | gt).sum()), 4),
            "precision": round(i / float(m.sum()), 4),
            "recall": round(i / float(gt.sum()), 4),
            "frac": round(float(m.mean()), 4)}


def main() -> None:
    frames = json.load(open("results/dataset/multiview_frames.json"))
    inv = {r["subject_id"]: r for r in
           json.load(open("results/dataset/inventory.json"))}
    by: dict = {}
    for f in frames:
        by.setdefault(f["subject_id"], []).append(f)

    model = load_sam()
    rows = []
    for sid, fs in sorted(by.items()):
        r = inv.get(sid)
        if not r or r["session"] not in ("S4", "S5"):
            continue                     # field only: that is the target setting
        d = Path(r["scan_dir"])
        try:
            P = plant_blob(d)
        except Exception:
            continue
        use = fs[: 1] if ONE_PER_SUBJECT else fs
        for f in use:
            jpg = d / f"{f['frame']}.jpg"
            if not jpg.exists():
                continue
            rgb = np.asarray(Image.open(jpg).convert("RGB"))
            H, W = rgb.shape[:2]
            gt = projected_mask(P, d / f"{f['frame']}.json", W, H)
            if gt is None or gt.sum() < 500:
                continue
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            t0 = time.time()
            rec = {"subject_id": sid, "subject_class": r["subject_class"],
                   "label": r["label"], "frame": f["frame"],
                   "gt_frac": round(float(gt.mean()), 4)}
            try:
                hsv, _ = segment_plant_checked(bgr, method="hsv", return_info=True)
                s = score(hsv.astype(bool), gt)
                for k, v in (s or {}).items():
                    rec[f"hsv_{k}"] = v
            except Exception:
                pass
            for name, m in variants(model, rgb, bgr).items():
                s = score(m, gt)
                for k, v in (s or {}).items():
                    rec[f"{name}_{k}"] = v
            rows.append(rec)
            print(f"  {sid:8s} {r['subject_class']:5s} hsv={rec.get('hsv_iou')} "
                  f"pt={rec.get('centre_point_iou')} multi={rec.get('multi_pos_iou')} "
                  f"posneg={rec.get('pos_neg_iou')} cbox={rec.get('centre_box_iou')} "
                  f"hbox={rec.get('hsv_box_iou')} ({time.time()-t0:.0f}s)")

    json.dump(rows, open("results/dataset/field_instance_seg.json", "w"), indent=1)
    if rows:
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open("results/dataset/field_instance_seg.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    print(f"\n{len(rows)} field frames")


if __name__ == "__main__":
    main()
