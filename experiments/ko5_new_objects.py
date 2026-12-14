#!/usr/bin/env python3
"""Five more known objects (professor's request, 2026-10-05): Experiment 7.

`New 5 Objects/`: five ProRAW DNG photos straight down from 100 cm on the same
concrete floor as Experiment 6, decoded to `New 5 Objects/photos_jpg/` exactly as
the Experiment 6 photos (rawpy 0.27, camera white balance, 8064 x 6048), plus four
object-mode LiDAR scans (the bottle has no scan).

Hand measurements (Hemanth, 2026-10-05):
  brown basketball   "diameter 74.2 cm"  -> this is the CIRCUMFERENCE (a size-7 ball
  orange basketball  "diameter 74.9 cm"     is 74.9 cm round); the LiDAR scans read
  volleyball         "diameter 65.5 cm"     19-22 cm across and tall, so D = C / pi
  red carton         H 22.5, W 9.5 (square milk carton standing upright); the
                     "1.89 gallon" is the 1.89 litre (half gallon) label capacity
  bottle             H 19.5, D 4.5, standing upright; 8 fl oz label capacity
Truth volume follows the Experiment 6 rules: box L x B x H, cylinder pi D^2 H / 4,
sphere pi D^3 / 6. Label capacities are stored beside them, not used for scoring.

Everything is run exactly as for Experiment 6, nothing re-chosen or re-fitted on
these five: geometric object mask (ko7_masks.geo_mask, checked by eye), P1 P2 P3
P18 P20 with that mask (ko7_pipelines 'geo'), P21-P24 (ko7_final settings), P25
with the relief calibration fitted on the eight Experiment 6 objects (as for the
Experiment 3 objects), the 'Improved' height (object_height_v2 winner), and the
LiDAR object-scan operator (ko7_truth.scan_object).

Writes results/appl/ko5_new_objects.json (+ masks in results/appl/ko7_masks/)
Usage: venv/bin/python experiments/ko5_new_objects.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import depth_backends as db                                              # noqa: E402
from known_object_validation import DEPTHS, PIPES, SEGS, get_depths, get_masks, run_pipe  # noqa: E402
from ko7_depths import key_of                                            # noqa: E402
from ko7_final import PIPES as KO_PIPES                                  # noqa: E402
from ko7_heights import measure                                          # noqa: E402
from ko7_masks import OUT as MASK_DIR, geo_mask, overlay, sam_box        # noqa: E402
from ko7_truth import scan_object                                        # noqa: E402
from ko7_zoom import zoom_maps                                           # noqa: E402
from unified_image_volumes import load_photo                             # noqa: E402

A = ROOT / "results" / "appl"
D = Path("New 5 Objects")
OLD = ["P1", "P2", "P3", "P18", "P20"]

# photo stem, scan folder, shape, L, B, H (cm), label capacity (litres) or None
OBJECTS = [
    ("Brown Basketball",  "Brown Basketball",  "sphere",   74.2 / math.pi, 74.2 / math.pi, 74.2 / math.pi, None),
    ("Orange Basketball", "Orange Basketball", "sphere",   74.9 / math.pi, 74.9 / math.pi, 74.9 / math.pi, None),
    ("Volleyball",        "Volley Ball",       "sphere",   65.5 / math.pi, 65.5 / math.pi, 65.5 / math.pi, None),
    ("Red Can",           "Red Can",           "box",      9.5, 9.5, 22.5, 1.89),
    ("Bottle",            None,                "cylinder", 4.5, 4.5, 19.5, 8 * 0.0295735),
]


def true_volume(shape, L, B, H):
    if shape == "box":
        return L * B * H
    if shape == "cylinder":
        return math.pi * (L / 2) ** 2 * H
    return math.pi / 6 * L * B * H


def photo(stem):
    return str(D / "photos_jpg" / f"{stem}.jpg")


def masks():
    for stem, *_ in OBJECTS:
        p = photo(stem)
        rgb, fx, _ = load_photo(p)
        d, _, _ = db.get_depth(rgb, fx, key_of(p), "metric3d")
        g, hm = geo_mask(d, fx)
        if not g.any():
            g, note0 = dark_mask(rgb), "geo empty (relief under 3 cm), dark-cap mask used; "
        else:
            note0 = ""
        gs, note = sam_box(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), g)
        cv2.imwrite(str(MASK_DIR / f"{key_of(p)}_geo.png"), g.astype(np.uint8) * 255)
        cv2.imwrite(str(MASK_DIR / f"{key_of(p)}_geo_sam.png"), gs.astype(np.uint8) * 255)
        overlay(rgb, [(g, (0, 0, 255)), (gs, (0, 200, 0))], MASK_DIR / f"{key_of(p)}_overlay.jpg")
        print(f"{stem:20s} geo {g.mean()*100:.2f}% of frame, {note0}{note}", flush=True)


def dark_mask(rgb):
    """Evaluation aid for the bottle only (as reference_mask for Experiment 3): Metric3D gives the
    upright 4.5 cm bottle under 3 cm of relief, so the geometric mask is empty. Its black cap is the
    darkest blob on the light concrete: V < 70, closed, largest blob nearest the centre, filled."""
    from scipy import ndimage
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2]
    m = cv2.morphologyEx((v < 70).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab, n = ndimage.label(m)
    h, w = m.shape
    com = np.array(ndimage.center_of_mass(m, lab, range(1, n + 1)))
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    score = np.log(sizes + 1) - 6.0 * np.hypot(com[:, 1] - w / 2, com[:, 0] - h / 2) / max(h, w)
    return ndimage.binary_fill_holes(lab == 1 + int(np.argmax(score)))


def errs(row, t):
    row["vol_ratio"] = round(row["vol_L"] / t["true_vol_L"], 3) if row.get("vol_L") else None
    if row.get("H_p95_cm") is not None:
        row["H_err_pct"] = round(100 * (row["H_p95_cm"] - t["true_H_cm"]) / t["true_H_cm"], 1)
    return row


def improved_height(p):
    """object_height_v2 winner: mean of M3D-L crop3 and Zoe crop3 heights, ring 0.5-1.2 extents, median, p95."""
    import ko_depth as kd
    import object_height_v2 as oh
    from PIL import Image
    full = np.asarray(Image.open(p).convert("RGB"))
    s = oh.WORK / max(full.shape[:2])
    m = cv2.imread(str(MASK_DIR / f"{key_of(p)}_geo.png"), 0) > 0
    hs = []
    for b in ("m3d_large", "zoedepth"):
        c, mn, fxz = oh.crop(full, m, s, oh.FX_NATIVE, 3.0)
        d = kd.depth(c, fxz, key_of(p), b, "z3")
        h = np.clip(oh.H_CAM * (1 - d / oh.floor_depth(d, oh.ring(mn, 0.5, 1.2), "median")), 0, None) * 100
        hs.append(float(np.percentile(h[mn], 95)))
    return round(float(np.mean(hs)), 2)


def main():
    if "--masks" in sys.argv:
        masks()
        return
    truth = {}
    for stem, scan, shape, L, B, H, cap in OBJECTS:
        v = true_volume(shape, L, B, H)
        t = {"object": stem, "shape": shape, "true_L_cm": round(L, 2), "true_B_cm": round(B, 2),
             "true_H_cm": round(H, 2), "true_vol_L": round(v / 1000, 4), "label_capacity_L": cap,
             "photo": photo(stem)}
        if scan:
            sd = D / scan
            f = sd / "export_refined.obj"
            iso = scan_object(trimesh.load(f if f.exists() else sd / "export.obj", force="mesh").vertices)
            t.update({"scan_" + k.split("scan_")[-1] if not k.startswith("scan") else k: val
                      for k, val in iso.items()})
        truth[stem] = t
    # P25 relief calibration: fitted on the raw M3D-S heights of the eight Experiment 6 objects
    t6 = {r["object"]: r for r in json.load(open(A / "ko7_truth.json"))}
    raw25 = {r["object"]: r for r in json.load(open(A / "ko7_relief_cal.json"))
             if r["backbone"] == "m3d_small" and r["variant"] == "raw"}
    bb, la = np.polyfit(np.log([raw25[o]["H_p95_cm"] for o in raw25]),
                        np.log([t6[o]["hand_H_cm"] for o in raw25]), 1)
    rows = []
    for stem, t in truth.items():
        p = photo(stem)
        base = {"object": stem, "set": "Experiment 7", **{k: t[k] for k in
                ("true_L_cm", "true_B_cm", "true_H_cm", "true_vol_L")}}
        for pid, name, b, z, cal in KO_PIPES:
            ms, m, fx = zoom_maps(p, b)
            h = np.nan_to_num(dict((k, hh) for k, hh, _ in ms)[z], nan=0.0)
            if cal:
                hc = h * 100.0
                h = np.clip(np.where(hc > 1.0, np.exp(la) * np.power(np.clip(hc, 1e-6, None), bb), hc) / 100.0,
                            0, 0.95)
            res = measure(h, m, fx, m.shape[1] / 2, m.shape[0] / 2)
            rows.append(errs(dict(base, pid=pid, pipeline=name, **res), t))
            print(stem, pid, res["H_p95_cm"], res["vol_L"], flush=True)
        rgb, fx, _ = load_photo(p)
        mk, _ = get_masks(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), SEGS)
        mk = dict(mk)
        geo = cv2.imread(str(MASK_DIR / f"{key_of(p)}_geo.png"), 0) > 0
        depths, _ = get_depths(rgb, fx, key_of(p), DEPTHS)
        for spec in PIPES:
            if spec[0] not in OLD:
                continue
            use = dict(mk)
            use[spec[2]] = geo
            res = run_pipe(spec, use, depths, 1.00, fx)
            rows.append(errs(dict(base, pid=spec[0], pipeline=spec[1], **res), t))
            print(stem, spec[0], res.get("H_p95_cm"), res.get("vol_L"), flush=True)
        try:
            hi = improved_height(p)
            rows.append(errs(dict(base, pid="Improved", pipeline="object_height_v2 winner", H_p95_cm=hi), t))
        except Exception as e:
            print("improved height:", type(e).__name__, e)
        if t.get("scan_heightfield_L"):
            rows.append(errs(dict(base, pid="LiDAR", pipeline="iPhone LiDAR scan, object-scan operator",
                                  H_p95_cm=t["scan_H_p95_cm"], L_cm=t["scan_L_cm"], B_cm=t["scan_B_cm"],
                                  vol_L=t["scan_heightfield_L"]), t))
    json.dump({"truth": list(truth.values()), "rows": rows}, open(A / "ko5_new_objects.json", "w"), indent=1)
    print("wrote results/appl/ko5_new_objects.json")


if __name__ == "__main__":
    main()
