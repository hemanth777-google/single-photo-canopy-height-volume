#!/usr/bin/env python3
"""Known-dimension validation of every image pipeline, plus predicted plant height.

Two questions the plant table cannot answer on its own:

  1. Does a pipeline measure a KNOWN object correctly? The two cardboard boxes of
     session S3 have hand-measured length x breadth x height written into their
     file names (small 20.9 x 13.5 x 11.5 cm, large 39 x 27.5 x 21.5 cm), so they
     are exact ground truth for volume AND for each dimension. The orange has an
     exact water-displacement volume (8.72 oz) but no dimensions.

  2. Does a pipeline measure plant HEIGHT well enough to use the label height
     thresholds (1.5, 2 to 3, 4 and 6 inches)?

Each geometric pipeline is run two ways on the known objects:

  as_built       its own mask (HSV, ExG, ExG-ExR, CIVE, SAM2). Those masks were
                 built for green plants, so failing on brown cardboard is the
                 expected result and is reported, not hidden.
  geometry_only  the class-agnostic table-object mask (src/segment_object.py), so
                 the depth model + ground anchor + volume operator is graded on
                 its own. This is the part that differs between pipelines.

No constant is fitted to any known object: box values are the raw metric output.
Predicted dimensions: length and breadth are the sides of the minimum-area
rectangle around the object's ground coordinates (pixels more than 2 cm above the
anchored ground); height is the 95th percentile of the anchored height map inside
the mask (max and mean are kept too).

EXPLORATORY. Nothing here touches the eight frozen files.

Writes results/appl/known_object_validation.{json,csv}
       results/appl/pipeline_heights.{json,csv}
Usage: venv/bin/python experiments/known_object_validation.py [objects|plants|all|errors]
       (errors: re-derive the truth sides and error columns only, see upright_dims)
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "appl"

import depth_backends as db                                    # noqa: E402
import geometry_ops as go                                      # noqa: E402
import segmenters as sg                                        # noqa: E402
from canopy_volume import anchor_and_measure                   # noqa: E402
from fixed_height_pipeline import MAIN_CAM_FL_MM               # noqa: E402
from matched_operator_volume import matched_volume             # noqa: E402
from segment_object import segment_table_object                # noqa: E402
from support_surface_anchor import anchor_and_measure_support  # noqa: E402
from unified_image_volumes import cache_key, load_photo        # noqa: E402

MIN_H = 0.02            # same floor the reference uses
CROP_CM = 45.0          # matched operator crop radius

# pid, name, mask, depth, anchor, operator  (same registry as full_metrics_report)
PIPES = [
    ("P1",  "M3D-HSV-SUP",          "hsv",  "metric3d",     "support",          "heightfield"),
    ("P2",  "M3D-HSV-MED",          "hsv",  "metric3d",     "median",           "heightfield"),
    ("P3",  "ZOE-HSV-SUP",          "hsv",  "zoedepth",     "support",          "heightfield"),
    ("P4",  "DAV2I-HSV-SUP",        "hsv",  "dav2_indoor",  "support",          "heightfield"),
    ("P5",  "DAV2O-HSV-SUP",        "hsv",  "dav2_outdoor", "support",          "heightfield"),
    ("P6",  "M3D-EXG-SUP",          "exg",  "metric3d",     "support",          "heightfield"),
    ("P7",  "M3D-EXGR-SUP",         "exgr", "metric3d",     "support",          "heightfield"),
    ("P8",  "M3D-CIVE-SUP",         "cive", "metric3d",     "support",          "heightfield"),
    ("P9",  "M3D-SAM2-SUP",         "sam2", "metric3d",     "support",          "heightfield"),
    ("P10", "DAV2R-HSV-DSC",        "hsv",  "dav2_rel",     "disparity_scale",  "heightfield"),
    ("P11", "DAV2R-HSV-DAF",        "hsv",  "dav2_rel",     "disparity_affine", "heightfield"),
    ("P12", "AREA-HSV",             "hsv",  "none",         "none",             "area"),
    ("P13", "ALLO-HSV",             "hsv",  "none",         "none",             "area^1.5"),
    ("P14", "AREA-EXG",             "exg",  "none",         "none",             "area"),
    ("P15", "ALLO-EXG",             "exg",  "none",         "none",             "area^1.5"),
    ("P18", "M3D-EXGR-MED-MATCHED", "exgr", "metric3d",     "median",           "matched"),
    ("P19", "ZOE-EXGR-MED-MATCHED", "exgr", "zoedepth",     "median",           "matched"),
    ("P20", "M3D-HSV-MED-MATCHED",  "hsv",  "metric3d",     "median",           "matched"),
]
DINO = [("P16", "DINO-CLS", "cls"), ("P17", "DINO-MASK", "masked")]
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


def fnum(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- camera
def exif_focal(path):
    ex = Image.open(path).getexif().get_ifd(0x8769)
    fl = ex.get(37386)
    return (float(fl) if fl else None), ex.get(41989)


def photo_and_fx(path):
    """load_photo() assumes the calibrated main lens. The small box was shot on
    the 2.22 mm ultrawide, so for any other lens fx comes from the 35 mm
    equivalent focal length instead, and the row is flagged uncalibrated."""
    rgb, fx, cropped = load_photo(path)
    fl, fl35 = exif_focal(path)
    if fl is not None and abs(fl - MAIN_CAM_FL_MM) > 0.3 and fl35:
        fx = float(fl35) / 36.0 * max(rgb.shape[:2])
        return rgb, fx, f"UNCALIBRATED lens {fl:.2f} mm (fx from 35 mm equiv {fl35} mm)"
    return rgb, fx, f"calibrated main lens {fl:.3f} mm" if fl else "calibrated main lens"


# ---------------------------------------------------------------- geometry
def run_anchor(kind, depth, mask, H, fx, anchor):
    if anchor in ("support", "median"):
        if kind != "metric_m":
            raise ValueError(f"anchor {anchor} needs metric depth, got {kind}")
        fn = anchor_and_measure_support if anchor == "support" else anchor_and_measure
        return fn(depth, mask, H, fx, fx)
    if anchor == "disparity_scale":
        return go.anchor_disparity_scale(depth, mask, H, fx, fx)
    if anchor == "disparity_affine":
        return go.anchor_disparity_affine(depth, mask, H, fx, fx)
    raise ValueError(anchor)


def dims(hm, dc, mask, fx, crop_cm=None):
    """Predicted length / breadth / height from an anchored height field."""
    h, w = dc.shape
    v, u = np.mgrid[0:h, 0:w]
    sel = mask & np.isfinite(hm) & np.isfinite(dc) & (hm > MIN_H)
    if sel.sum() < 50:
        return {}
    X = (u[sel] - w / 2.0) * dc[sel] / fx * 100.0
    Z = (v[sel] - h / 2.0) * dc[sel] / fx * 100.0
    hv = hm[sel] * 100.0
    if crop_cm is not None:
        k = X ** 2 + Z ** 2 < crop_cm ** 2
        if k.sum() < 50:
            return {}
        X, Z, hv = X[k], Z[k], hv[k]
    (_, _), (a, b), _ = cv2.minAreaRect(np.stack([X, Z], 1).astype(np.float32))
    return {"L_cm": round(max(a, b), 2), "B_cm": round(min(a, b), 2),
            "H_p95_cm": round(float(np.percentile(hv, 95)), 2),
            "H_max_cm": round(float(hv.max()), 2),
            "H_mean_cm": round(float(hv.mean()), 2),
            "n_px": int(hv.size)}


def run_pipe(spec, masks, depths, H, fx):
    """One pipeline on one image. Returns raw litres (or cm2 for area) + dims."""
    pid, name, mname, dname, anchor, op = spec
    mask = masks.get(mname)
    if mask is None or not mask.any():
        return {"err": f"empty or failed {mname} mask"}
    if op in ("area", "area^1.5"):
        res = (go.area_volume if op == "area" else go.allometric_volume)(mask, H, fx, fx)
        return {"area_cm2": res["area_cm2"], "raw": res["volume_cm3"],
                "raw_unit": "cm2" if op == "area" else "cm2^1.5"}
    if dname not in depths:
        return {"err": f"no {dname} depth"}
    d, kind = depths[dname]
    res, hm, dc = run_anchor(kind, d, mask, H, fx, anchor)
    if op == "matched":
        vol, info = matched_volume(hm, dc, mask, fx, fx)
        out = {"vol_L": round(vol, 4), "matched_mean_h_cm": info.get("mean_h_cm"),
               "matched_footprint_cm2": info.get("footprint_cm2")}
        out.update(dims(hm, dc, mask, fx, crop_cm=CROP_CM))
        return out
    out = {"vol_L": round(res["volume_cm3"] / 1000.0, 4)}
    out.update(dims(hm, dc, mask, fx))
    return out


def reference_mask(bgr):
    """Evaluation aid, NOT a pipeline stage: the known object (brown cardboard or
    the orange) picked out by its own hue on the black table, largest blob, holes
    filled, convex hull. Checked by eye on all three photos 2026-09-13
    (the automatic table-object mask had selected the WET PATCH beside the small
    box, and the HSV plant mask had selected concrete floor). Used so the depth +
    anchor + operator stages are graded on the right pixels."""
    from scipy import ndimage
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = (hsv[..., i].astype(int) for i in range(3))
    m = ((hh >= 5) & (hh <= 25) & (ss >= 60) & (vv >= 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab, n = ndimage.label(m)
    if n == 0:
        return m.astype(bool)
    k = 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
    blob = ndimage.binary_fill_holes(lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.fillConvexPoly(out, cv2.convexHull(max(cnts, key=cv2.contourArea)), 1)
    return out.astype(bool)


def get_masks(bgr, names):
    masks, info = {}, {}
    for m in names:
        try:
            mk, inf = sg.segment(bgr, m)
            masks[m] = mk.astype(bool)
            info[m] = round(float(mk.mean()), 5)
        except Exception as e:
            info[m] = f"ERR {type(e).__name__}: {str(e)[:60]}"
    return masks, info


def get_depths(rgb, fx, key, names):
    depths, info = {}, {}
    for b in names:
        try:
            d, kind, hit = db.get_depth(rgb, fx, key, b)
            depths[b] = (d, kind)
            info[b] = "cache" if hit else "computed"
        except Exception as e:
            info[b] = f"ERR {type(e).__name__}: {str(e)[:60]}"
    return depths, info


SEGS = sorted({p[2] for p in PIPES})
DEPTHS = sorted({p[3] for p in PIPES} - {"none"})


# ---------------------------------------------------------------- DINO
def dino_training():
    """Every photo+scan plant subject except the three E2 exclusions, as in the
    all_noE2 stratum. Features come from the existing cache."""
    X = {"cls": [], "masked": []}
    y = []
    for r in csv.DictReader(open("results/benchmark/track1_raw.csv")):
        ref = fnum(r["ref_heightfield_L"])
        key = (r.get("_dino_key") or "").strip()
        f = Path("results/feature_cache") / f"{key}_dinov2.npz"
        if not ref or ref <= 0 or not key or not f.exists():
            continue
        if (r["session"], r["label"].strip().lower()) in E2:
            continue
        z = np.load(f)
        X["cls"].append(z["cls"])
        X["masked"].append(z["masked"])
        y.append(math.log(ref))
    return {k: np.array(v, float) for k, v in X.items()}, np.array(y, float)


# ---------------------------------------------------------------- objects
def upright_dims(photo):
    """Box truth as it stood on the table: (length, breadth, height) in cm.

    The file names give the three hand-measured sides, but BOTH boxes stood on end,
    longest side vertical, in the photo and in the scan. Checked 2026-09-15 on the
    scan frames (both boxes upright), on the photo top faces (large 1.31:1, the
    27.5 x 21.5 face; small near square, the 13.5 x 11.5 face) and by the LiDAR mesh
    (results/appl/object_dimension_check.json: vertical 39.8 and 21.7 cm). Until
    2026-09-15 the third number in the name was wrongly taken as the height."""
    m = re.search(r"([\d.]+)cmx([\d.]+)cmx([\d.]+)cm", Path(photo).name)
    if not m:
        return None, None, None
    H, L, B = sorted((float(g) for g in m.groups()), reverse=True)
    return L, B, H


def recompute_errors():
    """Re-derive truth sides and error columns in the stored rows from their raw
    predicted sizes. The predictions do not depend on the truth, so this equals a
    full rerun without reloading the depth models."""
    path = OUT / "known_object_validation.json"
    rows = json.load(open(path))
    for row in rows:
        L, B, Ht = upright_dims(row["photo"])
        if L is None:
            continue
        row.update(true_L_cm=L, true_B_cm=B, true_H_cm=Ht, true_top_area_cm2=round(L * B, 1))
        for k, t in (("L_cm", L), ("B_cm", B), ("H_p95_cm", Ht)):
            ek = k.split("_")[0] + "_err_pct"
            row.pop(ek, None)
            if row.get(k) is not None:
                row[ek] = round(100 * (row[k] - t) / t, 1)
        if row.get("area_cm2") is not None:
            row["area_ratio"] = round(row["area_cm2"] / (L * B), 4)
    write(rows, "known_object_validation")


def known_objects():
    inv = json.load(open("results/dataset/inventory.json"))
    subs = [r for r in inv if r["subject_class"] == "rigid_object" and r.get("photo")]
    ops = {r["subject_id"]: r for r in json.load(open("results/dataset/volume_operators.json"))}
    import feature_regress as fr
    Xtr, ytr = dino_training()
    fit = {p: fr._fit_ridge(Xtr[p], ytr)[0] for p in ("cls", "masked")}
    print(f"DINO ridge trained on {len(ytr)} plant subjects (all_noE2)", flush=True)

    rows = []
    for r in subs:
        t0 = time.time()
        sid, photo = r["subject_id"], r["photo"]
        L, B, Ht = upright_dims(photo)
        true_L = (fnum(r.get("true_volume_cm3")) or 0) / 1000.0 or None
        rgb, fx, lens = photo_and_fx(photo)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (fnum(r.get("camera_height_cm")) or 100.0) / 100.0
        key = f"kov_{sid}"
        masks, minfo = get_masks(bgr, SEGS)
        try:
            masks["object"] = segment_table_object(bgr, use_sam=True).astype(bool)
            minfo["object"] = round(float(masks["object"].mean()), 5)
        except Exception as e:
            minfo["object"] = f"ERR {e}"
        masks["reference"] = reference_mask(bgr)
        minfo["reference"] = round(float(masks["reference"].mean()), 5)
        depths, dinfo = get_depths(rgb, fx, key, DEPTHS)
        lidar = ops.get(sid, {})
        base = {"subject_id": sid, "label": r["label"], "photo": photo, "lens": lens,
                "fx_px": round(fx, 1), "H_m": H,
                "true_L_cm": L, "true_B_cm": B, "true_H_cm": Ht,
                "true_vol_L": round(true_L, 4) if true_L else None,
                "true_top_area_cm2": round(L * B, 1) if L else None,
                "lidar_heightfield_L": lidar.get("heightfield_L"),
                "mask_frac": minfo, "depth_src": dinfo}
        print(f"\n{sid} {r['label']}  {lens}  fx={fx:.0f}  masks={minfo}", flush=True)

        for spec in PIPES:
            for mode in ("as_built", "geometry_only", "reference_mask"):
                use = dict(masks)
                if mode == "geometry_only":
                    use[spec[2]] = masks.get("object")
                elif mode == "reference_mask":
                    use[spec[2]] = masks.get("reference")
                try:
                    res = run_pipe(spec, use, depths, H, fx)
                except Exception as e:
                    res = {"err": f"{type(e).__name__}: {str(e)[:70]}"}
                row = dict(base, pid=spec[0], pipeline=spec[1], mode=mode, **res)
                if true_L and row.get("vol_L") is not None:
                    row["vol_ratio"] = round(row["vol_L"] / true_L, 4)
                for k, t in (("L_cm", L), ("B_cm", B), ("H_p95_cm", Ht)):
                    if t and row.get(k) is not None:
                        row[k.split("_")[0] + "_err_pct"] = round(100 * (row[k] - t) / t, 1)
                if L and row.get("area_cm2") is not None:
                    row["area_ratio"] = round(row["area_cm2"] / (L * B), 4)
                rows.append(row)
                v = row.get("vol_L")
                print(f"  {spec[0]:4s} {spec[1]:22s} {mode:13s} "
                      f"V={v if v is not None else '-':>8}  "
                      f"ratio={row.get('vol_ratio', '-')}  L={row.get('L_cm', '-')} "
                      f"B={row.get('B_cm', '-')} H={row.get('H_p95_cm', '-')} "
                      f"{row.get('err', '')}", flush=True)

        for pid, name, pooling in DINO:
            for mode, mk in (("as_built", masks.get("hsv")), ("geometry_only", masks.get("object")),
                             ("reference_mask", masks.get("reference"))):
                try:
                    feats = fr.extract(rgb, mk, f"kov_{sid}_{mode}")
                    v = float(math.exp(fit[pooling](feats[pooling][None, :].astype(float))[0]))
                    row = dict(base, pid=pid, pipeline=name, mode=mode, vol_L=round(v, 4),
                               note="learned plant-volume regression; out of domain for a box; "
                                    "gives no dimensions")
                    if true_L:
                        row["vol_ratio"] = round(v / true_L, 4)
                except Exception as e:
                    row = dict(base, pid=pid, pipeline=name, mode=mode,
                               err=f"{type(e).__name__}: {str(e)[:70]}")
                rows.append(row)
                print(f"  {pid:4s} {name:22s} {mode:13s} V={row.get('vol_L', '-')} "
                      f"ratio={row.get('vol_ratio', '-')} {row.get('err', '')}", flush=True)
        print(f"  ({time.time() - t0:.0f}s)", flush=True)
    write(rows, "known_object_validation")


# ---------------------------------------------------------------- plants
def plants():
    inv = json.load(open("results/dataset/inventory.json"))
    subs = [r for r in inv if r.get("photo") and r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    raw = {r["subject_id"]: r for r in csv.DictReader(open("results/benchmark/track1_raw.csv"))}
    mo = {r["subject_id"]: r for r in json.load(open("results/appl/matched_operator_raw.json"))}
    MO_COL = {"P18": "V|metric3d|exgr|median|matched", "P19": "V|zoedepth|exgr|median|matched",
              "P20": "V|metric3d|hsv|median|matched"}
    geo = [p for p in PIPES if p[3] != "none"]
    rows = []
    for n, r in enumerate(subs, 1):
        t0 = time.time()
        sid = r["subject_id"]
        rgb, fx, _ = load_photo(r["photo"])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (fnum(r.get("camera_height_cm")) or 100.0) / 100.0
        key = cache_key(r)
        masks, _ = get_masks(bgr, sorted({p[2] for p in geo}))
        depths, dinfo = get_depths(rgb, fx, key, sorted({p[3] for p in geo}))
        row = {"subject_id": sid, "session": r["session"], "label": r["label"],
               "cls": r["subject_class"], "env": r["environment"],
               "tape_h_cm": fnum(r.get("tape_height_cm")), "H_m": H,
               "computed_depths": [k for k, v in dinfo.items() if v != "cache"]}
        for spec in geo:
            pid = spec[0]
            try:
                res = run_pipe(spec, masks, depths, H, fx)
            except Exception as e:
                res = {"err": f"{type(e).__name__}: {str(e)[:60]}"}
            for k in ("vol_L", "H_p95_cm", "H_max_cm", "H_mean_cm", "L_cm", "B_cm", "err"):
                if k in res:
                    row[f"{pid}_{k}"] = res[k]
            # reproduction check against the stored raw values
            ref = (fnum(mo.get(sid, {}).get(MO_COL[pid])) if pid in MO_COL
                   else fnum(raw.get(sid, {}).get(f"raw_{spec[1]}")))
            if ref and res.get("vol_L") is not None:
                row[f"{pid}_repro_ratio"] = round(res["vol_L"] / ref, 4)
        rows.append(row)
        print(f"  [{n:2d}/{len(subs)}] {sid:8s} {r['label'][:16]:18s} "
              f"P18 H95={row.get('P18_H_p95_cm')} repro={row.get('P18_repro_ratio')} "
              f"P1 repro={row.get('P1_repro_ratio')} depth-miss={row['computed_depths']} "
              f"({time.time() - t0:.0f}s)", flush=True)
    write(rows, "pipeline_heights")


def write(rows, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / f"{stem}.json", "w"), indent=1, default=str)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                        for k, v in r.items()})
    print(f"\nwrote results/appl/{stem}.{{json,csv}} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what == "errors":
        recompute_errors()
    if what in ("objects", "all"):
        known_objects()
    if what in ("plants", "all"):
        plants()
