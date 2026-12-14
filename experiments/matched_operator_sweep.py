#!/usr/bin/env python3
"""Sweep the matched operator's free settings and report the HONEST range.

WHY. P18 (crop radius 0.45 m, 1 cm grid, 2 cm height floor, optical-axis centre)
inherited every constant from the frozen reference, so none of them was fitted.
That is the right way to earn the first number, but it leaves an open question
Hemanth asked for directly: how much of the 0.658 depends on those exact values?
This sweeps them and reports the spread, so the claim can be stated as a range
rather than a single lucky cell.

Nothing here is used to pick a new headline. It answers "is the result stable".

Reuses:
  experiments.matched_operator_volume.matched_volume  (the frozen operator)
  cached depth in results/feature_cache                (no GPU work)

Writes results/appl/sweep_raw.{json,csv}
"""
from __future__ import annotations

import csv, json, os, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "experiments"))
OUT = ROOT / "results" / "appl"

import matched_operator_volume as mo                       # noqa: E402
import depth_backends as db                                # noqa: E402
import segmenters as sg                                    # noqa: E402
from canopy_volume import anchor_and_measure               # noqa: E402
from support_surface_anchor import anchor_and_measure_support   # noqa: E402
from unified_image_volumes import cache_key, load_photo    # noqa: E402

E2 = mo.E2
DEPTHS = ["metric3d", "zoedepth"]
SEGS = ["hsv", "exgr"]
ANCHORS = ["median"]

CROP_R = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.75, None]
CELLS = [0.005, 0.01, 0.02, 0.04]
REF_R, REF_C, REF_H = 0.45, 0.01, 0.02


def settings():
    """(name, crop_r, cell, min_h, centre) — the reference cell is included."""
    for r in CROP_R:
        for c in CELLS:
            rn = "none" if r is None else f"{r:.2f}"
            yield (f"r{rn}_c{c:.3f}_h{REF_H:.2f}_axis", r, c, REF_H, "axis")
    for h in (0.0, 0.01, 0.04):                       # height floor at the ref cell
        yield (f"r{REF_R:.2f}_c{REF_C:.3f}_h{h:.2f}_axis", REF_R, REF_C, h, "axis")
    yield (f"r{REF_R:.2f}_c{REF_C:.3f}_h{REF_H:.2f}_centroid",
           REF_R, REF_C, REF_H, "centroid")


SETTINGS = list(settings())


def main(limit=None):
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    subs = [r for r in inv
            if r.get("photo") and r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    if limit:
        subs = subs[:limit]
    print(f"{len(subs)} subjects | {len(SETTINGS)} settings | "
          f"{len(DEPTHS)}x{len(SEGS)}x{len(ANCHORS)} combos", flush=True)

    rows = []
    for n, r in enumerate(subs, 1):
        sid, t0 = r["subject_id"], time.time()
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception as e:
            print(f"  {sid}: photo FAILED {e}", flush=True)
            continue
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        key, lab = cache_key(r), r["label"].strip().lower()
        row = {"subject_id": sid, "session": r["session"], "label": r["label"],
               "cls": r["subject_class"], "env": r["environment"],
               "excl": (r["session"], lab) in E2, "ref_L": float(ref)}

        masks = {}
        for m in SEGS:
            try:
                masks[m] = sg.segment(bgr, m)[0]
            except Exception as e:
                print(f"  {sid}: seg {m} failed {e}", flush=True)

        for dname in DEPTHS:
            try:
                d, kind, _ = db.get_depth(rgb, fx, key, dname)
            except Exception as e:
                print(f"  {sid}: depth {dname} failed {e}", flush=True)
                continue
            if kind != "metric_m":
                continue
            for mname, mask in masks.items():
                for aname in ANCHORS:
                    fn = (anchor_and_measure if aname == "median"
                          else anchor_and_measure_support)
                    try:
                        _, hmap, dcorr = fn(d, mask, H, fx, fx)
                    except Exception:
                        continue
                    for vname, cr, cell, mh, ctr in SETTINGS:
                        mo.CELL_M = cell          # the operator reads this global
                        try:
                            vol, _i = mo.matched_volume(
                                hmap, dcorr, mask, fx, fx, crop_r=cr, min_h=mh,
                                grid=True, isolate=True, centre=ctr)
                        except Exception:
                            continue
                        row[f"V|{dname}|{mname}|{aname}|{vname}"] = round(vol, 4)
                    mo.CELL_M = 0.01
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:12s} ref={float(ref):7.2f} L  "
              f"{time.time()-t0:5.1f}s", flush=True)

    cols = sorted({k for r in rows for k in r})
    head = [c for c in ("subject_id", "session", "label", "cls", "env", "excl",
                        "ref_L") if c in cols]
    with open(OUT / "sweep_raw.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=head + [c for c in cols if c not in head],
                             extrasaction="ignore")
        wtr.writeheader()
        wtr.writerows(rows)
    json.dump(rows, open(OUT / "sweep_raw.json", "w"), indent=1)
    print(f"\nwrote results/appl/sweep_raw.csv ({len(rows)} subjects)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
