#!/usr/bin/env python3
"""Per-subject diagnostics of the matched operator, for the paper's results pass.

WHY. matched_operator_volume.py recorded the operator's mean canopy height and
footprint only for Metric3D + HSV. The 2026-09-12 lead (height alone carries most
of the volume signal) therefore could not be tested with the ExG-ExR mask that the
best pipeline (P18) uses. This recomputes the matched operator at the inherited
reference settings (0.45 m crop, 2 cm floor, 1 cm grid, centre blob) for both
metric backbones and both colour masks, median anchor, and keeps the volume, the
mean canopy height and the footprint for every subject.

Nothing is fitted here. Scoring is in experiments/paper_results_score.py.
Cached depth only, no GPU work.

Writes results/appl/paper_results_raw.{json,csv}
"""
from __future__ import annotations

import csv, json, os, sys, time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

import matched_operator_volume as mo                       # noqa: E402
import depth_backends as db                                # noqa: E402
import segmenters as sg                                    # noqa: E402
from canopy_volume import anchor_and_measure               # noqa: E402
from unified_image_volumes import cache_key, load_photo    # noqa: E402

DEPTHS = ["metric3d", "zoedepth"]
SEGS = ["hsv", "exgr"]


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    subs = [r for r in inv
            if r.get("photo") and r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    rows = []
    for n, r in enumerate(subs, 1):
        sid, t0 = r["subject_id"], time.time()
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        rgb, fx, _ = load_photo(r["photo"])
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H = (r.get("camera_height_cm") or 100) / 100.0
        lab = r["label"].strip().lower()
        row = {"subject_id": sid, "session": r["session"], "label": r["label"],
               "cls": r["subject_class"], "env": r["environment"],
               "excl": (r["session"], lab) in mo.E2, "ref_L": float(ref)}
        masks = {m: sg.segment(bgr, m)[0] for m in SEGS}
        for dname in DEPTHS:
            d, kind, _ = db.get_depth(rgb, fx, cache_key(r), dname)
            if kind != "metric_m":
                continue
            for mname, mask in masks.items():
                try:
                    _, hmap, dcorr = anchor_and_measure(d, mask, H, fx, fx)
                    vol, info = mo.matched_volume(hmap, dcorr, mask, fx, fx)
                except Exception as e:                      # pragma: no cover
                    print(f"  {sid} {dname}/{mname}: {e}", flush=True)
                    continue
                tag = f"{dname}|{mname}"
                row[f"V|{tag}"] = round(vol, 4)
                row[f"meanh_cm|{tag}"] = info.get("mean_h_cm")
                row[f"foot_cm2|{tag}"] = info.get("footprint_cm2")
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:10s} {time.time()-t0:5.1f}s", flush=True)

    cols = sorted({k for r in rows for k in r})
    head = ["subject_id", "session", "label", "cls", "env", "excl", "ref_L"]
    with open(OUT / "paper_results_raw.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head + [c for c in cols if c not in head])
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(OUT / "paper_results_raw.json", "w"), indent=1)
    print(f"wrote results/appl/paper_results_raw.* ({len(rows)} subjects)")


if __name__ == "__main__":
    main()
