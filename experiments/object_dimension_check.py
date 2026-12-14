#!/usr/bin/env python3
"""Check the hand-measured object sizes against the iPhone LiDAR mesh.

The two cardboard boxes of session S3 have length x breadth x height measured by
hand and written into their photo file names. This script measures the same three
sizes from each LiDAR mesh with the frozen scanner isolation (RANSAC ground, 45 cm
crop, 1 cm grid, blob under the orbit centre), so the hand numbers and the
scanner are checked against each other before either is used as truth.
The five S2 indoor plants get the same scanner sizes (no hand sizes exist).

Scanner sizes:
  length, breadth  sides of the minimum-area rectangle around the occupied 1 cm
                   cells whose top is above half the object height (drops the
                   thin skirt the mesh smears around the base)
  height           95th percentile and maximum of the cell tops above the ground

EXPLORATORY and additive. Nothing here touches the eight frozen files.

Writes results/appl/object_dimension_check.{json,csv}
Usage: venv/bin/python experiments/object_dimension_check.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

from mesh_plant_volume import CELL_M                          # noqa: E402
from volume_operators import isolate, op_heightfield          # noqa: E402

OUT = ROOT / "results" / "appl"
OZ_TO_CM3 = 29.5735


def sizes(iso):
    top, plant = iso["top"], iso["plant"]
    hs = np.clip(top[plant], 0, None)
    hmax = float(hs.max())
    ix, iz = np.nonzero(plant & (np.clip(top, 0, None) > 0.5 * float(np.percentile(hs, 95))))
    pts = (np.c_[ix, iz].astype(np.float32) + 0.5) * CELL_M * 100.0
    (_, _), (a, b), _ = cv2.minAreaRect(pts)
    return {"scan_L_cm": round(max(a, b) + 1.0, 1),      # + one cell: rect runs centre to centre
            "scan_B_cm": round(min(a, b) + 1.0, 1),
            "scan_H_p95_cm": round(float(np.percentile(hs, 95)) * 100, 1),
            "scan_H_max_cm": round(hmax * 100, 1),
            "scan_footprint_cm2": round(float(plant.sum()) * 1.0, 0),
            "scan_heightfield_L": round(op_heightfield(iso), 3),
            "ground_tilt_deg": round(float(iso["tilt"]), 2)}


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    rows = []
    for r in inv:
        if r["session"] not in ("S2", "S3") or not r.get("photo"):
            continue
        name = Path(r["photo"]).name
        m = re.search(r"([\d.]+)cmx([\d.]+)cmx([\d.]+)cm", name)
        oz = re.search(r"([\d.]+)\s*OZ", name, re.I)
        row = {"subject_id": r["subject_id"], "label": r["label"], "cls": r["subject_class"],
               "photo": r["photo"], "scan_dir": r.get("scan_dir")}
        if m:
            # both boxes stood on end: height is the longest side
            # (same rule as known_object_validation.upright_dims)
            H, L, B = sorted((float(g) for g in m.groups()), reverse=True)
            row.update(hand_L_cm=L, hand_B_cm=B, hand_H_cm=H, hand_vol_L=round(L * B * H / 1000, 4))
        if oz:
            row.update(file_oz=float(oz.group(1)),
                       file_oz_cm3=round(float(oz.group(1)) * OZ_TO_CM3, 1))
        if r.get("scan_dir"):
            sd = Path(r["scan_dir"])
            f = sd / "export_refined.obj"
            mesh = trimesh.load(f if f.exists() else sd / "export.obj", force="mesh")
            iso = isolate(mesh, sd)
            if iso is not None:
                row.update(sizes(iso))
        if "hand_L_cm" in row and "scan_L_cm" in row:
            for k, s in (("L", "scan_L_cm"), ("B", "scan_B_cm"), ("H", "scan_H_p95_cm")):
                row[f"scan_vs_hand_{k}_pct"] = round(100 * (row[s] - row[f"hand_{k}_cm"])
                                                     / row[f"hand_{k}_cm"], 1)
            row["scan_vs_hand_vol_ratio"] = round(row["scan_heightfield_L"] / row["hand_vol_L"], 3)
        rows.append(row)
        print(row, flush=True)

    json.dump(rows, open(OUT / "object_dimension_check.json", "w"), indent=1)
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(OUT / "object_dimension_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote results/appl/object_dimension_check.{{json,csv}} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
