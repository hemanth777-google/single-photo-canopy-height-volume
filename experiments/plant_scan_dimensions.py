#!/usr/bin/env python3
"""LiDAR length, breadth and height for every plant scan (for the per-subject paper table).

Uses the frozen plant scanner isolation (RANSAC ground, 45 cm crop, 1 cm grid, blob
under the orbit centre) through object_dimension_check.sizes, i.e. exactly the cells
the reference volume is summed over. Length and breadth = minimum-area rectangle of
the cells taller than half the 95th-percentile height (drops the thin skirt).

Writes results/appl/plant_scan_dimensions.json
Usage: venv/bin/python experiments/plant_scan_dimensions.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

from object_dimension_check import sizes          # noqa: E402
from volume_operators import isolate               # noqa: E402


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    out = {}
    for r in inv:
        if r["subject_class"] not in ("crop", "weed", "ornamental") or not r.get("scan_dir") or r["tier"] == "X":
            continue
        sd = Path(r["scan_dir"])
        f = sd / "export_refined.obj"
        try:
            mesh = trimesh.load(f if f.exists() else sd / "export.obj", force="mesh")
            iso = isolate(mesh, sd)
            out[r["subject_id"]] = sizes(iso) if iso is not None else {"err": "isolation failed"}
        except Exception as e:
            out[r["subject_id"]] = {"err": f"{type(e).__name__}: {str(e)[:60]}"}
        print(r["subject_id"], out[r["subject_id"]], flush=True)
    json.dump(out, open("results/appl/plant_scan_dimensions.json", "w"), indent=1)


if __name__ == "__main__":
    main()
