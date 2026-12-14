#!/usr/bin/env python3
"""Per-subject result tables for the paper, the slides and the report.

Table P (plants and weeds, every capture with a plant in it):
  image name | class | tape length (top width), breadth (side width), height, tape envelope volume | LiDAR volume, height (p95), length, breadth |
  predicted volume and predicted height for P1, P2, P3, P20, P18
  Volumes of the image pipelines are the leave-one-out calibrated values of full_metrics.json
  (calibrated within the field or the indoor stratum); heights are the uncalibrated 95th
  percentile of each pipeline's height map (pipeline_heights.json).

Table O (rigid objects, all 11):
  image name | ruler L, B, H, volume | LiDAR L, B, H, volume | predicted volume and height for
  the five best object pipelines P21 to P25 and the field pipeline P18. No calibration on objects.

Writes results/appl/paper_table_plants.json and paper_table_objects.json
Usage: venv/bin/python experiments/paper_tables.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
A = ROOT / "results" / "appl"
PLANT_PIPES = ["P1", "P2", "P3", "P20", "P18"]
OBJ_PIPES = ["P21", "P22", "P23", "P24", "P25", "P18"]


def num(v, n=2):
    return None if v is None else round(float(v), n)


def plants():
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    PI = {r["subject_id"]: r for r in json.load(open(A / "full_metrics.json"))["per_image"]}
    PH = {r["subject_id"]: r for r in json.load(open(A / "pipeline_heights.json"))}
    SD = json.load(open(A / "plant_scan_dimensions.json"))
    rows = []
    order = sorted(PI.values(), key=lambda r: (r["env"] != "field", r["captured_at"], r["subject_id"]))
    for r in order:
        sid = r["subject_id"]
        sd = SD.get(sid, {})
        ph = PH.get(sid, {})
        row = {"id": sid, "image": Path(inv[sid]["photo"]).name, "name": r["name"], "class": r["cls"],
               "env": r["env"], "status": "excluded" if r["excluded"] else "scored",
               "tape_h_cm": num(r["tape_h_cm"], 1), "tape_V_L": num(r["tape_envelope_L"]),
               "tape_L_cm": num(r["tape_w_top_cm"], 1), "tape_B_cm": num(r["tape_w_side_cm"], 1),
               "lidar_V_L": num(r["reference_L"]), "lidar_H_cm": num(sd.get("scan_H_p95_cm"), 1),
               "lidar_L_cm": num(sd.get("scan_L_cm"), 1), "lidar_B_cm": num(sd.get("scan_B_cm"), 1)}
        for p in PLANT_PIPES:
            row[f"{p}_V_L"] = num(r.get(p))
            row[f"{p}_H_cm"] = num(ph.get(f"{p}_H_p95_cm"), 1)
        rows.append(row)
    # captures with a scan but no usable photo pair, or with no orbit at all
    for sid, r in inv.items():
        if r["subject_class"] == "ornamental" and r["tier"] in ("C", "X"):
            sd = SD.get(sid, {})
            rows.append({"id": sid, "image": "no top-down photo" if r["tier"] == "C" else "TrueDepth capture, no orbit",
                         "name": r["label"], "class": "ornamental", "env": "indoor", "status": "not usable",
                         "tape_h_cm": None, "tape_V_L": None, "tape_L_cm": None, "tape_B_cm": None, "lidar_V_L": num(sd.get("scan_heightfield_L")),
                         "lidar_H_cm": num(sd.get("scan_H_p95_cm"), 1), "lidar_L_cm": num(sd.get("scan_L_cm"), 1),
                         "lidar_B_cm": num(sd.get("scan_B_cm"), 1),
                         **{f"{p}_{k}": None for p in PLANT_PIPES for k in ("V_L", "H_cm")}})
    return rows


def objects():
    allo = json.load(open(A / "ko7_all_objects.json"))
    image = {"Large box (July)": "Largebox_39cmx27.5cmx21.5cm.jpeg",
             "Small box (July, ultrawide)": "smallbox_20.9cmx13.5cmx11.5cm.jpeg",
             "Orange (July)": "orange_8.72 OZ.jpeg"}
    rows = []
    for o in dict.fromkeys(r["object"] for r in allo):
        get = lambda pid: next((r for r in allo if r["object"] == o and r["pid"] == pid), None)
        t, lid = get("P21"), get("LiDAR")
        row = {"object": o, "image": image.get(o, f"{o}.DNG"), "set": t["set"],
               "true_L_cm": t["true_L_cm"], "true_B_cm": t["true_B_cm"], "true_H_cm": t["true_H_cm"],
               "true_V_L": num(t["true_vol_L"], 3),
               "lidar_L_cm": lid and lid["L_cm"], "lidar_B_cm": lid and lid["B_cm"],
               "lidar_H_cm": lid and lid["H_p95_cm"], "lidar_V_L": lid and num(lid["vol_L"], 3)}
        for p in OBJ_PIPES:
            g = get(p)
            row[f"{p}_V_L"] = g and num(g["vol_L"], 3)
            row[f"{p}_H_cm"] = g and num(g.get("H_p95_cm"), 1)
        rows.append(row)
    return rows


if __name__ == "__main__":
    P, O = plants(), objects()
    json.dump(P, open(A / "paper_table_plants.json", "w"), indent=1)
    json.dump(O, open(A / "paper_table_objects.json", "w"), indent=1)
    from collections import Counter
    print("plants:", len(P), Counter((r["env"], r["class"], r["status"]) for r in P))
    print("objects:", len(O))
