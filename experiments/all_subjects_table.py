#!/usr/bin/env python3
"""One row for EVERY capture the project made (for the paper's appendix table).

  field, scored (29)     LiDAR reference, tape height, P18 leave-one-out volume and height
  field, excluded (3)    pre-registered exclusion, reference shown, not scored
  indoor, scored (5)     LiDAR reference, water-displacement ounces, P20 leave-one-out volume
                         within the indoor stratum (P18's median anchor fails on 3 of 5)
  indoor, not usable (6) no paired photo, or a TrueDepth capture with no orbit frames
  rigid objects (11)     ruler (or water) truth, P21 and P18 volume, P21 height

Writes results/appl/all_subjects.json
Usage: venv/bin/python experiments/all_subjects_table.py
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
A = ROOT / "results" / "appl"
OZ = 29.5735


def loo(vals, refs):
    v, r = np.array(vals, float), np.array(refs, float)
    lr = np.log(r / v)
    return [float(v[i] * math.exp((lr.sum() - lr[i]) / (len(v) - 1))) for i in range(len(v))]


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    raw = {r["subject_id"]: r for r in json.load(open(A / "matched_operator_raw.json"))}
    ph = {r["subject_id"]: r for r in json.load(open(A / "pipeline_heights.json"))}
    pred18 = {p["sid"]: p for p in json.load(open(A / "paper_results.json"))["predictions"]["P18"]}
    rows = []
    for r in inv:
        sid, cls, env, tier = r["subject_id"], r["subject_class"], r["environment"], r["tier"]
        if cls == "rigid_object":
            continue
        m = raw.get(sid, {})
        base = {"group": None, "id": sid, "label": r["label"], "class": cls, "ref_L": m.get("ref_L"),
                "tape_h_cm": ph.get(sid, {}).get("tape_h_cm")}
        if env == "field":
            if sid in pred18:
                p = pred18[sid]
                rows.append({**base, "group": "Field, scored", "ref_L": p["ref_L"], "pipeline": "P18",
                             "pred_L": round(p["pred_L"], 2), "ratio": round(p["pred_L"] / p["ref_L"], 2),
                             "pred_h_cm": ph.get(sid, {}).get("P18_H_p95_cm"), "status": "scored"})
            else:
                rows.append({**base, "group": "Field, excluded", "status":
                             "excluded before scoring (pre-registered rule: unreliable ground or sparse mesh)"})
        elif tier == "A":
            oz = re.search(r"([\d.]+)\s*OZ", Path(r["photo"]).name, re.I)
            rows.append({**base, "group": "Indoor, scored", "water_cm3": round(float(oz.group(1)) * OZ, 0) if oz else None,
                         "_v20": m.get("V|metric3d|hsv|median|matched"), "pipeline": "P20", "status": "scored",
                         "pred_h_cm": ph.get(sid, {}).get("P18_H_p95_cm")})
        else:
            rows.append({**base, "group": "Indoor, not usable", "status": r.get("tier_reason")})
    ind = [x for x in rows if x["group"] == "Indoor, scored"]
    for x, p in zip(ind, loo([x["_v20"] for x in ind], [x["ref_L"] for x in ind])):
        x["pred_L"] = round(p, 2)
        x["ratio"] = round(p / x["ref_L"], 2)
    for x in rows:
        x.pop("_v20", None)
    # rigid objects
    allo = json.load(open(A / "ko7_all_objects.json"))
    objs = []
    for o in dict.fromkeys(r["object"] for r in allo):
        get = lambda pid: next((r for r in allo if r["object"] == o and r["pid"] == pid), None)
        a, b = get("P21"), get("P18")
        objs.append({"group": "Rigid objects", "id": a["set"].split(" ")[0] + " " + a["set"].split(" ")[1]
                     if a["set"].startswith("Sep") else "July", "label": o, "class": "rigid_object",
                     "ref_L": a["true_vol_L"], "true_h_cm": a["true_H_cm"], "pipeline": "P21",
                     "pred_L": round(a["vol_L"], 2), "ratio": a["vol_ratio"], "pred_h_cm": a["H_p95_cm"],
                     "P18_L": round(b["vol_L"], 2) if b else None, "status": a["set"]})
    rows += objs
    json.dump(rows, open(A / "all_subjects.json", "w"), indent=1)
    from collections import Counter
    print(Counter(r["group"] for r in rows), len(rows))


if __name__ == "__main__":
    main()
