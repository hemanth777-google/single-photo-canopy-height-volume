#!/usr/bin/env python3
"""Every number of the 2026-09-26 paper revision, in one file.

Reads general_pipelines_scores.json (the seven pipelines on objects, crops,
weeds and indoor plants) and adds:

  height calibration  the plant analogue of the volume constant: one scale
                      k = exp(mean ln(tape / predicted)) fitted on the TRAINING
                      plants with a point tape height (70/30 split of
                      split_7030.json, 2026-09-28) and applied to every plant. Not
                      applied to objects (no constant is fitted on objects,
                      except the relief calibration that defines P25).
  herbicide mapping   glyphosate Section 15.1 (printed page 47): weeds under
                      6 in, 1 qt per acre (32 fl oz); over 6 in, 1.5 qt per acre
                      (48 fl oz). Rate step from the tape height, from the
                      calibrated P21 height, and from the P21 volume against the
                      volume V6 that a power law of LiDAR volume on tape height
                      gives at 6 in (15.24 cm).
  tape vs LiDAR       the tape envelope (after its own leave-one-out constant)
                      against the LiDAR reference, as the manual-instrument
                      comparison.

Writes results/appl/paper_0926_data.json
Usage: venv/bin/python experiments/paper_0926_data.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "report_builders"))
from paper_0926_common import SEVEN, experiment_of, target_name  # noqa: E402

A = ROOT / "results" / "appl"
IN6 = 15.24


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 1) if xs else None


def main():
    G = json.load(open(A / "general_pipelines_scores.json"))
    pi = {r["subject_id"]: r for r in json.load(open(A / "full_metrics.json"))["per_image"]}
    plants = [p for p in G["plants"] if not p["excluded"]]
    tape = [p for p in G["plants"] if p["tape_h_cm"]]          # height scored on every point reading
    for p in G["plants"]:
        p["target"] = target_name(pi[p["subject_id"]] | {"subject_id": p["subject_id"]})
        p["experiment"] = experiment_of(p["subject_id"])
        p["tape_L_cm"] = pi[p["subject_id"]]["tape_w_top_cm"]
        p["tape_B_cm"] = pi[p["subject_id"]]["tape_w_side_cm"]
    # ---------------------------------------------------------------- height calibration (training tape plants)
    for pid in SEVEN:
        lr = [math.log(p["tape_h_cm"] / p[f"{pid}_H_cm"]) for p in tape if p["split"] == "training"]
        allk = math.exp(np.mean(lr))
        for p in G["plants"]:
            if p[f"{pid}_H_cm"] is None:
                p[f"{pid}_Hcal_cm"] = None
                continue
            k = allk
            p[f"{pid}_Hcal_cm"] = round(p[f"{pid}_H_cm"] * k, 2)
            p[f"{pid}_Hcal_spe"] = (round(100 * (p[f"{pid}_Hcal_cm"] - p["tape_h_cm"]) / p["tape_h_cm"], 1)
                                    if p["tape_h_cm"] else None)
        G.setdefault("height_constant", {})[pid] = round(allk, 3)
    hsum, hsum_tr = {}, {}
    for pid in SEVEN:
      for which, dst in (("testing", hsum), ("training", hsum_tr)):
        s = {}
        for g in ("crop", "weed", "all"):
            rs = [p for p in tape if (g == "all" or p["group"] == g) and p["split"] == which]
            s[g] = {"n": len(rs),
                    "raw_mdape": med([abs(p[f"{pid}_H_spe"]) for p in rs]),
                    "raw_signed": med([p[f"{pid}_H_spe"] for p in rs]),
                    "cal_mdape": med([abs(p[f"{pid}_Hcal_spe"]) for p in rs]),
                    "cal_signed": med([p[f"{pid}_Hcal_spe"] for p in rs])}
        dst[pid] = s
    # ---------------------------------------------------------------- volume signed errors (plants, objects)
    vsigned = {}
    for pid in SEVEN:
        vsigned[pid] = {
            g: med([100 * (p[f"{pid}_V_L"] - p["lidar_V_L"]) / p["lidar_V_L"] for p in plants
                    if p["group"] == g and p[f"{pid}_V_L"] and p["split"] == "testing"])
            for g in ("crop", "weed", "indoor")}
        vsigned[pid]["objects"] = med([100 * (o[f"{pid}_V_L"] - o["true_V_L"]) / o["true_V_L"]
                                       for o in G["objects"] if o[f"{pid}_V_L"] and o["split"] == "testing"])
    # ---------------------------------------------------------------- pooled vs per-class volume constant
    field = [p for p in plants if p["group"] in ("crop", "weed")]

    def kfit(grp, get):
        tr = [p for p in grp if p["split"] == "training"]
        return math.exp(np.mean([math.log(p["lidar_V_L"] / get(p)) for p in tr]))
    classcal = {}
    for pid in SEVEN:
        get = lambda p, pid=pid: p[f"{pid}_raw_L"]
        res = {}
        for mode, groups in (("pooled", [field]), ("per_class", [[p for p in field if p["group"] == g]
                                                                 for g in ("crop", "weed")])):
            e = {"crop": [], "weed": []}
            for grp in groups:
                k = kfit(grp, get)
                for p in grp:
                    if p["split"] == "testing":
                        e[p["group"]].append(100 * abs(k * get(p) - p["lidar_V_L"]) / p["lidar_V_L"])
            res[mode] = {g: med(x) for g, x in e.items()}
        classcal[pid] = res
    # ---------------------------------------------------------------- tape envelope vs LiDAR
    te = [p for p in plants if pi[p["subject_id"]]["tape_envelope_L"]]
    kt = math.exp(np.mean([math.log(p["lidar_V_L"] / pi[p["subject_id"]]["tape_envelope_L"])
                           for p in te if p["split"] == "training"]))
    tv = [(kt * pi[p["subject_id"]]["tape_envelope_L"], p["lidar_V_L"]) for p in te if p["split"] == "testing"]
    tape_vs_lidar = {"n": len(tv), "n_training": sum(p["split"] == "training" for p in te),
                     "mdape": med([100 * abs(a - b) / b for a, b in tv])}
    # ---------------------------------------------------------------- herbicide mapping
    fit = [(p["tape_h_cm"], p["lidar_V_L"]) for p in plants
           if p["tape_h_cm"] and p["group"] in ("crop", "weed") and p["split"] == "training"]
    b, la = np.polyfit(np.log([h for h, _ in fit]), np.log([v for _, v in fit]), 1)
    V6 = float(math.exp(la + b * math.log(IN6)))
    step = lambda over: None if over is None else (48 if over else 32)
    herb = []
    for p in G["plants"]:
        if p["group"] not in ("crop", "weed") or p["excluded"]:
            continue
        hp, vp = p["P21_Hcal_cm"], p["P21_V_L"]
        herb.append({"subject_id": p["subject_id"], "target": p["target"], "group": p["group"], "split": p["split"],
                     "tape_h_cm": p["tape_h_cm"], "tape_h_range": p["tape_h_range"],
                     "P21_Hcal_cm": hp, "lidar_V_L": p["lidar_V_L"], "P21_V_L": vp,
                     "rate_tape": step(p["tape_h_cm"] > IN6) if p["tape_h_cm"] else None,
                     "rate_height": step(hp > IN6),
                     "rate_volume": step(vp > V6),
                     "rate_lidar_volume": step(p["lidar_V_L"] > V6)})
    ht = [h for h in herb if h["rate_tape"]]
    htt = [h for h in ht if h["split"] == "testing"]
    herb_summary = {"n_tape_testing": len(htt),
                    "agree_height_testing": sum(h["rate_height"] == h["rate_tape"] for h in htt),
                    "agree_volume_testing": sum(h["rate_volume"] == h["rate_tape"] for h in htt),"V6_L": round(V6, 1), "fit_n": len(fit), "fit_exponent": round(float(b), 2),
                    "n_targets": len(herb), "n_tape": len(ht),
                    "n_tape_over6": sum(h["rate_tape"] == 48 for h in ht),
                    "agree_height": sum(h["rate_height"] == h["rate_tape"] for h in ht),
                    "agree_volume": sum(h["rate_volume"] == h["rate_tape"] for h in ht),
                    "agree_lidar_volume": sum(h["rate_lidar_volume"] == h["rate_tape"] for h in ht),
                    "n_height_over6": sum(h["rate_height"] == 48 for h in herb),
                    "n_volume_over6": sum(h["rate_volume"] == 48 for h in herb)}
    out = {"summary": G["summary"], "summary_training": G["summary_training"], "summary_all": G["summary_all"],
           "volume_constant": G["volume_constant"], "split": G["split"], "height_summary_training": hsum_tr,
           "height_summary": hsum, "height_constant": G["height_constant"],
           "volume_signed": vsigned, "class_calibration": classcal, "tape_vs_lidar": tape_vs_lidar, "herbicide": herb,
           "herbicide_summary": herb_summary, "plants": G["plants"], "objects": G["objects"]}
    json.dump(out, open(A / "paper_0926_data.json", "w"), indent=1)
    for pid in SEVEN:
        print(pid, hsum[pid]["all"], hsum[pid]["crop"]["cal_mdape"], hsum[pid]["weed"]["cal_mdape"], vsigned[pid])
    print("tape vs LiDAR", tape_vs_lidar)
    print("herbicide", herb_summary)


if __name__ == "__main__":
    main()
