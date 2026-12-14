#!/usr/bin/env python3
"""Ten candidate pipelines scored the same way on rigid objects, crops and weeds.

Candidates: P1, P2, P3, P20, P18 (built for plants) and P21 to P25 (built for
rigid objects). Every one is now available on all three target types:

  objects  16 (8 September on concrete, 3 July on the dark table, 5 October on
           concrete = Experiment 7, added 2026-10-05 as testing objects). P1 to P20 with
           the verified object mask (ko7_pipelines 'geo', known_object_validation
           'reference_mask'); P21 to P25 from ko7_all_objects. Uncalibrated.
           Volume truth = ruler (both oranges: spheroid 7.7 x 8.5 cm, same orange;
           no water displacement since 2026-10-05); height truth = ruler height.
  crops    20 scored field crops; weeds 9 scored field weeds. Volume against the
           iPhone LiDAR (3D Scanner App) height-field volume after ONE constant
           per pipeline fitted on the TRAINING field plants of split_7030.json
           (70/30, 2026-09-28; replaced the leave-one-out constant of 09-26,
           whose outputs are kept in results/appl/loo_0927/). Raw litres:
           track1_raw.csv (P1 P2 P3), matched_operator_raw.json (P18 P20),
           general_pipelines_plants.json (P21 to P25).
  indoor   5 indoor ornamental plants, own constant fitted on the 3 training plants.

Every summary is given for the testing set ("summary", the headline), the
training set ("summary_training") and all targets ("summary_all").

Metrics (Hemanth 2026-09-26: no ordering, no within-2x): absolute percentage
error per target, summarised by the median (MdAPE), and the median signed
percentage error for height (shows the compression).

Height: tape height (maximum canopy height, S5 only) is compared with the 95th
percentile and the maximum of each pipeline's height map. Tape readings recorded
as ranges (weed 4, 5: 0 to 10 cm; weed 9: 10 to 17 cm) are not scored.

Writes results/appl/general_pipelines_scores.json
Usage: venv/bin/python experiments/general_pipelines_scores.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
A = ROOT / "results" / "appl"
CANDS = ["P1", "P2", "P3", "P20", "P18", "P21", "P22", "P23", "P24", "P25"]
OLD = ["P1", "P2", "P3", "P20", "P18"]
NEW = ["P21", "P22", "P23", "P24", "P25"]
S3NAME = {"S3-01": "Small box (July, ultrawide)", "S3-02": "Large box (July)", "S3-03": "Orange (July)"}


def loo(raw, ref):
    v, r = np.array(raw, float), np.array(ref, float)
    lr = np.log(r / v)
    return [float(v[i] * math.exp((lr.sum() - lr[i]) / (len(v) - 1))) for i in range(len(v))]


def fit_k(raw, ref):
    """exp(mean ln(ref / raw)) over the training targets."""
    return math.exp(float(np.mean(np.log(np.array(ref, float) / np.array(raw, float)))))


RAWCOL = {"P1": ("t1", "raw_M3D-HSV-SUP"), "P2": ("t1", "raw_M3D-HSV-MED"), "P3": ("t1", "raw_ZOE-HSV-SUP"),
          "P18": ("mo", "V|metric3d|exgr|median|matched"), "P20": ("mo", "V|metric3d|hsv|median|matched")}
SPLIT = json.load(open(A / "split_7030.json"))


def ape(p, t):
    return 100.0 * abs(p - t) / t


def spe(p, t):
    return 100.0 * (p - t) / t


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.median(xs)), 1) if xs else None


def objects():
    allo = json.load(open(A / "ko7_all_objects.json"))
    truth = {}
    for r in allo:
        truth.setdefault(r["object"], {"V": r["true_vol_L"], "H": r["true_H_cm"], "set": r["set"]})
    pred = {o: {} for o in truth}
    for r in allo:
        if r["pid"] in NEW + ["P18", "LiDAR"]:
            pred[r["object"]][r["pid"]] = (r["vol_L"], r.get("H_p95_cm"))
    for r in json.load(open(A / "ko7_pipelines.json")):
        if r["mode"] == "geo" and r["pid"] in OLD:
            pred[r["object"]].setdefault(r["pid"], (r.get("vol_L"), r.get("H_p95_cm")))
    for r in json.load(open(A / "known_object_validation.json")):
        if r["mode"] == "reference_mask" and r["pid"] in OLD:
            pred[S3NAME[r["subject_id"]]].setdefault(r["pid"], (r.get("vol_L"), r.get("H_p95_cm")))
    for r in json.load(open(A / "ko5_new_objects.json"))["rows"]:          # Experiment 7 (2026-10-05)
        if r["pid"] in OLD:
            pred[r["object"]].setdefault(r["pid"], (r.get("vol_L"), r.get("H_p95_cm")))
    rows = []
    for o, t in truth.items():
        row = {"object": o, "set": t["set"], "true_V_L": t["V"], "true_H_cm": t["H"]}
        for pid in CANDS + ["LiDAR"]:
            v, h = pred[o].get(pid, (None, None))
            row[f"{pid}_V_L"], row[f"{pid}_H_cm"] = v, h
            row[f"{pid}_V_ape"] = round(ape(v, t["V"]), 1) if v else None
            row[f"{pid}_H_spe"] = round(spe(h, t["H"]), 1) if (h is not None and t["H"]) else None
        rows.append(row)
    return rows


def plants():
    import csv
    pi = {r["subject_id"]: r for r in json.load(open(A / "full_metrics.json"))["per_image"]}
    ph = {r["subject_id"]: r for r in json.load(open(A / "pipeline_heights.json"))}
    gp = {r["subject_id"]: r for r in json.load(open(A / "general_pipelines_plants.json"))["rows"]}
    src = {"t1": {r["subject_id"]: r for r in csv.DictReader(open(ROOT / "results/benchmark/track1_raw.csv"))},
           "mo": {r["subject_id"]: r for r in json.load(open(A / "matched_operator_raw.json"))}}

    def rawv(pid, sid):
        if pid in RAWCOL:
            tab, col = RAWCOL[pid]
            v = src[tab].get(sid, {}).get(col)
            v = float(v) if v not in (None, "") else None
        else:
            v = gp[sid][f"{pid}_vol_L"]
        return v if (v is not None and v > 0 and math.isfinite(v)) else None
    rows = []
    for sid, r in pi.items():
        group = ("indoor" if r["env"] != "field" else r["cls"])
        point = r["tape_h_cm"] is not None and r["tape_h_lo_cm"] == r["tape_h_hi_cm"]
        row = {"subject_id": sid, "name": r["name"], "group": group, "excluded": r["excluded"],
               "split": SPLIT["plants"].get(sid),
               "lidar_V_L": r["reference_L"], "tape_h_cm": r["tape_h_cm"] if point else None,
               "tape_h_range": None if point or r["tape_h_cm"] is None
               else f"{r['tape_h_lo_cm']:g} to {r['tape_h_hi_cm']:g}"}
        for pid in CANDS:
            row[f"{pid}_raw_L"] = rawv(pid, sid)
            row[f"{pid}_V_L"] = None
            if pid in OLD:
                row[f"{pid}_H_cm"] = ph[sid].get(f"{pid}_H_p95_cm")
                row[f"{pid}_Hmax_cm"] = ph[sid].get(f"{pid}_H_max_cm")
            else:
                row[f"{pid}_H_cm"] = gp[sid][f"{pid}_H_p95_cm"]
                row[f"{pid}_Hmax_cm"] = gp[sid][f"{pid}_H_max_cm"]
        rows.append(row)
    # one constant per pipeline and stratum, fitted on the TRAINING targets only
    kconst = {}
    for name, stratum in (("field", lambda x: x["group"] in ("crop", "weed") and not x["excluded"]),
                          ("indoor", lambda x: x["group"] == "indoor")):
        rs = [x for x in rows if stratum(x)]
        for pid in CANDS:
            tr = [x for x in rs if x["split"] == "training" and x[f"{pid}_raw_L"]]
            if len(tr) < 2:
                continue
            k = fit_k([x[f"{pid}_raw_L"] for x in tr], [x["lidar_V_L"] for x in tr])
            kconst.setdefault(name, {})[pid] = {"k": round(k, 5), "n_training": len(tr)}
            for x in rs:
                if x[f"{pid}_raw_L"]:
                    x[f"{pid}_V_L"] = round(x[f"{pid}_raw_L"] * k, 4)
    for x in rows:
        for pid in CANDS:
            v = x[f"{pid}_V_L"]
            x[f"{pid}_V_ape"] = round(ape(v, x["lidar_V_L"]), 1) if (v and not x["excluded"]) else None
            h = x[f"{pid}_H_cm"]
            x[f"{pid}_H_spe"] = round(spe(h, x["tape_h_cm"]), 1) if (h is not None and x["tape_h_cm"]) else None
    return rows, kconst


def summarise(objs, pls, which=None):
    if which:
        objs = [o for o in objs if o["split"] == which]
        pls = [x for x in pls if x["split"] == which]
    out = {}
    groups = {"objects": objs,
              "crops": [x for x in pls if x["group"] == "crop"],
              "weeds": [x for x in pls if x["group"] == "weed"],
              "indoor": [x for x in pls if x["group"] == "indoor"]}
    for pid in CANDS + ["LiDAR"]:
        s = {}
        for g, rs in groups.items():
            va = [x.get(f"{pid}_V_ape") for x in rs if x.get(f"{pid}_V_ape") is not None]
            hs = [x.get(f"{pid}_H_spe") for x in rs if x.get(f"{pid}_H_spe") is not None]
            s[g] = {"n_V": len(va), "V_mdape": med(va), "n_H": len(hs),
                    "H_mdape": med([abs(h) for h in hs]), "H_median_signed": med(hs)}
        out[pid] = s
    return out


def main():
    objs, (pls, kconst) = objects(), plants()
    for o in objs:
        o["split"] = SPLIT["objects"].get(o["object"], "testing" if o["set"].startswith(("July", "Experiment 7")) else "training")
    # provenance check: a leave-one-out constant on the raw values reproduces the stored 09-26 calibrated
    # values of P1, P2, P18, so the raw columns are the right ones
    pi = {r["subject_id"]: r for r in json.load(open(A / "full_metrics.json"))["per_image"]}
    f = [x for x in pls if x["group"] in ("crop", "weed") and not x["excluded"]]
    for pid in ("P1", "P2", "P18"):
        ok = [x for x in f if x[f"{pid}_raw_L"]]
        rep = loo([x[f"{pid}_raw_L"] for x in ok], [x["lidar_V_L"] for x in ok])
        worst = max(abs(a / pi[x["subject_id"]][pid] - 1) for a, x in zip(rep, ok))
        assert worst < 1e-3, (pid, worst)
    summ = summarise(objs, pls, "testing")
    summ_tr = summarise(objs, pls, "training")
    summ_all = summarise(objs, pls)
    for pid, s in summ.items():
        print(pid, " | ".join(f"{g}: V {v['V_mdape']} ({v['n_V']})  H {v['H_mdape']} / {v['H_median_signed']} ({v['n_H']})"
                              for g, v in s.items()))
    json.dump({"objects": objs, "plants": pls, "summary": summ, "summary_training": summ_tr,
               "summary_all": summ_all, "volume_constant": kconst, "split": SPLIT,
               "note": "V_ape against ruler/water (objects) or iPhone LiDAR (plants, after a constant fitted on the "
                       "training plants of split_7030.json); H_spe against ruler height (objects) or point tape "
                       "height (plants). summary = testing set only."},
              open(A / "general_pipelines_scores.json", "w"), indent=1)


if __name__ == "__main__":
    main()
