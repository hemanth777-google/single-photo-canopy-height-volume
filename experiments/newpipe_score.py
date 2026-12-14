#!/usr/bin/env python3
"""Score the new pipelines exactly like P1 to P7 (paper_0926_data.py / general_pipelines_scores.py rules).

  objects  16 known objects, volume and p95 height against the ruler, uncalibrated; object height
           constant = exp(mean ln(true / estimate)) over the training objects (as the paper's OHCAL)
  plants   raw litres x ONE constant per stratum fitted on the training targets of split_7030.json
           (field = scored crops + weeds; indoor separately), MdAPE against the iPhone LiDAR reference;
           p95 height against the point tape height, raw and after the plant height constant
           (exp(mean ln(tape / estimate)) over the training plants with a tape height)
  summary  testing set (the headline), training set, and all targets

New pipelines (code IDs, because P8 to P11 are taken by older project pipelines):
  N8   MoGe-2 + ground plane, MoGe-2's own scale        -> paper label P8
  N9   MoGe-2 + ground plane, scaled to camera height   -> paper label P9
  N10  Hunyuan3D 2.0 closed shape scaled by N9          -> paper label P10 (if newpipe_shape.json exists)
P1 to P7 are copied from the same testing summaries as the paper (fig_1011_bars.json, paper_0926_data.json).

Writes results/appl/newpipe/scores.json
Usage: venv/bin/python experiments/newpipe_score.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results" / "appl"
NP = A / "newpipe"
LABEL_NEW = {"N8": "P8", "N9": "P9", "N10": "P10"}


def median(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def pe(e, t):
    return 100.0 * (e - t) / t


def kfit(pairs):
    return math.exp(float(np.mean([math.log(t / e) for e, t in pairs])))


def main(geo=None, pids=None, labels=None, out=NP / "scores.json"):
    """geo/pids/labels let newpipe_select.py score extra backbones with exactly these rules"""
    D = json.load(open(A / "paper_0926_data.json"))
    geo = geo or {r["id"]: r for r in json.load(open(NP / "geometry.json"))}
    labels = labels or LABEL_NEW
    shape = {r["id"]: r for r in json.load(open(NP / "shape.json"))} if (NP / "shape.json").exists() else {}
    man = json.load(open(NP / "manifest.json"))
    pids = pids or ["N8", "N9"] + (["N10"] if shape else [])

    def est(tid, pid):
        r = shape.get(tid, {}) if pid == "N10" else geo[tid]
        return r.get(f"{pid}_vol_L"), r.get(f"{pid}_H_p95_cm")

    objs = {o["object"]: o for o in D["objects"]}
    plants = {p["subject_id"]: p for p in D["plants"]}
    O, PL = [], []
    for t in man:
        if t["kind"] == "object":
            o = objs[t["name"]]
            row = {"id": t["id"], "object": t["name"], "split": o["split"], "true_V_L": o["true_V_L"],
                   "true_H_cm": o["true_H_cm"], "H_est_m": geo[t["id"]]["H_est_m"], "H_nom_m": t["H_nom_m"]}
            for pid in pids:
                v, h = est(t["id"], pid)
                row[f"{pid}_V_L"], row[f"{pid}_H_cm"] = v, h
            O.append(row)
        else:
            p = plants[t["name"]]
            row = {"id": t["id"], "subject_id": t["name"], "target": p["target"], "group": p["group"],
                   "excluded": p["excluded"], "split": p["split"], "lidar_V_L": p["lidar_V_L"],
                   "tape_h_cm": p["tape_h_cm"], "H_est_m": geo[t["id"]]["H_est_m"], "H_nom_m": t["H_nom_m"]}
            for pid in pids:
                v, h = est(t["id"], pid)
                row[f"{pid}_raw_L"], row[f"{pid}_H_cm"] = v, h
            PL.append(row)
    consts = {}
    for pid in pids:
        # plant volume constants, per stratum, training only
        for name, strat in (("field", lambda x: x["group"] in ("crop", "weed") and not x["excluded"]),
                            ("indoor", lambda x: x["group"] == "indoor")):
            rs = [x for x in PL if strat(x)]
            tr = [(x[f"{pid}_raw_L"], x["lidar_V_L"]) for x in rs if x["split"] == "training" and x[f"{pid}_raw_L"]]
            k = kfit(tr)
            consts.setdefault(pid, {})[f"volume_{name}"] = k
            for x in rs:
                x[f"{pid}_V_L"] = x[f"{pid}_raw_L"] * k if x[f"{pid}_raw_L"] else None
        # plant height constant (training plants with a point tape height, excluded ones included, as the paper)
        kh = kfit([(x[f"{pid}_H_cm"], x["tape_h_cm"]) for x in PL
                   if x["tape_h_cm"] and x["split"] == "training" and x[f"{pid}_H_cm"]])
        consts[pid]["height_plants"] = kh
        for x in PL:
            x[f"{pid}_Hcal_cm"] = x[f"{pid}_H_cm"] * kh if x[f"{pid}_H_cm"] else None
        ko = kfit([(o[f"{pid}_H_cm"], o["true_H_cm"]) for o in O if o["split"] == "training" and o[f"{pid}_H_cm"]])
        consts[pid]["height_objects"] = ko
        for o in O:
            o[f"{pid}_Hcal_cm"] = o[f"{pid}_H_cm"] * ko if o[f"{pid}_H_cm"] else None

    def summ(which):
        res_ = {}
        for pid in pids:
            oo = [o for o in O if which in (None, o["split"])]
            pp = [x for x in PL if which in (None, x["split"])]
            s = {"volume": {"objects": median([abs(pe(o[f"{pid}_V_L"], o["true_V_L"])) for o in oo if o[f"{pid}_V_L"]])},
                 "height_raw": {"objects": median([abs(pe(o[f"{pid}_H_cm"], o["true_H_cm"])) for o in oo
                                                   if o[f"{pid}_H_cm"]])},
                 "height_cal": {"objects": median([abs(pe(o[f"{pid}_Hcal_cm"], o["true_H_cm"])) for o in oo
                                                   if o[f"{pid}_Hcal_cm"]])}}
            for g, k in (("crop", "crops"), ("weed", "weeds"), ("indoor", "indoor")):
                s["volume"][k] = median([abs(pe(x[f"{pid}_V_L"], x["lidar_V_L"])) for x in pp
                                         if x["group"] == g and not x["excluded"] and x[f"{pid}_V_L"]])
                if g != "indoor":
                    hp = [x for x in pp if x["group"] == g and x["tape_h_cm"] and x[f"{pid}_H_cm"]]
                    s["height_raw"][k] = median([abs(pe(x[f"{pid}_H_cm"], x["tape_h_cm"])) for x in hp])
                    s["height_cal"][k] = median([abs(pe(x[f"{pid}_Hcal_cm"], x["tape_h_cm"])) for x in hp])
            s["volume_signed"] = {
                "objects": median([pe(o[f"{pid}_V_L"], o["true_V_L"]) for o in oo if o[f"{pid}_V_L"]]),
                **{k: median([pe(x[f"{pid}_V_L"], x["lidar_V_L"]) for x in pp
                              if x["group"] == g and not x["excluded"] and x[f"{pid}_V_L"]])
                   for g, k in (("crop", "crops"), ("weed", "weeds"))}}
            res_[labels[pid]] = s
        return res_

    # camera height read from the photograph (MoGe-2 + plane) against the nominal camera height
    cam = [pe(r["H_est_m"], r["H_nom_m"]) for r in O + PL]
    camh = {"median_signed_pct": median(cam), "median_abs_pct": median([abs(c) for c in cam]),
            "objects_median_m": median([r["H_est_m"] for r in O]),
            "plants_median_m": median([r["H_est_m"] for r in PL]), "n": len(cam)}
    bars7 = json.load(open(A / "fig_1011_bars.json"))
    S = D["summary"]
    from importlib import util
    spec = util.spec_from_file_location("c", ROOT / "report_builders" / "paper_0926_common.py")
    c = util.module_from_spec(spec)
    spec.loader.exec_module(c)
    seven = {}
    for p in c.SEVEN:
        b = bars7[p]
        seven[c.LABEL[p]] = {"volume": dict(b["volume"], indoor=S[p]["indoor"]["V_mdape"]),
                             "height_raw": b["height_raw"], "height_cal": b["height_cal"]}
    res = {"testing": {**seven, **summ("testing")}, "training_new": summ("training"), "all_new": summ(None),
           "camera_height": camh, "constants": consts, "objects": O, "plants": PL,
           "note": "P1-P7 from the paper (testing). P8 = N8 MoGe-2 own scale, P9 = N9 scaled to the nominal camera "
                   "height, P10 = N10 Hunyuan3D 2.0 shape. Same masks, split and rules as the paper."}
    json.dump(res, open(out, "w"), indent=1)
    print("camera height from the photo:", {k: round(v, 3) if isinstance(v, float) else v for k, v in camh.items()})
    hdr = "         vol obj  crop  weed  indoor | H raw obj crop weed | H cal obj crop weed"
    print(hdr)
    f = lambda x: f"{x:6.1f}" if x is not None else "   -  "
    for lab, s in res["testing"].items():
        print(f"{lab:5s} " + " ".join(f(s["volume"][k]) for k in ("objects", "crops", "weeds", "indoor")) + " |"
              + " ".join(f(s["height_raw"][k]) for k in ("objects", "crops", "weeds")) + " |"
              + " ".join(f(s["height_cal"][k]) for k in ("objects", "crops", "weeds")))
    return res


if __name__ == "__main__":
    main()
