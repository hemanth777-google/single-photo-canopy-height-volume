#!/usr/bin/env python3
"""Score FAMS against P8 (2026-10-18). Same split and protocol as the paper:
  raw  = no constant at all (tests whether the scale is physically right)
  cal  = one constant per quantity fitted on TRAINING targets (objects: height, volume; field plants: volume;
         plants: height on tape plants, excluded included as the paper), MdAPE on TESTING
Truth: objects = ruler (exact); plant height = tape; plant volume = LiDAR reference as published (vertex) and the
dense-surface reference (innov_reference_sampling.py).
Writes results/appl/innov/fams_scores.json
"""
import json, math
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results/appl"
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
G = json.load(open(A / f"innov/fams_geometry{TAG}.json"))["rows"]
SC = json.load(open(A / "newpipe/scores_candidates.json"))
OBJ = {o["id"]: o for o in SC["objects"]}
PL = {p["id"]: p for p in SC["plants"]}
RS = {r["subject_id"]: r for r in json.load(open(A / "innov/reference_sampling.json"))}
VARS = ["P8", "FAMS_af", "FAMS_lens", "FUSE"]


def med_ape(pairs):
    return float(np.median([abs(100 * (e - t) / t) for e, t in pairs])) if pairs else None


def kfit(pairs):
    return math.exp(float(np.mean([math.log(t / e) for e, t in pairs]))) if pairs else 1.0


def cells(v):
    out = {}
    rows = [g for g in G if v in g and (g[v]["s"] if g.get(v) else None)]
    def est(g, q):
        return g[v].get(q)
    # ---- objects (truth exact)
    ob = [(g, OBJ[g["id"]]) for g in rows if g["kind"] == "object" and g["id"] in OBJ]
    for q, tk in (("H_cm", "true_H_cm"), ("V_L", "true_V_L")):
        tr = [(est(g, q), o[tk]) for g, o in ob if o["split"] == "training" and est(g, q)]
        te = [(est(g, q), o[tk]) for g, o in ob if o["split"] == "testing" and est(g, q)]
        k = kfit(tr)
        out[f"obj_{q}_raw"] = med_ape(te); out[f"obj_{q}_cal"] = med_ape([(k * e, t) for e, t in te])
        out[f"obj_{q}_raw_all"] = med_ape(tr + te)
    # ---- plant height vs tape (crops, weeds)
    pl = [(g, PL[g["id"]]) for g in rows if g["kind"] == "plant" and g["id"] in PL]
    tp = [(g, p) for g, p in pl if p.get("tape_h_cm") and est(g, "H_cm")]
    k = kfit([(est(g, "H_cm"), p["tape_h_cm"]) for g, p in tp if p["split"] == "training"])
    for grp in ("crop", "weed"):
        te = [(est(g, "H_cm"), p["tape_h_cm"]) for g, p in tp if p["split"] == "testing" and p["group"] == grp]
        al = [(est(g, "H_cm"), p["tape_h_cm"]) for g, p in tp if p["group"] == grp]
        out[f"{grp}_H_raw"], out[f"{grp}_H_cal"] = med_ape(te), med_ape([(k * e, t) for e, t in te])
        out[f"{grp}_H_raw_all"], out[f"{grp}_H_cal_all"] = med_ape(al), med_ape([(k * e, t) for e, t in al])
    # ---- plant volume (field, non-excluded), two references
    fv = [(g, p) for g, p in pl if p["group"] in ("crop", "weed") and not p["excluded"] and est(g, "V_L")
          and p["subject_id"] in RS]
    for ref in ("vertex", "dense"):
        R = (lambda p: p["lidar_V_L"]) if ref == "vertex" else (lambda p: RS[p["subject_id"]]["dense_L"])
        k = kfit([(est(g, "V_L"), R(p)) for g, p in fv if p["split"] == "training"])
        for grp in ("crop", "weed"):
            te = [(est(g, "V_L"), R(p)) for g, p in fv if p["split"] == "testing" and p["group"] == grp]
            al = [(est(g, "V_L"), R(p)) for g, p in fv if p["group"] == grp]
            out[f"{grp}_V_{ref}_raw"], out[f"{grp}_V_{ref}_cal"] = med_ape(te), med_ape([(k * e, t) for e, t in te])
            out[f"{grp}_V_{ref}_cal_all"] = med_ape([(k * e, t) for e, t in al])
            out[f"{grp}_V_{ref}_raw_all"] = med_ape(al)
        out[f"k_V_{ref}"] = k
    def trmd(pairs_tr):
        return med_ape(pairs_tr)
    ktr = {}
    obtr = [(g, o) for g, o in ob if o["split"] == "training"]
    for q, tk in (("H_cm", "true_H_cm"), ("V_L", "true_V_L")):
        prs = [(est(g, q), o[tk]) for g, o in obtr if est(g, q)]
        out[f"TRAIN_obj_{q}_cal"] = med_ape([(kfit(prs) * e, t) for e, t in prs])
    out["TRAIN_obj_V_raw"] = med_ape([(est(g, "V_L"), o["true_V_L"]) for g, o in obtr if est(g, "V_L")])
    kh = kfit([(est(g, "H_cm"), p["tape_h_cm"]) for g, p in tp if p["split"] == "training"])
    for grp in ("crop", "weed"):
        prs = [(est(g, "H_cm"), p["tape_h_cm"]) for g, p in tp if p["split"] == "training" and p["group"] == grp]
        out[f"TRAIN_{grp}_H_cal"] = med_ape([(kh * e, t) for e, t in prs])
        kv = kfit([(est(g, "V_L"), p["lidar_V_L"]) for g, p in fv if p["split"] == "training"])
        prs = [(est(g, "V_L"), p["lidar_V_L"]) for g, p in fv if p["split"] == "training" and p["group"] == grp]
        out[f"TRAIN_{grp}_V_cal"] = med_ape([(kv * e, t) for e, t in prs])
    six = ["TRAIN_obj_V_L_cal", "TRAIN_crop_V_cal", "TRAIN_weed_V_cal", "TRAIN_obj_H_cm_cal", "TRAIN_crop_H_cal", "TRAIN_weed_H_cal"]
    out["TRAIN_rule_mean"] = float(np.mean([out[c] for c in six]))
    return out


def main():
    S = {v: cells(v) for v in VARS}
    json.dump(S, open(A / f"innov/fams_scores{TAG}.json", "w"), indent=1)
    keys = list(S["P8"].keys())
    print(f"{'cell (TESTING unless _all)':28s}" + "".join(f"{v:>11s}" for v in VARS))
    for k in keys:
        print(f"{k:28s}" + "".join(f"{S[v].get(k):11.1f}" if isinstance(S[v].get(k), float) else f"{'-':>11s}" for v in VARS))


if __name__ == "__main__":
    main()
