#!/usr/bin/env python3
"""Per-target values of P8 for the manuscript (2026-10-12).

P8 = `mogek_cam` of experiments/newpipe_select.py: MoGe-2 given the assumed focal length, a RANSAC ground plane
fitted in the photograph, and the point map rescaled so that the camera-to-plane distance equals the nominal
camera height; same masks, matched operator, 70/30 split and constants as P1 to P7 (newpipe_score.py rules).

The constants and errors are recomputed here target by target, with exactly the rules of newpipe_score.main,
and the summaries are asserted equal to results/appl/newpipe/select.json, so the paper prints the same numbers
as the selection.

Writes results/appl/paper_p8_data.json
Usage: venv/bin/python experiments/paper_p8_data.py
"""
from __future__ import annotations

import json
import math

import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results" / "appl"
NP = A / "newpipe"
PID, SRC = "mogek_cam", "N9"          # N9 = point map scaled to the nominal camera height


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def pe(e, t):
    return 100.0 * (e - t) / t


def kfit(pairs):
    return math.exp(sum(math.log(t / e) for e, t in pairs) / len(pairs))


def main():
    D = json.load(open(A / "paper_0926_data.json"))
    geo = {r["id"]: r for r in json.load(open(NP / "geometry_mogek.json"))}
    man = json.load(open(NP / "manifest.json"))
    objs = {o["object"]: o for o in D["objects"]}
    plants = {p["subject_id"]: p for p in D["plants"]}
    O, PL = [], []
    for t in man:
        g = geo[t["id"]]
        mfrac = float((cv2.imread(str(NP / "inputs" / f"{t['id']}_mask.png"), 0) > 0).mean())
        base = {"mask_frac": round(mfrac, 4), "V_raw_L": g[f"{SRC}_vol_L"], "H_cm": g[f"{SRC}_H_p95_cm"], "H_est_m": g["H_est_m"],
                "H_nom_m": t["H_nom_m"], "tilt_deg": g["tilt_deg"]}
        if t["kind"] == "object":
            o = objs[t["name"]]
            O.append({"object": t["name"], "split": o["split"], "true_V_L": o["true_V_L"],
                      "true_H_cm": o["true_H_cm"], **base, "V_L": base["V_raw_L"]})
        else:
            p = plants[t["name"]]
            PL.append({"subject_id": t["name"], "target": p["target"], "group": p["group"], "excluded": p["excluded"],
                       "split": p["split"], "lidar_V_L": p["lidar_V_L"], "tape_h_cm": p["tape_h_cm"], **base})
    # volume constants: field (crops + weeds, not excluded) and indoor, training only
    K = {}
    for name, strat in (("field", lambda x: x["group"] in ("crop", "weed") and not x["excluded"]),
                        ("indoor", lambda x: x["group"] == "indoor")):
        rs = [x for x in PL if strat(x)]
        K[f"volume_{name}"] = k = kfit([(x["V_raw_L"], x["lidar_V_L"]) for x in rs
                                        if x["split"] == "training" and x["V_raw_L"]])
        for x in rs:
            x["V_L"] = x["V_raw_L"] * k if x["V_raw_L"] else None
    K["height_plants"] = kh = kfit([(x["H_cm"], x["tape_h_cm"]) for x in PL
                                   if x["tape_h_cm"] and x["split"] == "training" and x["H_cm"]])
    for x in PL:
        x["Hcal_cm"] = x["H_cm"] * kh if x["H_cm"] else None
    K["height_objects"] = ko = kfit([(o["H_cm"], o["true_H_cm"]) for o in O if o["split"] == "training"])
    for o in O:
        o["Hcal_cm"] = o["H_cm"] * ko

    def summ(which):
        oo = [o for o in O if which in (None, o["split"])]
        pp = [x for x in PL if which in (None, x["split"])]
        s = {"volume": {"objects": median([abs(pe(o["V_L"], o["true_V_L"])) for o in oo])},
             "volume_signed": {"objects": median([pe(o["V_L"], o["true_V_L"]) for o in oo])},
             "height_raw": {"objects": median([abs(pe(o["H_cm"], o["true_H_cm"])) for o in oo])},
             "height_raw_signed": {"objects": median([pe(o["H_cm"], o["true_H_cm"]) for o in oo])},
             "height_cal": {"objects": median([abs(pe(o["Hcal_cm"], o["true_H_cm"])) for o in oo])}}
        for g, k in (("crop", "crops"), ("weed", "weeds"), ("indoor", "indoor")):
            v = [pe(x["V_L"], x["lidar_V_L"]) for x in pp if x["group"] == g and not x["excluded"] and x["V_L"]]
            s["volume"][k] = median([abs(e) for e in v])
            s["volume_signed"][k] = median(v)
        for g, k in (("crop", "crops"), ("weed", "weeds"), (None, "plants")):
            hp = [x for x in pp if (g is None and x["group"] in ("crop", "weed") or x["group"] == g)
                  and x["tape_h_cm"] and x["H_cm"]]
            s["height_raw"][k] = median([abs(pe(x["H_cm"], x["tape_h_cm"])) for x in hp])
            s["height_raw_signed"][k] = median([pe(x["H_cm"], x["tape_h_cm"]) for x in hp])
            s["height_cal"][k] = median([abs(pe(x["Hcal_cm"], x["tape_h_cm"])) for x in hp])
            s.setdefault("height_cal_signed", {})[k] = median([pe(x["Hcal_cm"], x["tape_h_cm"]) for x in hp])
        return s

    res = {"testing": summ("testing"), "training": summ("training"), "all": summ(None)}
    # must reproduce the selection file exactly
    sel = next(r for r in json.load(open(NP / "select.json"))["ranking"] if r["pid"] == PID)
    for which, key in (("testing", "test"), ("all", "all")):
        for m in ("volume", "height_raw", "height_cal", "volume_signed"):
            for g, v in sel[key][m].items():
                assert abs(res[which][m][g] - v) < 1e-9, (which, m, g, res[which][m][g], v)
    tr = res["training"]
    cells = [tr["volume"]["objects"], tr["volume"]["crops"], tr["volume"]["weeds"],
             tr["height_cal"]["objects"], tr["height_cal"]["crops"], tr["height_cal"]["weeds"]]
    assert all(abs(a - b) < 1e-9 for a, b in zip(cells, sel["train_cells"]))
    # camera height read from the photograph by the same model at its own scale, against the nominal height
    cam = [pe(r["H_est_m"], r["H_nom_m"]) for r in O + PL]
    ranking = json.load(open(NP / "select.json"))["ranking"]
    out = {"pid": PID, "backbone": sel["backbone"], "constants": K, "summary": res,
           "camera_height_pct": {"median_signed": median(cam), "n": len(cam)},
           "selection": {"n_versions": len(ranking), "train_mean": sel["train_mean"],
                         "runner_up": {"pid": ranking[1]["pid"], "backbone": ranking[1]["backbone"],
                                       "train_mean": ranking[1]["train_mean"]},
                         "models": sorted({r["backbone"].split(",")[0].split(" ViT")[0] for r in ranking})},
           "objects": O, "plants": PL}
    json.dump(out, open(A / "paper_p8_data.json", "w"), indent=1)
    t = res["testing"]
    print("TESTING vol obj/crop/weed/indoor", [round(t["volume"][k], 1) for k in ("objects", "crops", "weeds", "indoor")])
    print("TESTING H raw obj/plants", round(t["height_raw"]["objects"], 1), round(t["height_raw"]["plants"], 1),
          "| H cal plants", round(t["height_cal"]["plants"], 1), "| constants", {k: round(v, 3) for k, v in K.items()})


if __name__ == "__main__":
    main()
