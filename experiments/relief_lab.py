#!/usr/bin/env python3
"""Relief lab (2026-10-20): re-measure the MoGe-2 pipeline (P8) after moving every point ALONG ITS CAMERA RAY so its
height above the photo's ground plane changes, then score with the paper protocol.

Why along the ray: a monocular network that under-reads relief also puts canopy points too far from the camera, so
their ground positions (X = x Z / f) are pushed outwards and the footprint is inflated. Scaling heights alone (the
paper's height constant) leaves that footprint error in place; moving the point along its ray fixes both together.

geometry(relief_fn) -> rows like geometry_mogek.json (N9 keys), using the SAME point maps, masks, ground planes
(stored plane of geometry_mogek.json) and operators as P8. relief_fn(tid, h, ctx) returns the corrected height map.
score(rows) -> paper-protocol MdAPE on testing and training, vertex and dense references.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "experiments"))
import newpipe_geometry as G                                             # noqa: E402
from known_object_validation import CROP_CM, dims                        # noqa: E402
from matched_operator_volume import matched_volume                       # noqa: E402

A = ROOT / "results" / "appl"
NP = A / "newpipe"
MAN = json.load(open(NP / "manifest.json"))
GEO = {r["id"]: r for r in json.load(open(NP / "geometry_mogek.json"))}
PAPER = json.load(open(A / "paper_0926_data.json"))
OBJ = {o["object"]: o for o in PAPER["objects"]}
PLA = {p["subject_id"]: p for p in PAPER["plants"]}
DENSE = {r["subject_id"]: r for r in json.load(open(A / "innov" / "reference_sampling.json"))}


CAM_H = {}          # optional per-target camera height override (metres); empty = nominal, as P8


def load(t, pm="mogek"):
    z = np.load(NP / f"pm_{pm}" / f"{t['id']}.npz")
    P, valid = z["points"].astype(np.float64), z["valid"]
    mask = cv2.imread(str(NP / "inputs" / f"{t['id']}_mask.png"), 0) > 0
    mask &= valid
    g = GEO[t["id"]]
    n, d = np.array(g["plane_n"]), float(g["plane_d_m"])
    Hc = CAM_H.get(t["id"], t["H_nom_m"])
    s = Hc / d                                              # P8: camera-to-plane distance = nominal camera height
    Q = P * s
    fx = float(z["intrinsics"][0, 0] * mask.shape[1])
    return {"Q": Q, "valid": valid, "mask": mask, "n": n, "D": Hc, "fx": fx}


def along_ray(Q, n, D, h_new):
    """move each point along its camera ray so its height above the plane n.P + D = 0 becomes h_new"""
    r = Q / np.where(np.abs(Q[..., 2:3]) > 1e-9, Q[..., 2:3], 1e-9)      # ray with z = 1
    nr = r @ n                                                            # < 0 for rays that reach the ground
    t = (h_new - D) / np.where(np.abs(nr) > 1e-9, nr, -1e-9)
    return r * t[..., None]


def measure(t, c, Q):
    n, D, mask, valid = c["n"], c["D"], c["mask"], c["valid"]
    h = np.clip(Q @ n + D, 0, None)
    h[~valid] = 0
    if t["kind"] == "object":
        e1, e2 = G.plane_basis(n)
        r = G.object_measure(h, Q @ e1, Q @ e2, mask)
    else:
        dc = np.where(valid, Q[..., 2], np.nan).astype(np.float32)
        hm = np.where(mask, h, 0).astype(np.float32)
        vol, _ = matched_volume(hm, dc, mask, c["fx"], c["fx"])
        dm = dims(hm, dc, mask, c["fx"], crop_cm=CROP_CM)
        r = {"H_p95_cm": dm.get("H_p95_cm"), "H_max_cm": dm.get("H_max_cm"), "vol_L": round(vol, 4)}
    return r


def geometry(relief_fn=None, ids=None, pm="mogek"):
    rows = []
    for t in MAN:
        if ids and t["id"] not in ids:
            continue
        c = load(t, pm)
        Q = c["Q"]
        if relief_fn is not None:
            h = np.clip(Q @ c["n"] + c["D"], 0, None)
            h_new = relief_fn(t, h, c)
            if h_new is not None:
                Q = np.where(c["valid"][..., None], along_ray(Q, c["n"], c["D"], h_new), Q)
        r = measure(t, c, Q)
        rows.append({"id": t["id"], "kind": t["kind"], "name": t["name"], **{f"N9_{k}": v for k, v in r.items()}})
    return rows


# ------------------------------------------------------------------ scoring (paper protocol, as newpipe_score.py)
def _ape(e, t):
    return abs(100.0 * (e - t) / t)


def _kfit(pairs):
    return math.exp(float(np.mean([math.log(t / e) for e, t in pairs])))


def score(rows):
    R = {r["id"]: r for r in rows}
    O, PL = [], []
    for t in MAN:
        r = R.get(t["id"])
        if r is None:
            continue
        if t["kind"] == "object":
            o = OBJ[t["name"]]
            O.append({"split": o["split"], "tV": o["true_V_L"], "tH": o["true_H_cm"], "V": r["N9_vol_L"],
                      "H": r["N9_H_p95_cm"]})
        else:
            p = PLA[t["name"]]
            PL.append({"sid": t["name"], "group": p["group"], "split": p["split"], "excl": p["excluded"],
                       "ref": p["lidar_V_L"], "dense": DENSE.get(t["name"], {}).get("dense_L"),
                       "tape": p["tape_h_cm"], "V": r["N9_vol_L"], "H": r["N9_H_p95_cm"]})
    out = {}
    ko = _kfit([(o["H"], o["tH"]) for o in O if o["split"] == "training" and o["H"]])
    kh = _kfit([(x["H"], x["tape"]) for x in PL if x["tape"] and x["split"] == "training" and x["H"]])
    for refk in ("ref", "dense"):
        fld = [x for x in PL if x["group"] in ("crop", "weed") and not x["excl"] and x["V"] and x[refk]]
        kv = _kfit([(x["V"], x[refk]) for x in fld if x["split"] == "training"])
        ind = [x for x in PL if x["group"] == "indoor" and x["V"] and x[refk]]
        ki = _kfit([(x["V"], x[refk]) for x in ind if x["split"] == "training"]) if ind else None
        for x in fld:
            x[f"Vc_{refk}"] = x["V"] * kv
        for x in ind:
            x[f"Vc_{refk}"] = x["V"] * ki
        out[f"k_field_{refk}"] = kv
    for split in ("testing", "training"):
        oo = [o for o in O if o["split"] == split]
        pp = [x for x in PL if x["split"] == split]
        s = {"obj_V": float(np.median([_ape(o["V"], o["tV"]) for o in oo if o["V"]])),
             "obj_H_raw": float(np.median([_ape(o["H"], o["tH"]) for o in oo if o["H"]])),
             "obj_H_cal": float(np.median([_ape(o["H"] * ko, o["tH"]) for o in oo if o["H"]]))}
        for g, k in (("crop", "crop"), ("weed", "weed"), ("indoor", "indoor")):
            for refk, lab in (("ref", "vertex"), ("dense", "dense")):
                v = [_ape(x[f"Vc_{refk}"], x[refk]) for x in pp if x["group"] == g and not x["excl"]
                     and f"Vc_{refk}" in x]
                s[f"{k}_V_{lab}"] = float(np.median(v)) if v else None
            if g != "indoor":
                hp = [x for x in pp if x["group"] == g and x["tape"] and x["H"]]
                s[f"{k}_H_raw"] = float(np.median([_ape(x["H"], x["tape"]) for x in hp])) if hp else None
                s[f"{k}_H_cal"] = float(np.median([_ape(x["H"] * kh, x["tape"]) for x in hp])) if hp else None
        out[split] = s
    tr = out["training"]
    out["train_rule_vertex"] = float(np.mean([tr["obj_V"], tr["crop_V_vertex"], tr["weed_V_vertex"],
                                              tr["obj_H_cal"], tr["crop_H_cal"], tr["weed_H_cal"]]))
    out["train_rule_dense"] = float(np.mean([tr["obj_V"], tr["crop_V_dense"], tr["weed_V_dense"],
                                             tr["obj_H_cal"], tr["crop_H_cal"], tr["weed_H_cal"]]))
    out["k_obj_H"], out["k_plant_H"] = ko, kh
    return out


def show(name, s):
    te, tr = s["testing"], s["training"]
    f = lambda v: "   -  " if v is None else f"{v:6.1f}"
    print(f"{name:34s} TEST obj V{f(te['obj_V'])} H{f(te['obj_H_raw'])} | crop V vtx{f(te['crop_V_vertex'])} dns"
          f"{f(te['crop_V_dense'])} H{f(te['crop_H_cal'])} | weed V vtx{f(te['weed_V_vertex'])} dns{f(te['weed_V_dense'])}"
          f" | rule vtx {s['train_rule_vertex']:.1f} dns {s['train_rule_dense']:.1f}")


if __name__ == "__main__":
    rows = geometry()
    ref = {r["id"]: r for r in json.load(open(NP / "geometry_mogek.json"))}
    bad = [(r["id"], r["N9_vol_L"], ref[r["id"]]["N9_vol_L"]) for r in rows
           if abs(r["N9_vol_L"] - ref[r["id"]]["N9_vol_L"]) > 1e-3 * max(1, ref[r["id"]]["N9_vol_L"])]
    print("reproduction mismatches:", bad[:5], len(bad))
    show("P8 (reproduced)", score(rows))
