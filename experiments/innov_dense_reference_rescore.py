#!/usr/bin/env python3
"""Re-score the eight paper pipelines against the vertex reference (as published) and the dense-surface reference
(innov_reference_sampling.py: same plant, same rules, mesh triangles sampled every ~2 mm). Paper protocol: raw litres
x one constant per stratum (field = non-excluded crops + weeds; indoor), fitted on TRAINING as exp(mean ln(ref/raw));
MdAPE on TESTING per group. The vertex run must reproduce the paper (asserted for P8 against paper_p8_data).
Writes results/appl/innov/dense_reference_rescore.json
"""
import json, math
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results/appl"
D = json.load(open(A / "paper_0926_data.json"))["plants"]
P8 = {p["subject_id"]: p for p in json.load(open(A / "paper_p8_data.json"))["plants"]}
RS = {r["subject_id"]: r for r in json.load(open(A / "innov/reference_sampling.json"))}
PIDS = ["P2", "P18", "P20", "P21", "P22", "P23", "P25", "P8"]          # paper P1..P8
LAB = dict(zip(PIDS, [f"P{i}" for i in range(1, 9)]))


def raw(p, pid):
    return P8.get(p["subject_id"], {}).get("V_raw_L") if pid == "P8" else p.get(f"{pid}_raw_L")


def score(refkey):
    out = {}
    for pid in PIDS:
        res = {}
        for stratum, groups in (("field", ("crop", "weed")), ("indoor", ("indoor",))):
            rows = [p for p in D if p["group"] in groups and not p["excluded"] and raw(p, pid) and p["subject_id"] in RS]
            ref = lambda p: p["lidar_V_L"] if refkey == "vertex" else RS[p["subject_id"]]["dense_L"]
            tr = [p for p in rows if p["split"] == "training"]
            if not tr:
                continue
            k = math.exp(np.mean([math.log(ref(p) / raw(p, pid)) for p in tr]))
            for g in groups:
                te = [p for p in rows if p["group"] == g and p["split"] == "testing"]
                ape = [abs(100 * (k * raw(p, pid) - ref(p)) / ref(p)) for p in te]
                spe = [100 * (k * raw(p, pid) - ref(p)) / ref(p) for p in te]
                allp = [p for p in rows if p["group"] == g]
                res[g] = {"n_test": len(te), "MdAPE": float(np.median(ape)) if ape else None,
                          "median_signed": float(np.median(spe)) if spe else None,
                          # all targets of the group, same training constant (more targets, less noise)
                          "MdAPE_all": float(np.median([abs(100 * (k * raw(p, pid) - ref(p)) / ref(p)) for p in allp])),
                          "median_signed_all": float(np.median([100 * (k * raw(p, pid) - ref(p)) / ref(p) for p in allp]))}
            res[f"k_{stratum}"] = k
        out[pid] = res
    return out


def main():
    S = {"vertex": score("vertex"), "dense": score("dense")}
    # reproduction check against the published P8 numbers
    p8 = json.load(open(A / "paper_p8_data.json"))["summary"]["testing"]["volume"]
    for g, gg in (("crop", "crops"), ("weed", "weeds")):
        assert abs(S["vertex"]["P8"][g]["MdAPE"] - p8[gg]) < 0.15, (g, S["vertex"]["P8"][g]["MdAPE"], p8[gg])
    json.dump(S, open(A / "innov/dense_reference_rescore.json", "w"), indent=1)
    print(f"{'':4s} {'testing MdAPE crop / weed / indoor':>40s}   {'median signed, ALL field: crop / weed':>40s}")
    for pid in PIDS:
        line = LAB[pid] + f" ({pid})"
        for ref in ("vertex", "dense"):
            r = S[ref][pid]
            m = lambda g, k: f"{r[g][k]:6.1f}" if g in r and r[g][k] is not None else "   -  "
            line += f" | {ref[:5]} {m('crop','MdAPE')} {m('weed','MdAPE')} {m('indoor','MdAPE')}  signed {m('crop','median_signed_all')} {m('weed','median_signed_all')}"
        print(line)


if __name__ == "__main__":
    main()
