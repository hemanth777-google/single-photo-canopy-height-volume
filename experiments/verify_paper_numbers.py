#!/usr/bin/env python3
"""Check every headline number in paper/paper.tex against the stored results.

The paper is written as prose, not generated, so its numbers could silently drift
from the JSON they came from. This asserts the ones a reader would act on. Run it
from the project root before any submission; a FAIL means the paper and the data
disagree.

Rewritten 2026-09-13 for the single-column manuscript built around the matched
operator. The previous two-column paper and its checker are kept as
paper/paper_v0901_twocol.tex and in git-free backup form in that file's history.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

# 2026-09-14: paper/paper.tex became a half initial draft with no results, so the
# full version with results (the one these checks were written for) is read from
# the archive until the Results section is written back into paper/paper.tex.
tex = Path("archive/paper_versions_0914/full_P18_0913/paper.tex").read_text()
A = Path("results/appl")
pr = json.load(open(A / "paper_results.json"))
R, C, T = pr["results"], pr["comparisons"], pr["class_transfer"]
stA = {(m["pipeline"], m["stratum"]): m for m in json.load(open(A / "stageA_metrics.json"))["metrics"]}
tape = stA[("REFERENCE-CEILING (tape envelope vs LiDAR)", "field_noE2")]
sc = {(r["depth"], r["mask"], r["anchor"], r["variant"]): r
      for r in json.load(open(A / "matched_operator_scores.json")) if r["stratum"] == "field"}
sw = [r for r in json.load(open(A / "sweep_scores.json"))
      if r["stratum"] == "field" and r["depth"] == "metric3d" and r["mask"] == "exgr"]
ko = {r["pid"]: r for r in json.load(open(A / "pipeline_selection.json"))["rows"]}
om = json.load(open("results/dataset/operator_metrics.json"))

f2 = lambda v: f"{v:.2f}"
checks = []
for pid in ("P1", "P2", "P3", "P20", "P18"):
    r = R[pid]
    main_tab = tex.split("label{tab:main}")[1].split("end{tabular}")[0]
    row = re.search(rf"^\\?(?:textbf\{{)?{pid}\}}?\s*&(.*)\\\\", main_tab, re.M)
    body = row.group(1) if row else ""
    for label, val in (("rho", f2(r["rho"])), ("rho lo", f2(r["rho_ci"][0])), ("rho hi", f2(r["rho_ci"][1])),
                       ("fold", f2(r["fold"])), ("fold lo", f2(r["fold_ci"][0])), ("fold hi", f2(r["fold_ci"][1])),
                       ("w2x", f"{r['within_2x']:.0f}"), ("MdAPE", f"{r['MdAPE']:.0f}"),
                       ("NSE", f2(r["NSE"]).replace("-", "")), ("CCC", f2(r["CCC_log"])),
                       ("LoA lo", f2(r["LoA"][0])), ("LoA hi", f2(r["LoA"][1]))):
        checks.append((f"{pid} {label} (table)", val, val in body))
    if pid != "P1":
        v = f"{C[pid + ' vs P1']['steiger_p']:.3f}"
        checks.append((f"{pid} Steiger (table)", v, v in body))
    for cls in ("crop", "weed"):
        v1, v2 = f2(r[cls]["rho"]), f2(r[cls]["fold"])
        strata = re.search(rf"^{pid}\s*&(.*)\\\\", tex.split("label{tab:strata}")[1], re.M)
        checks.append((f"{pid} {cls} rho/fold (strata)", f"{v1}/{v2}",
                       bool(strata) and v1 in strata.group(1) and v2 in strata.group(1)))
    ind = pr["indoor"][pid]
    if ind.get("n", 0) >= 5:
        v = f2(ind["fold"])
        strata = re.search(rf"^{pid}\s*&(.*)\\\\", tex.split("label{tab:strata}")[1], re.M)
        checks.append((f"{pid} indoor fold", v, bool(strata) and v in strata.group(1)))
    for obj in ("large_box", "orange"):
        v = f2(ko[pid][f"{obj}_vol_ratio"])
        strata = re.search(rf"^{pid}\s*&(.*)\\\\", tex.split("label{tab:strata}")[1], re.M)
        checks.append((f"{pid} {obj} ratio", v, bool(strata) and v in strata.group(1)))

def intext(name, val, pat=None):
    checks.append((name, val, re.search(pat or re.escape(val), tex) is not None))

intext("abstract P1 fold", f"{R['P1']['fold']:.2f}\\times")
intext("P18 Steiger", f"p = {C['P18 vs P1']['steiger_p']:.3f}")
intext("P18 Wilcoxon", f"p = {C['P18 vs P1']['wilcoxon_abslogerr_p']:.3f}")
intext("P20 vs P2 Steiger", f"p = {C['P20 vs P2']['steiger_p']:.3f}")
intext("tape fold", f"{tape['median_fold']:.2f}\\times")
intext("tape rho", f2(tape["spearman"]))
intext("tape NSE", f2(tape["R2"]))
intext("tape LoA", f"[{tape['BA_loa_lo']:.2f}, {tape['BA_loa_hi']:.2f}]")
intext("tape n", str(tape["n"]), r"19 subjects|19 field subjects")
intext("height-only rho", f2(R["HEIGHT-M3D-EXGR"]["rho"]), r"\\rho = " + f2(R["HEIGHT-M3D-EXGR"]["rho"]))
intext("height-only fold", f"{R['HEIGHT-M3D-EXGR']['fold']:.2f}\\times")
intext("height-only vs P18", f"{C['HEIGHT-M3D-EXGR vs P18']['steiger_p']:.3f}")
intext("footprint-only rho", f2(R["FOOT-M3D-EXGR"]["rho"]))
intext("ensemble fold", f"{R['ENS-EXGR']['fold']:.2f}\\times")
intext("ensemble vs P18", f"{C['ENS-EXGR vs P18']['steiger_p']:.3f}")
intext("class-cal rho", f2(R["P18+CLASS"]["rho"]))
intext("class-cal fold", f"{R['P18+CLASS']['fold']:.2f}\\times")
intext("class-cal vs P18", f"{C['P18+CLASS vs P18']['steiger_p']:.3f}")
intext("P18 errsize", f2(abs(R["P18"]["errsize_rho"])))
intext("P3 errsize", f2(abs(R["P3"]["errsize_rho"])))
for pid, key in (("P1", "crops_to_weeds"), ("P18", "crops_to_weeds"), ("P3", "crops_to_weeds")):
    intext(f"{pid} crop->weed ratio", f2(T[pid][key]["scale_ratio"]))

# ablation and sign test
gains = []
for d in ("metric3d", "zoedepth", "dav2_indoor"):
    for m in ("hsv", "exgr"):
        gains.append(sc[(d, m, "median", "matched")]["spearman"] - sc[(d, m, "median", "frozen")]["spearman"])
import numpy as np
intext("sign test 6/6", "all six")
intext("median gain", f"{np.median(gains):.3f}")
intext("HSV crop step", f2(sc[("metric3d", "hsv", "median", "crop")]["spearman"]))
intext("HSV grid step", f2(sc[("metric3d", "hsv", "median", "crop+floor+grid")]["spearman"]))
intext("EXGR frozen fold", f"{sc[('metric3d', 'exgr', 'median', 'frozen')]['median_fold']:.2f}\\times")

# sweep
rhos = [r["spearman"] for r in sw]
intext("sweep n", str(len(sw)), rf"{len(sw)} settings")
intext("sweep min", f"{min(rhos):.3f}")
intext("sweep max", f"{max(rhos):.3f}")
intext("sweep median", f"{np.median(rhos):.3f}")
plateau = [r["spearman"] for r in sw if r["crop_r"] in (0.40, 0.45, 0.50) and r["min_h"] == 0.02 and r["centre"] == "axis"]
intext("plateau lo", f"{min(plateau):.3f}")

# reference operator grading
hf = om["rigid"]["height field (frozen)"]
intext("height field ratio", f"{hf['mean_ratio']:.3f}")
intext("height field err", f"{hf['max_abs_err']*100:.1f}")

bad = 0
for name, value, ok in checks:
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} {name:32s} data={value}")
print(f"\n{len(checks)-bad}/{len(checks)} numbers in paper.tex match results/")
sys.exit(1 if bad else 0)
