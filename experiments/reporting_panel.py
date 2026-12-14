#!/usr/bin/env python3
"""V3 + V4: report the three numbers that belong together, over every reference.

V4. Every headline the project has published is a leave-one-out CALIBRATED fold
error. error_budget.py showed that constant is absorbing a 2.03x absolute bias.
So each panel here prints, side by side:
    raw ratio       the uncalibrated geometric-mean pred/ref, i.e. the bias
    LOO fold        the number published today
    conformal 80/90 the honest interval a sprayer would act on

V3. The LiDAR reference operator was chosen by convention, not by evidence.
results/dataset/volume_operators.json holds nine of them. A conclusion that only
holds for the height field is a conclusion about one arbitrary choice, so every
panel is recomputed against all nine and the agreement is reported. The height
field stays PRIMARY because it is the pre-registered one; the rest are a
robustness check, not a menu to pick a winner from.

Writes results/appl/reporting_panel.{json,csv}
"""
from __future__ import annotations

import csv, json, math, os, sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

from conformal import loo_conformal                            # noqa: E402

REFS = ["heightfield_L", "shell_voxel_L", "closed_voxel_L", "convex_hull_L",
        "hull_of_parts_L", "alpha_003_L", "alpha_005_L", "alpha_010_L",
        "alpha_020_L"]
PRIMARY = "heightfield_L"


def panel(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    n = len(pred)
    e = []
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        k = math.exp(np.mean(np.log(ref[m] / pred[m])))
        e.append(math.log(k * pred[i] / ref[i]))
    e = np.asarray(e)
    conf = loo_conformal(pred, ref)
    return dict(n=n,
                raw_ratio=float(math.exp(np.mean(np.log(pred / ref)))),
                raw_fold=float(math.exp(np.median(np.abs(np.log(pred / ref))))),
                fold=float(math.exp(np.median(np.abs(e)))),
                within_2x=float(100 * np.mean(np.abs(e) < math.log(2))),
                rho=float(stats.spearmanr(pred, ref)[0]),
                band80=conf["levels"]["80%"]["width_factor_median"],
                cover80=conf["levels"]["80%"]["empirical_coverage_pct"],
                band90=conf["levels"]["90%"]["width_factor_median"],
                cover90=conf["levels"]["90%"]["empirical_coverage_pct"])


def main():
    raw = json.load(open(OUT / "paper_results_raw.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    F = [r for r in raw if r["env"] == "field" and not r["excl"]]

    PIPES = {"P18 M3D+ExGR": "V|metric3d|exgr", "P20 M3D+HSV": "V|metric3d|hsv",
             "P19 ZOE+ExGR": "V|zoedepth|exgr", "ZOE+HSV": "V|zoedepth|hsv"}

    rows, res = [], {}
    for pname, key in PIPES.items():
        res[pname] = {}
        for rk in REFS:
            pairs = [(r[key], ops[r["subject_id"]][rk]) for r in F
                     if r.get(key) and r["subject_id"] in ops
                     and (ops[r["subject_id"]].get(rk) or 0) > 0]
            if len(pairs) < 15:
                continue
            p = panel([a for a, _ in pairs], [b for _, b in pairs])
            res[pname][rk] = p
            rows.append(dict(pipeline=pname, reference=rk, **p))

    print("=== V4: the three numbers, PRIMARY reference (height field), field n=29 ===")
    print(f"{'pipeline':16s}{'rawratio':>9s}{'LOOfold':>9s}{'w2x':>6s}{'rho':>7s}"
          f"{'80% band':>10s}{'cov':>6s}{'90% band':>10s}{'cov':>6s}")
    for pname in PIPES:
        p = res[pname].get(PRIMARY)
        if not p:
            continue
        print(f"{pname:16s}{p['raw_ratio']:9.3f}{p['fold']:9.3f}{p['within_2x']:5.0f}%"
              f"{p['rho']:7.3f}{p['band80']:9.2f}x{p['cover80']:5.0f}%"
              f"{p['band90']:9.2f}x{p['cover90']:5.0f}%")
    print("\n  'band' is the multiplicative half-width: a 3.0x band on a 4 L estimate")
    print("  means the interval is 1.3 to 12 L. That is the honest statement today.")

    print(f"\n=== V3: does the ranking survive the choice of reference operator? ===")
    print(f"{'reference':18s}" + "".join(f"{p.split()[0]:>12s}" for p in PIPES))
    for rk in REFS:
        line = f"{rk:18s}"
        for pname in PIPES:
            p = res[pname].get(rk)
            line += f"{(f'{p[chr(39)+chr(39)]}' if False else f'{p['rho']:.3f}/{p['fold']:.2f}') if p else '-':>12s}"
        print(line)
    print("  cells are rho/fold")

    best_by_ref = {rk: max((pn for pn in PIPES if rk in res[pn]),
                           key=lambda pn: res[pn][rk]["rho"]) for rk in REFS
                   if any(rk in res[pn] for pn in PIPES)}
    from collections import Counter
    c = Counter(best_by_ref.values())
    print(f"\n  best pipeline by rho, counted over the 9 references: {dict(c)}")
    print(f"  -> the ranking is {'STABLE' if len(c) == 1 else 'NOT stable'} "
          f"across the choice of reference operator")

    json.dump({"panels": res, "best_by_reference": best_by_ref},
              open(OUT / "reporting_panel.json", "w"), indent=1)
    with open(OUT / "reporting_panel.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT/'reporting_panel.json'}")


if __name__ == "__main__":
    main()
