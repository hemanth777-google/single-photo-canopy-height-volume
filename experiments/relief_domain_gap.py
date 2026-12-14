#!/usr/bin/env python3
"""Domain-gap check for the scan-supervised relief refiner (2026-10-23).

Question: does MoGe-2 under-read plant relief by the same factor on the LiDAR scan video frames (where the refiner
was trained) as on the still photos (where it is applied)? Common truth = tape height (crops, weeds).
Per subject:
  scan  p95 of network height h_n (scaled to the true camera height) and of true height h_t, over plant pixels
  photo P8 p95 height (geometry_mogek.json, nominal 1.0 m camera height)
Gains: tape / network p95. If the scan and photo gains differ systematically, the refiner learned the wrong map.
Writes results/appl/newpipe/relief_domain_gap.json
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
NP = ROOT / "results/appl/newpipe"
z = np.load(NP / "scan_relief_pairs.npz")
PAPER = json.load(open(ROOT / "results/appl/paper_0926_data.json"))
PLA = {p["subject_id"]: p for p in PAPER["plants"]}
GEO = {r["name"]: r for r in json.load(open(NP / "geometry_mogek.json")) if r["kind"] == "plant"}
sys.path.insert(0, str(ROOT / "experiments"))
from relief_refiner import BAD
rows = []
for s in sorted(set(z["sid"].tolist())):
    k = z["sid"] == s
    fr = z["frame"][k]
    per = []
    for f in np.unique(fr):
        kk = np.nonzero(k)[0][fr == f]
        per.append((np.percentile(z["h_n"][kk], 95), np.percentile(z["h_t"][kk], 95), float(z["H_t"][kk][0]),
                    np.median(z["rho_n"][kk] - 1), np.median(z["rho_t"][kk] - 1)))
    per = np.array(per)
    p = PLA.get(s, {}); g = GEO.get(s, {})
    rows.append({"sid": s, "bad": s in BAD, "group": p.get("group"), "split": p.get("split"),
                 "tape_cm": p.get("tape_h_cm"), "scan_H_m": float(np.median(per[:, 2])),
                 "scan_net_p95_cm": 100 * float(np.median(per[:, 0])), "scan_true_p95_cm": 100 * float(np.median(per[:, 1])),
                 "scan_relief_gain": float(np.median(per[:, 4] / np.maximum(per[:, 3], 1e-3))),
                 "photo_p95_cm": g.get("N9_H_p95_cm")})
ok = [r for r in rows if not r["bad"] and r["tape_cm"] and r["photo_p95_cm"] and r["group"] in ("crop", "weed")]
gs = np.array([r["tape_cm"] / r["scan_net_p95_cm"] for r in ok])
gp = np.array([r["tape_cm"] / r["photo_p95_cm"] for r in ok])
gt = np.array([r["tape_cm"] / r["scan_true_p95_cm"] for r in ok])
out = {"n": len(ok), "median_gain_scan_net": float(np.median(gs)), "median_gain_photo": float(np.median(gp)),
       "median_tape_over_scan_true": float(np.median(gt)),
       "spearman_scan_vs_photo_gain": float(stats.spearmanr(gs, gp)[0]),
       "wilcoxon_p_log_gain_scan_vs_photo": float(stats.wilcoxon(np.log(gs), np.log(gp))[1]),
       "rows": rows}
json.dump(out, open(NP / "relief_domain_gap.json", "w"), indent=1)
print(f"{'sid':8s} grp  split  tape  scanH  scanNet scanTrue photo  g_scan g_photo")
for r in ok:
    print(f"{r['sid']:8s} {r['group'][:4]} {r['split'][:5]} {r['tape_cm']:5.1f} {r['scan_H_m']:5.2f} {r['scan_net_p95_cm']:7.1f} "
          f"{r['scan_true_p95_cm']:7.1f} {r['photo_p95_cm']:6.1f} {r['tape_cm']/r['scan_net_p95_cm']:6.2f} {r['tape_cm']/r['photo_p95_cm']:6.2f}")
print({k: v for k, v in out.items() if k != "rows"})
