#!/usr/bin/env python3
"""Does the pre-registered failure survive a change of reference quantity?

THE ARGUMENT. H1 was tested as: Spearman(image volume, LiDAR height-field
volume) >= 0.80. It scored 0.325 and failed. But that test has TWO free choices
baked into it, and only one of them was ever pre-registered:

  the METHOD  -- pre-registered, frozen, and correctly held fixed.
  the REFERENCE QUANTITY -- chosen on 2026-08-10 with no comparison at all, and
     since shown (2026-08-26) to have a footprint channel that barely varies
     with real plant extent.

If the image method scores far better against a different definition of "plant
volume" computed from the SAME meshes, then H1 was partly a statement about the
reference, not about the method. If it scores the same against all of them, the
negative result is robust and that is worth stating with evidence rather than
assuming it.

This is EXPLORATORY. The confirmatory test is finished and it failed; nothing
here reopens it. Pooling S2/S4/S5 buys precision for method comparison only --
PREREGISTRATION §3.1 requires never-previously-photographed subjects, and S2/S4
are neither.

Writes results/dataset/reference_choice.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

REFS = ["heightfield_L", "shell_voxel_L", "closed_voxel_L", "convex_hull_L",
        "hull_of_parts_L", "alpha_003_L", "alpha_005_L", "alpha_010_L",
        "alpha_020_L"]
RNICE = {"heightfield_L": "height field (frozen ref)", "shell_voxel_L": "shell voxels",
         "closed_voxel_L": "closed voxels", "convex_hull_L": "convex hull",
         "hull_of_parts_L": "hull of parts", "alpha_003_L": "alpha 3 cm",
         "alpha_005_L": "alpha 5 cm", "alpha_010_L": "alpha 10 cm",
         "alpha_020_L": "alpha 20 cm"}
PREDS = ["vol_hsv_support_L", "vol_hsv_median_L",
         "vol_support_contrast_support_L", "vol_support_contrast_median_L",
         "area_hsv_cm2"]
PNICE = {"vol_hsv_support_L": "volume · hsv · support anchor",
         "vol_hsv_median_L": "volume · hsv · median anchor",
         "vol_support_contrast_support_L": "volume · support_contrast · support",
         "vol_support_contrast_median_L": "volume · support_contrast · median",
         "area_hsv_cm2": "AREA only (depth-free comparator)"}
E2 = {"plant 5", "weed 3", "weed 5"}   # pre-registered §3.3 E2 exclusions, S5


def boot(x, y, n=1200, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    # vectorised: rank once, resample ranks, Pearson on ranks == Spearman
    idx = rng.integers(0, len(x), (n, len(x)))
    xs, ys = x[idx], y[idx]
    xr = np.argsort(np.argsort(xs, axis=1), axis=1).astype(float)
    yr = np.argsort(np.argsort(ys, axis=1), axis=1).astype(float)
    xr -= xr.mean(1, keepdims=True)
    yr -= yr.mean(1, keepdims=True)
    den = np.sqrt((xr ** 2).sum(1) * (yr ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (xr * yr).sum(1) / den
    s = s[np.isfinite(s)]
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else (np.nan, np.nan)


def score(rows, pred, ref):
    p = [(r[pred], r[ref]) for r in rows
         if r.get(pred) is not None and r.get(ref) is not None]
    if len(p) < 5:
        return None
    a = [x[0] for x in p]
    b = [x[1] for x in p]
    rho = stats.spearmanr(a, b)
    lo, hi = boot(a, b)
    return {"n": len(p), "rho": float(rho.statistic), "p": float(rho.pvalue),
            "ci": [lo, hi], "width": hi - lo}


def main() -> None:
    img = {r["subject_id"]: r for r in json.load(open("results/dataset/image_volumes_all.json"))}
    ops = {r["subject_id"]: r for r in json.load(open("results/dataset/volume_operators.json"))}
    rows = []
    for sid, a in img.items():
        if sid not in ops:
            continue
        rows.append({**a, **{k: v for k, v in ops[sid].items() if k in REFS}})

    strata = {
        "POOLED all sessions": rows,
        "S5 field 2026-08-22/23": [r for r in rows if r["session"] == "S5"],
        "S5 minus E2 exclusions (the confirmatory set)":
            [r for r in rows if r["session"] == "S5" and r["label"].lower() not in E2],
        "S4 field 2026-08-15": [r for r in rows if r["session"] == "S4"],
        "S2 indoor": [r for r in rows if r["session"] == "S2"],
        "field only (S4+S5)": [r for r in rows if r["environment"] == "field"],
        "crops only": [r for r in rows if r["subject_class"] == "crop"],
        "weeds only": [r for r in rows if r["subject_class"] == "weed"],
    }

    L, res = [], {}
    P = L.append
    P("# Does the reference quantity change the verdict?\n")
    P("Exploratory. `experiments/reference_choice_study.py`. Image volumes from")
    P("`image_volumes_all.json` (one code path, 1920 px, per-subject camera height);")
    P("references from `volume_operators.json` (one isolation, nine operators).\n")
    P(f"**{len(rows)} subjects joined.** The pre-registered pairing — "
      "*volume · hsv · support anchor* scored against the *height field* — is the")
    P("top-left cell of every matrix below.\n")

    for name, rs in strata.items():
        if len(rs) < 5:
            continue
        P(f"\n## {name}  (n = {len(rs)})\n")
        P("| predictor | " + " | ".join(RNICE[r].replace(" (frozen ref)", "")
                                        for r in REFS) + " |")
        P("|---|" + "---|" * len(REFS))
        block = {}
        for pd in PREDS:
            cells, prow = [], {}
            for rf in REFS:
                s = score(rs, pd, rf)
                if s is None:
                    cells.append("—")
                    continue
                prow[RNICE[rf]] = s
                star = "**" if s["p"] < 0.05 else ""
                cells.append(f"{star}{s['rho']:.2f}{star}")
            block[PNICE[pd]] = prow
            P(f"| {PNICE[pd]} | " + " | ".join(cells) + " |")
        res[name] = {"n": len(rs), "scores": block}
        # best cell
        best = None
        for pd, pr in block.items():
            for rf, s in pr.items():
                if best is None or s["rho"] > best[2]["rho"]:
                    best = (pd, rf, s)
        froz = block.get(PNICE["vol_hsv_support_L"], {}).get(RNICE["heightfield_L"])
        if froz:
            P("")
            P(f"Pre-registered cell: ρ = **{froz['rho']:.3f}** "
              f"(p = {froz['p']:.3f}, 95% CI [{froz['ci'][0]:.2f}, {froz['ci'][1]:.2f}], "
              f"width {froz['width']:.2f}).")
        if best:
            P(f"Best cell: *{best[0]}* vs *{best[1]}* → ρ = **{best[2]['rho']:.3f}** "
              f"(95% CI [{best[2]['ci'][0]:.2f}, {best[2]['ci'][1]:.2f}]).")
            if froz:
                res[name]["gain_over_preregistered"] = best[2]["rho"] - froz["rho"]
                P(f"Gain from changing the reference and the pipeline: "
                  f"**{best[2]['rho']-froz['rho']:+.3f}**, against a CI width of "
                  f"{froz['width']:.2f} — "
                  + ("**smaller than the noise**, so it is not a real improvement."
                     if (best[2]['rho']-froz['rho']) < froz['width'] / 2
                     else "comparable to the noise; treat with care."))

    # ---- precision: what did pooling actually buy? -------------------
    P("\n\n## What pooling bought\n")
    P("| set | n | CI width, pre-registered cell |")
    P("|---|---|---|")
    for name in ("S5 minus E2 exclusions (the confirmatory set)",
                 "S5 field 2026-08-22/23", "field only (S4+S5)", "POOLED all sessions"):
        if name not in res:
            continue
        c = res[name]["scores"].get(PNICE["vol_hsv_support_L"], {}).get(RNICE["heightfield_L"])
        if c:
            P(f"| {name} | {c['n']} | {c['width']:.2f} |")
    P("")
    P("A narrower interval at larger n with the point estimate staying low is the")
    P("strongest possible form of a negative result: the effect is not merely")
    P("unproven, it is bounded away from the pre-registered bar.")

    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    json.dump(res, open("results/dataset/reference_choice.json", "w"), indent=1)
    open("results/dataset/reference_choice.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
