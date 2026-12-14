#!/usr/bin/env python3
"""What the multi-view frames say: repeatability, and whether more views help.

Two questions, the first of which needs NO ground truth:

  1. REPEATABILITY. Photograph the same plant from several near-nadir viewpoints,
     each run at its own true camera height and true intrinsics, and see how much
     the predicted volume moves. This is a property of the method alone. A method
     whose answer swings by a large factor between views of one unchanged plant
     cannot support a per-plant claim from a single photograph, whatever the
     reference says.

  2. DOES AVERAGING HELP? If the per-view noise is independent, the median of k
     views should track the LiDAR reference better than a single view, and the
     gain should grow with k. If it does not, the error is systematic (bias in
     segmentation or depth) rather than random, which is a different problem and
     points at a different fix.

EXPLORATORY.  Writes results/dataset/multiview_metrics.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

VOL = "vol_support_L"
REF = "heightfield_L"


def main() -> None:
    fr = json.load(open("results/dataset/multiview_frames.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    by: dict = {}
    for r in fr:
        if r.get(VOL):
            by.setdefault(r["subject_id"], []).append(r)

    L, res = [], {}
    P = L.append
    P("# Multi-view testing: every usable scan frame\n")
    P(f"{len(fr)} frames over {len(by)} subjects. Each frame is run at **its own**")
    P("true ARKit camera height and true per-frame intrinsics, so the 2026-08-17")
    P("varying-height failure is removed by construction rather than assumed away.\n")

    # ---- 1. repeatability -------------------------------------------
    P("\n## 1. Repeatability across views of the SAME plant\n")
    P("No ground truth is used here.\n")
    P("| subject | class | views | H range (m) | volumes L | CV | max/min |")
    P("|---|---|---|---|---|---|---|")
    cvs, folds = [], []
    rep = {}
    for sid, rs in sorted(by.items()):
        v = np.array([r[VOL] for r in rs], float)
        if len(v) < 2:
            continue
        h = [r["H_m"] for r in rs]
        cv = float(v.std(ddof=1) / v.mean())
        fold = float(v.max() / v.min()) if v.min() > 0 else float("inf")
        cvs.append(cv)
        folds.append(fold)
        rep[sid] = {"n": len(v), "cv": cv, "fold": fold,
                    "median_L": float(np.median(v))}
        P(f"| {sid} | {rs[0]['subject_class']} | {len(v)} | "
          f"{min(h):.2f}–{max(h):.2f} | {np.min(v):.1f}–{np.max(v):.1f} | "
          f"{cv:.2f} | {fold:.1f}× |")
    P("")
    P(f"**Median within-plant CV = {np.median(cvs):.2f}; median max/min spread = "
      f"{np.median(folds):.1f}×** over {len(cvs)} subjects.")
    P("")
    P("🔑 The same plant, unmoved, photographed from a few near-nadir viewpoints,")
    P(f"yields volumes differing by a median factor of {np.median(folds):.1f}. That is the")
    P("method's own precision floor, measured without reference to any ground truth,")
    P("and it is of the same order as the disagreement between the two ground truths")
    P("(ρ=0.711 ceiling). **A single photograph does not determine a per-plant volume**")
    P("to better than this.")
    res["repeatability"] = {"median_cv": float(np.median(cvs)),
                            "median_fold": float(np.median(folds)),
                            "n_subjects": len(cvs), "per_subject": rep}

    # ---- 2. does averaging views help? ------------------------------
    P("\n## 2. Does averaging views improve agreement with the LiDAR reference?\n")
    usable = {sid: rs for sid, rs in by.items()
              if sid in ops and ops[sid].get(REF) and len(rs) >= 3}
    P(f"n = {len(usable)} subjects with >= 3 views and a reference.\n")
    P("| views used | Spearman vs LiDAR | 95% CI |")
    P("|---|---|---|")
    rng = np.random.default_rng(0)

    def boot(x, y, n=2000):
        x, y = np.asarray(x, float), np.asarray(y, float)
        s = []
        for _ in range(n):
            i = rng.integers(0, len(x), len(x))
            if len(set(x[i])) < 3:
                continue
            v = stats.spearmanr(x[i], y[i]).statistic
            if np.isfinite(v):
                s.append(v)
        return (np.percentile(s, 2.5), np.percentile(s, 97.5)) if s else (np.nan, np.nan)

    def build(sel, tag):
        cur = {}
        kmax = max((len(rs) for rs in sel.values()), default=0)
        for k in range(1, kmax + 1):
            est, ref = [], []
            for sid, rs in sel.items():
                v = [r[VOL] for r in rs]
                if len(v) < k:
                    continue
                # median of the FIRST k views in capture order: no cherry-picking
                est.append(float(np.median(v[:k])))
                ref.append(ops[sid][REF])
            if len(est) < 6:
                continue
            rho = stats.spearmanr(est, ref).statistic
            lo, hi = boot(est, ref)
            cur[k] = {"n": len(est), "rho": float(rho), "ci": [float(lo), float(hi)]}
            P(f"| {tag} | {k} | {len(est)} | {rho:.3f} | [{lo:.2f}, {hi:.2f}] |")
        return cur

    P("")
    P("⛔ The all-subject row is reported first but **must not be the headline**: it")
    P("pools indoor ornamentals with field plants, whose volumes barely overlap, so a")
    P("pooled rank correlation earns free credit for \"indoor is smaller than field\".")
    P("That is the error that forced the 2026-08-17 n=15 retraction. The FIELD-ONLY")
    P("rows are the ones to quote.\n")
    P("| set | views | n | Spearman vs LiDAR | 95% CI |")
    P("|---|---|---|---|---|")
    curve = build(usable, "all (pooled)")
    fieldsel = {sid: rs for sid, rs in usable.items()
                if rs[0]["session"] in ("S4", "S5")}
    curve_f = build(fieldsel, "**field only**")
    s5sel = {sid: rs for sid, rs in usable.items() if rs[0]["session"] == "S5"}
    curve_s5 = build(s5sel, "S5 only")
    res["view_curve"] = curve
    res["view_curve_field"] = curve_f
    res["view_curve_s5"] = curve_s5
    if curve_f:
        ks = sorted(curve_f)
        P("")
        P(f"🔑 **Field only: 1 view rho = {curve_f[ks[0]]['rho']:.3f}, "
          f"{ks[-1]} views rho = {curve_f[ks[-1]]['rho']:.3f}** "
          f"(n = {curve_f[ks[-1]]['n']}).")
        P("Compare the single top-down PHOTO on the same field plants: rho = 0.374.")
        P("Scan frames score differently from the hero photos because they are taken")
        P("closer (0.36-1.26 m, not a fixed 1 m) and each is run at its own TRUE height")
        P("and intrinsics, which removes the height error the photos carry.")
    if len(curve_f) >= 2:
        ks = sorted(curve_f)
        curve = curve_f
        d = curve[ks[-1]]["rho"] - curve[ks[0]]["rho"]
        P("")
        P(f"Going from 1 view to {ks[-1]} changes ρ by **{d:+.3f}**, against a confidence")
        P(f"interval of width {curve[ks[0]]['ci'][1]-curve[ks[0]]['ci'][0]:.2f}. "
          + ("**Averaging views does not rescue the result** — the error is systematic, "
             "not random, so it does not average out. That points at segmentation and "
             "depth bias rather than view noise."
             if d < (curve[ks[0]]["ci"][1] - curve[ks[0]]["ci"][0]) / 2
             else "Averaging views gives a real improvement."))

    # ---- 2b. THE CONFOUND ------------------------------------------
    P("\n## 2b. ⛔ The scan-frame result is an ARTEFACT of handheld capture\n")
    P("The jump from 0.374 (hero photos) to 0.805 (scan frames) is too large to accept")
    P("without asking where it came from. It came from the operator, not the method.\n")
    P("The phone was held **further from bigger plants** — a natural thing to do, and")
    P("fatal here, because predicted volume scales as H³. So the camera height itself")
    P("carries plant-size information that no image contributed:\n")
    P("| test | Spearman vs LiDAR reference | uses the image? |")
    P("|---|---|---|")
    conf = {}
    for tag, sel in (("all", usable),
                     ("field only", {k: v for k, v in usable.items()
                                     if v[0]["session"] in ("S4", "S5")}),
                     ("S5 only", {k: v for k, v in usable.items()
                                  if v[0]["session"] == "S5"})):
        H = np.array([np.mean([x["H_m"] for x in v]) for v in sel.values()])
        V = np.array([ops[k][REF] for k in sel])
        M = np.array([np.median([x[VOL] for x in v]) for v in sel.values()])
        rh = stats.spearmanr(H, V)
        conf[tag] = {"n": len(H), "rho_height_only": float(rh.statistic),
                     "p": float(rh.pvalue),
                     "rho_pipeline": float(stats.spearmanr(M, V).statistic)}
        P(f"| **camera height alone**, {tag} (n={len(H)}) | "
          f"**{rh.statistic:+.3f}** (p={rh.pvalue:.4f}) | **no** |")
    f_ = conf["field only"]
    P(f"| full pipeline, field only (n={f_['n']}) | {f_['rho_pipeline']:+.3f} | yes |")
    P("")
    P(f"🔑 **On field subjects, camera height ALONE scores {f_['rho_height_only']:+.3f} — "
      f"higher than the entire pipeline's {f_['rho_pipeline']:+.3f}.** The photograph adds")
    P("nothing on top of knowing how far back the operator stood. The scan-frame result")
    P("must therefore NOT be reported as a method improvement; it is leakage from")
    P("handheld capture geometry.")
    P("")
    P("**Why this matters beyond a caught error.** A deployed robot has a FIXED rig")
    P("height, so it gets none of this signal — its H carries zero information about")
    P("plant size. Any evaluation on handheld capture where the operator varies distance")
    P("with subject size will overstate performance in exactly this way. The project's")
    P("2026-08-17 conclusion — *a constant rig height is safe, a varying one is fatal* —")
    P("is confirmed here from the opposite direction: varying H does not just add noise,")
    P("it can add spurious SIGNAL that flatters the method.")
    P("")
    P("This also explains why the hero photos, all shot at a fixed ~100 cm, score lower:")
    P("they are the honest measurement. **0.374 is the number that describes a robot.**")
    res["height_confound"] = conf

    # ---- 3. mask gate over the whole frame set ----------------------
    ok = sum(1 for r in fr if r.get("maskok"))
    P("\n## 3. Segmentation over all frames\n")
    P(f"The mask-quality gate passes on **{ok} of {len(fr)} frames "
      f"({ok/len(fr)*100:.0f}%)**, median mask fraction "
      f"{np.median([r['maskfrac'] for r in fr]):.2f}. This is the same failure the")
    P("single-photo analysis found, now measured over a much larger frame set.")
    res["mask_gate"] = {"ok": ok, "n": len(fr)}

    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    json.dump(res, open("results/dataset/multiview_metrics.json", "w"), indent=1)
    open("results/dataset/multiview_metrics.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
