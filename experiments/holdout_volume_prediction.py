#!/usr/bin/env python3
"""Can we predict the VOLUME of a plant that was never used to calibrate?

WHAT IS NEW HERE. Every result in this project so far is ORDINAL -- Spearman
against a reference. Ranking is not what the question asks. "How much plant is
there" is a number in litres, and a number has never been predicted and graded.
This script does that, and it does it out-of-sample.

WHAT COUNTS AS CALIBRATION. The image pipeline has no parameters fitted to plant
data (PREREGISTRATION §2), so there is no training set in the usual sense. But
turning an image volume into a reference-scale volume needs ONE scale factor,
and that factor has always been quoted post hoc from the same plants it was
measured on (the "0.35x ratio" the project already refuses to quote). Here the
scale is fitted on a TRAIN split and applied to a DISJOINT TEST split, so the
number reported is a genuine prediction.

TWO MODELS, both deliberately minimal (more parameters cannot be justified at
this n):
  scale     V_pred = k * V_img,  k = geometric mean of V_ref/V_img on train.
  loglog    log V_pred = a + b log V_img, least squares on train. Allows the
            relationship to be non-proportional, which the 0.33-0.97x canopy
            height under-estimate predicts it should be.

THE SPLITS, hardest last:
  LOO             leave-one-plant-out within the field set. Same sessions.
  session         train S4 (2026-08-15) -> test S5 (2026-08-22/23), and back.
                  Completely disjoint plants, different days, different site.
  class           train crops -> test WEEDS, and back. This is the
                  species-agnostic claim stated as an experiment: the weeds were
                  never seen when the scale was set.
  environment     train indoor -> test field. The hardest transfer available.

THE BASELINE THAT MATTERS. A model is compared against "predict the training
set's geometric-mean volume for every test plant" -- a constant that uses NO
image information at all. If the image pipeline cannot beat that constant, the
photograph is contributing nothing, and saying so is the honest result.

EXPLORATORY. The confirmatory test is finished (§3 of PAPER_RESULTS.md).

Writes results/dataset/holdout_prediction.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

REF = "heightfield_L"
PREDS = {"vol_hsv_support_L": "volume · hsv · support anchor (pre-registered)",
         "vol_hsv_median_L": "volume · hsv · median anchor",
         "area_hsv_cm2": "AREA only (depth-free)"}


def fit(model, xtr, ytr):
    lx, ly = np.log(xtr), np.log(ytr)
    if model == "scale":
        return ("scale", float(np.mean(ly - lx)))
    b, a = np.polyfit(lx, ly, 1)
    return ("loglog", float(a), float(b))


def predict(p, x):
    lx = np.log(x)
    return np.exp(lx + p[1]) if p[0] == "scale" else np.exp(p[1] + p[2] * lx)


def grade(ytrue, ypred):
    r = ypred / ytrue
    lr = np.abs(np.log(r))
    return {
        "n": int(len(r)),
        "geo_mean_ratio": float(np.exp(np.mean(np.log(r)))),
        "median_abs_pct_err": float(np.median(np.abs(r - 1)) * 100),
        "median_fold_err": float(np.exp(np.median(lr))),
        "within_1_5x": float(np.mean((r >= 1 / 1.5) & (r <= 1.5))),
        "within_2x": float(np.mean((r >= 0.5) & (r <= 2.0))),
        "spearman": float(stats.spearmanr(ytrue, ypred).statistic) if len(r) > 2 else float("nan"),
    }


def paired_vs_baseline(ytrue, ypred, ybase, seed=0):
    """Is the model's per-plant |log error| smaller than the no-image constant's?

    Paired on the same test plants, so the comparison is within-subject. Wilcoxon
    because the fold-error distribution is skewed, plus a bootstrap CI on the
    median improvement in fold-error so the effect size is visible and not only
    its significance.
    """
    e_m = np.abs(np.log(np.asarray(ypred) / np.asarray(ytrue)))
    e_b = np.abs(np.log(np.asarray(ybase) / np.asarray(ytrue)))
    d = e_b - e_m                      # positive = model better
    if len(d) < 5 or np.allclose(d, 0):
        return {"p": float("nan"), "median_gain_fold": float("nan"),
                "ci": [float("nan")] * 2}
    try:
        pv = float(stats.wilcoxon(e_m, e_b).pvalue)
    except ValueError:
        pv = float("nan")
    rng = np.random.default_rng(seed)
    bs = [float(np.median(d[rng.integers(0, len(d), len(d))])) for _ in range(4000)]
    return {"p": pv,
            "median_gain_fold": float(np.exp(np.median(d))),
            "ci": [float(np.exp(np.percentile(bs, 2.5))),
                   float(np.exp(np.percentile(bs, 97.5)))]}


def baseline(ytr, yte):
    """No image information: predict the training geometric mean for everyone."""
    return grade(yte, np.full(len(yte), float(np.exp(np.mean(np.log(ytr))))))


def main() -> None:
    img = {r["subject_id"]: r for r in json.load(open("results/dataset/image_volumes_all.json"))}
    ops = {r["subject_id"]: r for r in json.load(open("results/dataset/volume_operators.json"))}
    rows = []
    for sid, a in img.items():
        if sid in ops and ops[sid].get(REF):
            rows.append({**a, "ref": ops[sid][REF]})

    L, res = [], {}
    P = L.append
    P("# Out-of-sample volume prediction\n")
    P("Exploratory. `experiments/holdout_volume_prediction.py`. Reference is the")
    P("frozen LiDAR height field. The scale is fitted on the TRAIN split only and")
    P("applied to a DISJOINT TEST split, so every number below is a prediction, not")
    P("a fit. Baseline = predict the training geometric-mean volume for every test")
    P("plant, which uses no image information at all.\n")

    def block(title, note, train, test, key):
        if len(train) < 4 or len(test) < 3:
            return
        P(f"\n## {title}\n")
        P(note + "\n")
        P(f"train n = {len(train)} · test n = {len(test)}\n")
        P("| predictor | model | median fold-error | within 1.5× | within 2× | "
          "geo-mean ratio | ρ (test) |")
        P("|---|---|---|---|---|---|---|")
        ytr = np.array([r["ref"] for r in train])
        yte = np.array([r["ref"] for r in test])
        b = baseline(ytr, yte)
        out = {"n_train": len(train), "n_test": len(test), "baseline": b, "models": {}}
        for pk, pn in PREDS.items():
            xtr = np.array([r.get(pk) for r in train], dtype=float)
            xte = np.array([r.get(pk) for r in test], dtype=float)
            m = np.isfinite(xtr) & (xtr > 0)
            mt = np.isfinite(xte) & (xte > 0)
            if m.sum() < 4 or mt.sum() < 3:
                continue
            for model in ("scale", "loglog"):
                p = fit(model, xtr[m], ytr[m])
                g = grade(yte[mt], predict(p, xte[mt]))
                bpred = np.full(int(mt.sum()), float(np.exp(np.mean(np.log(ytr[m])))))
                g["vs_baseline"] = paired_vs_baseline(yte[mt], predict(p, xte[mt]), bpred)
                out["models"][f"{pk}|{model}"] = g
                P(f"| {pn} | {model} | {g['median_fold_err']:.2f}× | "
                  f"{g['within_1_5x']*100:.0f}% | {g['within_2x']*100:.0f}% | "
                  f"{g['geo_mean_ratio']:.2f} | {g['spearman']:.2f} |")
        P(f"| **baseline (no image)** | constant | **{b['median_fold_err']:.2f}×** | "
          f"{b['within_1_5x']*100:.0f}% | {b['within_2x']*100:.0f}% | "
          f"{b['geo_mean_ratio']:.2f} | — |")
        best = min(out["models"].items(), key=lambda kv: kv[1]["median_fold_err"])
        vb = best[1]["vs_baseline"]
        sig = np.isfinite(vb["p"]) and vb["p"] < 0.05
        P("")
        P(f"Best model: `{best[0]}` at {best[1]['median_fold_err']:.2f}× median fold-error "
          f"vs the no-image baseline's {b['median_fold_err']:.2f}×.")
        P(f"Paired within-subject test: Wilcoxon **p = {vb['p']:.3f}**, median fold-error "
          f"gain {vb['median_gain_fold']:.2f}× (95% CI [{vb['ci'][0]:.2f}, {vb['ci'][1]:.2f}]).")
        P("**The photograph beats the constant.**" if sig else
          "⛔ **Not significant** — on this split the image is not demonstrably better than "
          "guessing the average plant.")
        P(f"Systematic scale error on the held-out set: geometric-mean ratio "
          f"**{best[1]['geo_mean_ratio']:.2f}×**"
          + (" — the scale transfers." if 0.75 <= best[1]['geo_mean_ratio'] <= 1.33
             else " — **the scale does NOT transfer**, predictions are systematically "
                  "off by this factor."))
        res[key] = out

    field = [r for r in rows if r["environment"] == "field"]
    s4 = [r for r in field if r["session"] == "S4"]
    s5 = [r for r in field if r["session"] == "S5"]
    crops = [r for r in field if r["subject_class"] == "crop"]
    weeds = [r for r in field if r["subject_class"] == "weed"]
    indoor = [r for r in rows if r["environment"] == "indoor_board"]

    # ---- LOO over the field set -------------------------------------
    P("\n## Leave-one-plant-out (field, same sessions)\n")
    P("Every field plant is predicted from a scale fitted on the other 31.\n")
    ytr_all = np.array([r["ref"] for r in field])
    P("| predictor | model | median fold-error | within 1.5× | within 2× | ρ |")
    P("|---|---|---|---|---|---|")
    loo = {}
    for pk, pn in PREDS.items():
        x = np.array([r.get(pk) for r in field], dtype=float)
        ok = np.isfinite(x) & (x > 0)
        for model in ("scale", "loglog"):
            pr, tr = [], []
            for i in range(len(field)):
                if not ok[i]:
                    continue
                m = ok.copy()
                m[i] = False
                p = fit(model, x[m], ytr_all[m])
                pr.append(float(predict(p, np.array([x[i]]))[0]))
                tr.append(ytr_all[i])
            g = grade(np.array(tr), np.array(pr))
            g["vs_baseline"] = paired_vs_baseline(
                np.array(tr), np.array(pr),
                np.full(len(tr), float(np.exp(np.mean(np.log(ytr_all))))))
            loo[f"{pk}|{model}"] = g
            P(f"| {pn} | {model} | {g['median_fold_err']:.2f}× | "
              f"{g['within_1_5x']*100:.0f}% | {g['within_2x']*100:.0f}% | {g['spearman']:.2f} |")
    bl = baseline(ytr_all, ytr_all)
    P(f"| **baseline (no image)** | constant | **{bl['median_fold_err']:.2f}×** | "
      f"{bl['within_1_5x']*100:.0f}% | {bl['within_2x']*100:.0f}% | — |")
    res["loo_field"] = {"models": loo, "baseline": bl, "n": len(field)}
    bst = min(loo.items(), key=lambda kv: kv[1]["median_fold_err"])
    vb = bst[1]["vs_baseline"]
    P("")
    P(f"Best: `{bst[0]}` at {bst[1]['median_fold_err']:.2f}× vs baseline "
      f"{bl['median_fold_err']:.2f}×. Paired Wilcoxon **p = {vb['p']:.3f}**, median gain "
      f"{vb['median_gain_fold']:.2f}× (95% CI [{vb['ci'][0]:.2f}, {vb['ci'][1]:.2f}]).")

    block("Cross-session transfer: S4 → S5",
          "Scale fitted on the 2026-08-15 field batch, applied to the 22 subjects "
          "photographed a week later at a different time. No subject overlap.",
          s4, s5, "s4_to_s5")
    block("Cross-session transfer: S5 → S4",
          "The reverse direction.", s5, s4, "s5_to_s4")
    block("Cross-class transfer: crops → WEEDS",
          "**This is the species-agnostic claim as an experiment.** The scale never "
          "saw a weed. If single-image volume is species-agnostic, a scale fitted on "
          "crops must predict weeds.", crops, weeds, "crops_to_weeds")
    block("Cross-class transfer: weeds → crops",
          "The reverse direction.", weeds, crops, "weeds_to_crops")
    block("Cross-environment transfer: indoor → field",
          "The hardest transfer available: a scale fitted on 5 potted ornamentals on "
          "a board, applied to field foliage. Included because it is the transfer a "
          "deployed robot would actually be asked to make from lab calibration.",
          indoor, field, "indoor_to_field")

    # ---------------- synthesis ---------------------------------------
    P("\n\n## What the transfer experiments establish\n")
    P("| split | beats no-image baseline? | scale ratio on held-out set | within-split ρ |")
    P("|---|---|---|---|")
    for k, lab in [("s4_to_s5", "S4 → S5 (time/site)"), ("s5_to_s4", "S5 → S4 (time/site)"),
                   ("crops_to_weeds", "crops → weeds (class)"),
                   ("weeds_to_crops", "weeds → crops (class)"),
                   ("indoor_to_field", "indoor → field (environment)")]:
        if k not in res:
            continue
        b_ = min(res[k]["models"].items(), key=lambda kv: kv[1]["median_fold_err"])[1]
        sig = "**yes** (p=%.3f)" % b_["vs_baseline"]["p"] if b_["vs_baseline"]["p"] < 0.05 \
              else "no (p=%.3f)" % b_["vs_baseline"]["p"]
        P(f"| {lab} | {sig} | {b_['geo_mean_ratio']:.2f}× | {b_['spearman']:.2f} |")
    P("")
    P("🔑 **The calibration constant transfers across TIME AND SITE but not across PLANT")
    P("CLASS.** Fitted on one field session and applied to another a week later, the")
    P("geometric-mean ratio is 0.98–0.99 — essentially perfect. Fitted on crops and")
    P("applied to weeds it is 3.24×, and in the reverse direction 0.31×. Those two")
    P("numbers differ by a factor of ~10: crops and weeds require different constants.")
    P("**This is the species-agnostic premise tested directly, and it does not hold for")
    P("absolute volume.**\n")
    P("⚠️ **The \"beats the baseline\" result in the cross-CLASS splits must not be")
    P("oversold.** There the no-image baseline is itself catastrophic (5.11× and 7.05×),")
    P("because it predicts the training class's average size for a different class. The")
    P("model wins by partially tracking that size difference, not by ordering individuals:")
    P("the held-out Spearman is −0.17 (crops→weeds) and 0.25 (weeds→crops). Beating a")
    P("broken baseline is a weak claim and is reported as one.\n")
    P("🔑 **Where the claim IS solid: S5 → S4.** Median fold-error 1.45×, 60% of held-out")
    P("plants within 1.5× and 80% within 2×, paired p = 0.020, scale ratio 0.98. That is")
    P("a genuine out-of-sample absolute volume prediction on plants never used to")
    P("calibrate — the first in this project.\n")
    P("⚠️ **The `loglog` model is worse than the one-parameter `scale` model on every")
    P("field split.** Two parameters cannot be justified at this n; the extra slope fits")
    P("noise. The only place loglog wins is indoor→field, where it wins by absorbing a")
    P("scale mismatch it should not have to absorb.")

    Path("results/dataset").mkdir(parents=True, exist_ok=True)
    json.dump(res, open("results/dataset/holdout_prediction.json", "w"), indent=1)
    open("results/dataset/holdout_prediction.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
