#!/usr/bin/env python3
"""Score every benchmark stack under ONE protocol, with honest uncertainty.

PROTOCOL, fixed before looking at any result and applied identically to all:

  reference     the LiDAR height-field volume, the pre-registered primary
                reference (`heightfield_L` from volume_operators.json).

  calibration   every geometric stack produces volume in its own units, so a
                single scale factor k = geomean(ref/raw) is fitted LEAVE-ONE-OUT
                within environment and applied to the held-out plant. No plant
                contributes to its own prediction. This is the same rule the
                2026-08-29 per-plant table used, so the numbers are comparable
                to it.

  learned       the DINOv2 stacks are fitted leave-one-out too, but they fit
                ~770 parameters where a geometric stack fits ONE. That is not a
                fair fight and the table reports `free_params` for exactly this
                reason. A learned stack that only ties the area baseline while
                fitting 770x the parameters has lost, not tied.

  primary       FIELD-ONLY. Indoor board scenes were shown on 2026-08-29 to be
                unable to discriminate anything (every method scores 1.000 on
                n=5) and to sit on a calibration 5.3x away from field, so
                pooling them inflates rho. Field-only is the number that
                describes a robot.

  uncertainty   Spearman rho with a 2000-sample bootstrap percentile CI over
                subjects. With n = 32 these CIs are wide, and the point of
                printing them is to stop anyone reading a ranking off the point
                estimates. Distinguishability is tested properly with Steiger's
                test for dependent correlations (same implementation as
                newdata_precision.py) and a paired Wilcoxon on per-plant
                |log fold error|.

  exclusions    the three pre-registered E2 subjects (plant 5, weed 3, weed 5 of
                S5) are failed RECONSTRUCTIONS on the reference side, not
                pipeline errors. Primary excludes them; every table is also
                produced including them so the choice is visible.

Writes results/benchmark/metrics.{json,md}.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr, wilcoxon

OUT = Path("results/benchmark")
REF = "ref_heightfield_L"
INCUMBENT = "M3D-HSV-SUP"
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}
BOOT = 2000
RNG = np.random.default_rng(20260831)

# free parameters fitted per stack, for the capacity column
FREE_PARAMS = {"learned": 770, "default": 1}


# ---------------------------------------------------------------------------
def steiger(r12, r13, r23, n):
    """H0: rho12 == rho13, where both correlations share variable 1."""
    if not all(np.isfinite([r12, r13, r23])) or n < 6:
        return float("nan")
    rm = (r12 + r13) / 2
    if abs(rm) >= 1 or abs(r23) >= 1:
        return float("nan")
    f = (1 - r23) / (2 * (1 - rm ** 2))
    h = (1 - f * rm ** 2) / (1 - rm ** 2)
    z = abs(np.arctanh(np.clip(r12, -.999, .999)) - np.arctanh(np.clip(r13, -.999, .999)))
    denom = 2 * (1 - r23) * h
    if denom <= 0:
        return float("nan")
    return float(2 * (1 - norm.cdf(z * math.sqrt(max(n - 3, 1) / denom))))


def boot_rho(x, y, n_boot=BOOT):
    """Percentile bootstrap CI for Spearman rho, resampling subjects."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 5:
        return float("nan"), float("nan")
    out = []
    for _ in range(n_boot):
        i = RNG.integers(0, n, n)
        if len(np.unique(y[i])) < 3 or len(np.unique(x[i])) < 3:
            continue
        out.append(spearmanr(x[i], y[i]).correlation)
    out = np.array([o for o in out if np.isfinite(o)])
    if out.size < 50:
        return float("nan"), float("nan")
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def loo_scale(rows, key, ref=REF):
    """Leave-one-out geometric scale within environment -> calibrated prediction."""
    pred = {}
    for env in {r["environment"] for r in rows}:
        grp = [r for r in rows if r["environment"] == env
               and r.get(key) not in (None, 0) and r.get(ref)]
        for i, r in enumerate(grp):
            others = grp[:i] + grp[i + 1:]
            if not others:
                continue
            k = float(np.exp(np.mean([np.log(o[ref] / o[key]) for o in others])))
            pred[r["subject_id"]] = r[key] * k
    return pred


def fold_stats(pred, act):
    """Median fold error and hit rates. Fold error is symmetric by construction."""
    pred, act = np.asarray(pred, float), np.asarray(act, float)
    ok = np.isfinite(pred) & np.isfinite(act) & (pred > 0) & (act > 0)
    if ok.sum() < 3:
        return {}
    fe = np.maximum(pred[ok] / act[ok], act[ok] / pred[ok])
    return {"median_fold_err": round(float(np.median(fe)), 3),
            "within_1.5x": round(float((fe <= 1.5).mean()), 3),
            "within_2x": round(float((fe <= 2.0).mean()), 3),
            "n_scored": int(ok.sum())}


def log_abs_err(pred, act):
    p, a = np.asarray(pred, float), np.asarray(act, float)
    ok = np.isfinite(p) & np.isfinite(a) & (p > 0) & (a > 0)
    return np.abs(np.log(p[ok] / a[ok])), ok


# ---------------------------------------------------------------------------
def dino_predictions(rows, pooling):
    """LOO ridge on DINOv2 features -> predicted litres. Fitted in log space."""
    import feature_regress as fr
    keys, X, y, sids = [], [], [], []
    for r in rows:
        k = r.get("_dino_key")
        f = Path("results/feature_cache") / f"{k}_dinov2.npz"
        if not k or not f.exists() or not r.get(REF):
            continue
        z = np.load(f)
        if pooling not in z.files:
            continue
        X.append(z[pooling])
        y.append(np.log(r[REF]))
        sids.append(r["subject_id"])
    if len(y) < 8:
        return {}
    X = np.array(X, float)
    y = np.array(y, float)
    pred = fr.loo_predict(X, y)
    return {s: float(np.exp(p)) for s, p in zip(sids, pred)}


def dino_transfer(rows, pooling, tr_mask, te_mask):
    """Fit the ridge on TRAIN only and predict a DISJOINT TEST split.

    THIS IS THE TEST THAT MATTERS FOR THE LEARNED STACKS. Leave-one-out does not
    protect against context leakage, because every held-out plant still has its
    own session-mates in the training set, and the background of a session is a
    near-perfect session label. A DINOv2 CLS token that has learned "gravel in
    August means big plants" scores well under LOO while knowing nothing about
    plants. Splitting by session or by plant class removes that cue, so a stack
    that survives here has learned something transferable and one that collapses
    has not.
    """
    import feature_regress as fr
    X, y, sids, grp = [], [], [], []
    for r in rows:
        k = r.get("_dino_key")
        f = Path("results/feature_cache") / f"{k}_dinov2.npz"
        if not k or not f.exists() or not r.get(REF):
            continue
        z = np.load(f)
        if pooling not in z.files:
            continue
        X.append(z[pooling])
        y.append(np.log(r[REF]))
        sids.append(r["subject_id"])
        grp.append(r)
    if len(y) < 10:
        return None
    X, y = np.array(X, float), np.array(y, float)
    tr = np.array([bool(tr_mask(r)) for r in grp])
    te = np.array([bool(te_mask(r)) for r in grp])
    if tr.sum() < 6 or te.sum() < 5:
        return None
    pred_log, alpha = fr.split_predict(X, y, np.where(tr)[0], np.where(te)[0])
    pred = np.exp(pred_log)
    act = np.exp(y[te])
    st = fold_stats(pred, act)
    rho = spearmanr(pred, act)
    st.update(n_train=int(tr.sum()), n_test=int(te.sum()),
              spearman=round(float(rho.correlation), 4),
              p_value=round(float(rho.pvalue), 4),
              alpha=alpha)
    return st


def transfer_split(rows, key, pred_fn, tr_mask, te_mask):
    """Fit calibration on TRAIN only, apply to a disjoint TEST split."""
    tr = [r for r in rows if tr_mask(r) and r.get(key) and r.get(REF)]
    te = [r for r in rows if te_mask(r) and r.get(key) and r.get(REF)]
    if len(tr) < 4 or len(te) < 4:
        return None
    k = float(np.exp(np.mean([np.log(r[REF] / r[key]) for r in tr])))
    pred = np.array([r[key] * k for r in te], float)
    act = np.array([r[REF] for r in te], float)
    k_te = float(np.exp(np.mean([np.log(a / (p / k)) for p, a in zip(pred, act)])))
    st = fold_stats(pred, act)
    st.update(n_train=len(tr), n_test=len(te),
              scale_ratio=round(k / k_te, 3) if k_te else None)
    return st


# ---------------------------------------------------------------------------
def evaluate(rows, pipes, drop_e2=True, stratum="field"):
    sel = list(rows)
    if drop_e2:
        sel = [r for r in sel if (r["session"], r["label"].lower()) not in E2]
    if stratum == "field":
        sel = [r for r in sel if r["environment"] == "field"]
    elif stratum == "indoor":
        sel = [r for r in sel if r["environment"] != "field"]
    sel = [r for r in sel if r.get(REF)]

    preds = {}
    for p in pipes:
        pid, fam = p["id"], p["family"]
        if fam == "learned":
            pooling = "cls" if pid == "DINO-CLS" else "masked"
            preds[pid] = dino_predictions(sel, pooling)
        else:
            preds[pid] = loo_scale(sel, f"raw_{pid}")

    act_by = {r["subject_id"]: r[REF] for r in sel}
    results = []
    for p in pipes:
        pid = p["id"]
        pr = preds[pid]
        sids = [s for s in act_by if s in pr and np.isfinite(pr[s]) and pr[s] > 0]
        if len(sids) < 5:
            results.append({**p, "n": len(sids), "status": "insufficient"})
            continue
        pv = np.array([pr[s] for s in sids], float)
        av = np.array([act_by[s] for s in sids], float)
        rho = spearmanr(pv, av)
        lo, hi = boot_rho(pv, av)
        rec = {**p,
               "n": len(sids),
               "spearman": round(float(rho.correlation), 4),
               "p_value": round(float(rho.pvalue), 5),
               "ci_lo": round(lo, 4) if np.isfinite(lo) else None,
               "ci_hi": round(hi, 4) if np.isfinite(hi) else None,
               "free_params": FREE_PARAMS.get(p["family"], FREE_PARAMS["default"]),
               **fold_stats(pv, av)}
        rec["_pred"] = {s: float(v) for s, v in zip(sids, pv)}
        results.append(rec)

    # --- distinguishability against the incumbent ---------------------------
    base = next((r for r in results if r["id"] == INCUMBENT and "_pred" in r), None)
    if base:
        bp = base["_pred"]
        for r in results:
            if "_pred" not in r or r["id"] == INCUMBENT:
                continue
            common = sorted(set(bp) & set(r["_pred"]))
            if len(common) < 8:
                continue
            a = np.array([bp[s] for s in common], float)
            b = np.array([r["_pred"][s] for s in common], float)
            t = np.array([act_by[s] for s in common], float)
            r_at = spearmanr(a, t).correlation
            r_bt = spearmanr(b, t).correlation
            r_ab = spearmanr(a, b).correlation
            sp = steiger(r_at, r_bt, r_ab, len(common))
            r["steiger_p_vs_incumbent"] = round(sp, 4) if np.isfinite(sp) else None
            ea = np.abs(np.log(a / t))
            eb = np.abs(np.log(b / t))
            try:
                w = wilcoxon(ea, eb)
                r["wilcoxon_p_vs_incumbent"] = round(float(w.pvalue), 4)
                r["median_logerr_delta"] = round(float(np.median(eb) - np.median(ea)), 4)
            except Exception:
                pass

    for r in results:
        r.pop("_pred", None)
    return results, len(sel)


def main() -> None:
    rows = json.load(open(OUT / "track1_raw.json"))
    pipes = json.load(open(OUT / "pipelines.json"))

    report = {"n_subjects_loaded": len(rows), "strata": {}, "transfer": {}}
    for stratum in ("field", "indoor", "all"):
        for drop in (True, False):
            res, n = evaluate(rows, pipes, drop_e2=drop, stratum=stratum)
            report["strata"][f"{stratum}_{'noE2' if drop else 'withE2'}"] = {
                "n_subjects": n, "results": res}

    # --- transfer splits, geometric stacks only (one fitted parameter) -------
    field = [r for r in rows if r["environment"] == "field" and r.get(REF)
             and (r["session"], r["label"].lower()) not in E2]
    SPLITS = [
        ("crop_to_weed", lambda r: r["subject_class"] == "crop",
         lambda r: r["subject_class"] == "weed"),
        ("weed_to_crop", lambda r: r["subject_class"] == "weed",
         lambda r: r["subject_class"] == "crop"),
        ("S4_to_S5", lambda r: r["session"] == "S4",
         lambda r: r["session"] == "S5"),
        ("S5_to_S4", lambda r: r["session"] == "S5",
         lambda r: r["session"] == "S4"),
    ]
    for p in pipes:
        if p["family"] == "learned":
            pooling = "cls" if p["id"] == "DINO-CLS" else "masked"
            d = {}
            for name, tr, te in SPLITS:
                got = dino_transfer(field, pooling, tr, te)
                if got:
                    d[name] = got
            if d:
                report["transfer"][p["id"]] = d
            continue
        key = f"raw_{p['id']}"
        d = {}
        for name, tr, te in [
            ("crop_to_weed", lambda r: r["subject_class"] == "crop",
             lambda r: r["subject_class"] == "weed"),
            ("weed_to_crop", lambda r: r["subject_class"] == "weed",
             lambda r: r["subject_class"] == "crop"),
            ("S4_to_S5", lambda r: r["session"] == "S4",
             lambda r: r["session"] == "S5"),
            ("S5_to_S4", lambda r: r["session"] == "S5",
             lambda r: r["session"] == "S4"),
        ]:
            got = transfer_split(field, key, None, tr, te)
            if got:
                d[name] = got
        if d:
            report["transfer"][p["id"]] = d

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(OUT / "metrics.json", "w"), indent=1)

    # ---------------------------- markdown ----------------------------------
    L = []
    P = L.append
    P("# Pipeline benchmark: seventeen stacks, one protocol\n")
    P(__doc__.split("Writes")[0].strip() + "\n")
    for stratum, title in [("field_noE2", "PRIMARY -- field only, E2 excluded"),
                           ("field_withE2", "field only, E2 included"),
                           ("all_noE2", "pooled (field + indoor), E2 excluded"),
                           ("indoor_noE2", "indoor board only")]:
        blk = report["strata"].get(stratum)
        if not blk:
            continue
        P(f"\n## {title}  (n = {blk['n_subjects']} subjects)\n")
        P("| stack | family | seg | geometry | anchor | n | rho | 95% CI | "
          "fold err | <2x | par | Steiger p | Wilcoxon p |")
        P("|---|---|---|---|---|--:|--:|:--:|--:|--:|--:|--:|--:|")
        for r in sorted(blk["results"],
                        key=lambda z: -(z.get("spearman") or -9)):
            if r.get("status") == "insufficient":
                P(f"| `{r['id']}` | {r['family']} | {r['segmenter']} | "
                  f"{r['geometry']} | {r['anchor']} | {r['n']} | "
                  "insufficient | | | | | | |")
                continue
            ci = (f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
                  if r.get("ci_lo") is not None else "n/a")
            P(f"| `{r['id']}` | {r['family']} | {r['segmenter']} | {r['geometry']} "
              f"| {r['anchor']} | {r['n']} | **{r['spearman']:+.3f}** | {ci} | "
              f"{r.get('median_fold_err','')} | {r.get('within_2x','')} | "
              f"{r.get('free_params','')} | "
              f"{r.get('steiger_p_vs_incumbent','--')} | "
              f"{r.get('wilcoxon_p_vs_incumbent','--')} |")

    P("\n## Out-of-sample transfer (fitted on TRAIN, applied to a DISJOINT TEST split)\n")
    P("For the learned stacks this is the test that matters: leave-one-out leaves a")
    P("held-out plant's own session-mates in the training set, and a session background")
    P("is a near-perfect session label, so LOO cannot detect context leakage. A split by")
    P("session or class removes that cue.\n")
    P("| stack | split | n train | n test | rho | fold err | <2x | scale ratio |")
    P("|---|---|--:|--:|--:|--:|--:|--:|")
    for pid, d in report["transfer"].items():
        for name, s in d.items():
            rho = s.get("spearman")
            P(f"| `{pid}` | {name} | {s.get('n_train')} | {s.get('n_test')} | "
              f"{('%+.3f' % rho) if rho is not None else '--'} | "
              f"{s.get('median_fold_err')} | {s.get('within_2x')} | "
              f"{s.get('scale_ratio', '--')} |")

    (OUT / "metrics.md").write_text("\n".join(L) + "\n")
    print(f"-> {OUT}/metrics.{{json,md}}")

    blk = report["strata"]["field_noE2"]["results"]
    ranked = sorted([r for r in blk if r.get("spearman") is not None],
                    key=lambda z: -z["spearman"])
    print(f"\nPRIMARY (field, no E2), top of {len(ranked)} stacks:")
    for r in ranked[:8]:
        print(f"  {r['id']:16s} {r['family']:12s} rho={r['spearman']:+.3f} "
              f"n={r['n']:3d} fold={r.get('median_fold_err')}")


if __name__ == "__main__":
    main()
