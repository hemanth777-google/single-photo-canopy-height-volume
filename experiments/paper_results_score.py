#!/usr/bin/env python3
"""Score the pipelines the paper carries, plus three ways to improve the numbers
from data already on disk. Same protocol as full_metrics_report.py: leave-one-out
geometric-mean scale calibration, field subjects minus the pre-registered E2
exclusions (n = 29), Steiger test against the pre-registered pipeline P1.

Candidates
  A. the five selected pipelines (P1, P2, P3, P20, P18) and P19 / P15 for context
  B. HEIGHT ONLY: the matched operator's mean canopy height, no footprint term
     (the 2026-09-12 lead; there it was run with the HSV mask only)
  C. CLASS-AWARE calibration: the leave-one-out constant is taken from subjects of
     the same class (crop or weed). A spot sprayer must classify a plant as crop
     or weed before it sprays, so the label is available at run time. Motivated by
     calibration_transfer.json, where the crop/weed constant ratio survived a
     size control in 11 of 12 pipelines.
  D. DEPTH ENSEMBLE: geometric mean of the Metric3D and ZoeDepth matched volumes.

Also: class-disjoint transfer of the geometric constant (fit on crops, test on
weeds and back), the test that sank the learned stack.

Writes results/appl/paper_results.json
"""
import csv, json, math, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "appl")
RNG = np.random.default_rng(20260913)
NBOOT = 4000
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


raw = {r["subject_id"]: r for r in json.load(open(os.path.join(OUT, "paper_results_raw.json")))}
t1 = {r["subject_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/benchmark/track1_raw.csv")))}

subjects = []
for sid, r in raw.items():
    t = t1.get(sid, {})
    s = dict(sid=sid, session=r["session"], label=r["label"], cls=r["cls"], env=r["env"],
             excl=bool(r["excl"]), ref=r["ref_L"], x={})
    for pid, col in (("P1", "raw_M3D-HSV-SUP"), ("P2", "raw_M3D-HSV-MED"),
                     ("P3", "raw_ZOE-HSV-SUP"), ("P15", "raw_ALLO-EXG")):
        s["x"][pid] = fnum(t.get(col))
    s["x"]["P18"] = fnum(r.get("V|metric3d|exgr"))
    s["x"]["P19"] = fnum(r.get("V|zoedepth|exgr"))
    s["x"]["P20"] = fnum(r.get("V|metric3d|hsv"))
    for d, dn in (("metric3d", "M3D"), ("zoedepth", "ZOE")):
        for m, mn in (("hsv", "HSV"), ("exgr", "EXGR")):
            s["x"][f"H-{dn}-{mn}"] = fnum(r.get(f"meanh_cm|{d}|{m}"))
            s["x"][f"F-{dn}-{mn}"] = fnum(r.get(f"foot_cm2|{d}|{m}"))
    a, b = s["x"]["P18"], s["x"]["P19"]
    s["x"]["ENS-EXGR"] = math.sqrt(a * b) if a and b else None
    subjects.append(s)

FIELD = [s for s in subjects if s["env"] == "field" and not s["excl"]]
INDOOR = [s for s in subjects if s["env"] != "field"]


def loo(members, key, by_class=False):
    ok = [s for s in members if s["x"].get(key)]
    out = {}
    for s in ok:
        pool = [t for t in ok if t is not s and (not by_class or t["cls"] == s["cls"])]
        if len(pool) < 3:
            continue
        k = math.exp(np.mean([math.log(t["ref"] / t["x"][key]) for t in pool]))
        out[s["sid"]] = k * s["x"][key]
    return out


def boot_ci(v, fn):
    v = np.asarray(v, float)
    idx = RNG.integers(0, len(v), size=(NBOOT, len(v)))
    b = np.array([fn(v[i]) for i in idx])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def steiger(r12, r13, r23, n):
    z1, z2 = np.arctanh(r12), np.arctanh(r13)
    rm2 = (r12 ** 2 + r13 ** 2) / 2
    f = min((1 - r23) / (2 * (1 - rm2)), 1.0)
    h = (1 - f * rm2) / (1 - rm2)
    z = (z1 - z2) * math.sqrt((n - 3) / (2 * (1 - r23) * h))
    return float(2 * (1 - stats.norm.cdf(abs(z))))


def panel(pred, members):
    byid = {s["sid"]: s for s in members}
    ids = sorted(pred)
    p = np.array([pred[i] for i in ids]); o = np.array([byid[i]["ref"] for i in ids])
    lr = np.log(p / o); ape = 100 * np.abs(p - o) / o
    rho, rp = stats.spearmanr(p, o)
    z, se = np.arctanh(rho), 1 / math.sqrt(len(o) - 3)
    m, sd = lr.mean(), lr.std(ddof=1)
    lp, lo = np.log(p), np.log(o)
    ccc = 2 * np.mean((lp - lp.mean()) * (lo - lo.mean())) / (lp.var() + lo.var() + (lp.mean() - lo.mean()) ** 2)
    out = dict(n=len(o), rho=float(rho), rho_p=float(rp),
               rho_ci=[float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
               fold=float(np.exp(np.median(np.abs(lr)))),
               fold_ci=boot_ci(np.abs(lr), lambda v: math.exp(np.median(v))),
               MdAPE=float(np.median(ape)),
               within_2x=float(100 * np.mean(np.abs(lr) < math.log(2))),
               within_2x_ci=boot_ci((np.abs(lr) < math.log(2)).astype(float), lambda v: 100 * v.mean()),
               NSE=float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)),
               CCC_log=float(ccc),
               LoA=[float(math.exp(m - 1.96 * sd)), float(math.exp(m + 1.96 * sd))],
               errsize_rho=float(stats.spearmanr(np.abs(lr), 0.5 * (lp + lo))[0]),
               errsize_p=float(stats.spearmanr(np.abs(lr), 0.5 * (lp + lo))[1]))
    out["_abslr"] = {i: float(abs(v)) for i, v in zip(ids, lr)}
    for c in ("crop", "weed"):
        sub = [i for i in ids if byid[i]["cls"] == c]
        pp = np.array([pred[i] for i in sub]); oo = np.array([byid[i]["ref"] for i in sub])
        out[c] = dict(n=len(sub), rho=float(stats.spearmanr(pp, oo)[0]),
                      fold=float(np.exp(np.median(np.abs(np.log(pp / oo))))),
                      within_2x=float(100 * np.mean(np.abs(np.log(pp / oo)) < math.log(2))))
    return out


def vs(pred_a, pred_b, members, a_panel, b_panel):
    """Steiger on rho and paired Wilcoxon on |log error|, a against b."""
    byid = {s["sid"]: s for s in members}
    sh = sorted(set(pred_a) & set(pred_b))
    a = np.array([pred_a[i] for i in sh]); b = np.array([pred_b[i] for i in sh])
    r = np.array([byid[i]["ref"] for i in sh])
    st = steiger(stats.spearmanr(a, r)[0], stats.spearmanr(b, r)[0], stats.spearmanr(a, b)[0], len(sh))
    ea = np.array([a_panel["_abslr"][i] for i in sh]); eb = np.array([b_panel["_abslr"][i] for i in sh])
    w = stats.wilcoxon(ea, eb).pvalue if np.any(ea != eb) else 1.0
    return dict(n=len(sh), steiger_p=st, wilcoxon_abslogerr_p=float(w),
                better_abs_err=int(np.sum(ea < eb)))


def transfer(members, key):
    res = {}
    for tr, te in (("crop", "weed"), ("weed", "crop")):
        A = [s for s in members if s["cls"] == tr and s["x"].get(key)]
        B = [s for s in members if s["cls"] == te and s["x"].get(key)]
        k = math.exp(np.mean([math.log(s["ref"] / s["x"][key]) for s in A]))
        lr = np.array([math.log(k * s["x"][key] / s["ref"]) for s in B])
        res[f"{tr}s_to_{te}s"] = dict(n_test=len(B), scale_ratio=float(np.exp(lr.mean())),
                                      fold=float(np.exp(np.median(np.abs(lr)))),
                                      rho=float(stats.spearmanr([s["x"][key] for s in B],
                                                                [s["ref"] for s in B])[0]))
    return res


CANDS = {
    "P1": ("P1", False), "P2": ("P2", False), "P3": ("P3", False), "P20": ("P20", False),
    "P18": ("P18", False), "P19": ("P19", False), "P15": ("P15", False),
    "HEIGHT-M3D-HSV": ("H-M3D-HSV", False), "HEIGHT-M3D-EXGR": ("H-M3D-EXGR", False),
    "HEIGHT-ZOE-HSV": ("H-ZOE-HSV", False), "HEIGHT-ZOE-EXGR": ("H-ZOE-EXGR", False),
    "FOOT-M3D-EXGR": ("F-M3D-EXGR", False),
    "ENS-EXGR": ("ENS-EXGR", False),
}
for pid in ("P1", "P2", "P3", "P20", "P18", "P19", "ENS-EXGR", "H-M3D-EXGR"):
    CANDS[f"{pid}+CLASS"] = (pid, True)

PRED, RES = {}, {}
for name, (key, bc) in CANDS.items():
    PRED[name] = loo(FIELD, key, by_class=bc)
    RES[name] = panel(PRED[name], FIELD)

COMP = {}
for name in RES:
    if name != "P1":
        COMP[f"{name} vs P1"] = vs(PRED[name], PRED["P1"], FIELD, RES[name], RES["P1"])
for pid in ("P1", "P2", "P3", "P20", "P18", "P19", "ENS-EXGR"):
    COMP[f"{pid}+CLASS vs {pid}"] = vs(PRED[f"{pid}+CLASS"], PRED[pid], FIELD,
                                        RES[f"{pid}+CLASS"], RES[pid])
COMP["P20 vs P2"] = vs(PRED["P20"], PRED["P2"], FIELD, RES["P20"], RES["P2"])
COMP["HEIGHT-M3D-EXGR vs P18"] = vs(PRED["HEIGHT-M3D-EXGR"], PRED["P18"], FIELD,
                                    RES["HEIGHT-M3D-EXGR"], RES["P18"])
COMP["ENS-EXGR vs P18"] = vs(PRED["ENS-EXGR"], PRED["P18"], FIELD, RES["ENS-EXGR"], RES["P18"])

TRANS = {k: transfer(FIELD, CANDS[k][0]) for k in ("P1", "P2", "P3", "P20", "P18")}
INDOOR_RES = {}
for k in ("P1", "P2", "P3", "P20", "P18"):
    pr = loo(INDOOR, CANDS[k][0])
    INDOOR_RES[k] = (panel(pr, INDOOR) if len(pr) >= 5 else {"n": len(pr)})
    INDOOR_RES[k].pop("_abslr", None)
    for c in ("crop", "weed"):
        INDOOR_RES[k].pop(c, None)

# reproduction checks against the stored panel
chk = {"P18 rho": (RES["P18"]["rho"], 0.6581), "P18 fold": (RES["P18"]["fold"], 1.580),
       "P1 rho": (RES["P1"]["rho"], 0.3941), "P3 rho": (RES["P3"]["rho"], 0.6182),
       "HEIGHT-M3D-HSV rho (09-12)": (RES["HEIGHT-M3D-HSV"]["rho"], 0.615)}
for k, (got, want) in chk.items():
    print(f"  {'ok  ' if abs(got - want) < 0.006 else 'FAIL'} {k:28s} {got:.4f} vs {want}")

for r in RES.values():
    r.pop("_abslr", None)
_by = {s["sid"]: s for s in FIELD}
PRED_OUT = {k: [dict(sid=i, pred_L=v, ref_L=_by[i]["ref"], cls=_by[i]["cls"])
                for i, v in sorted(PRED[k].items())]
            for k in ("P1", "P2", "P3", "P20", "P18")}
json.dump(dict(n_field=len(FIELD), results=RES, comparisons=COMP, class_transfer=TRANS,
               indoor=INDOOR_RES, checks={k: v[0] for k, v in chk.items()},
               predictions=PRED_OUT),
          open(os.path.join(OUT, "paper_results.json"), "w"), indent=1)

print(f"\nfield n={len(FIELD)}")
print(f"{'candidate':22s}{'n':>3}{'rho':>7}{'fold':>6}{'w2x':>5}{'NSE':>7}{'CCC':>6}"
      f"{'crop rho':>9}{'weed rho':>9}{'weed fold':>10}{'St p':>7}{'Wx p':>7}")
for name, r in RES.items():
    c = COMP.get(f"{name} vs P1", {})
    print(f"{name:22s}{r['n']:>3}{r['rho']:>7.3f}{r['fold']:>6.2f}{r['within_2x']:>5.0f}"
          f"{r['NSE']:>7.2f}{r['CCC_log']:>6.2f}{r['crop']['rho']:>9.3f}{r['weed']['rho']:>9.3f}"
          f"{r['weed']['fold']:>10.2f}{c.get('steiger_p', float('nan')):>7.3f}"
          f"{c.get('wilcoxon_abslogerr_p', float('nan')):>7.3f}")
print()
for k, v in COMP.items():
    if "CLASS vs" in k or k in ("P20 vs P2", "HEIGHT-M3D-EXGR vs P18", "ENS-EXGR vs P18"):
        print(f"  {k:26s} Steiger p={v['steiger_p']:.3f}  Wilcoxon |log err| p={v['wilcoxon_abslogerr_p']:.3f}  better on {v['better_abs_err']}/{v['n']}")
print()
for k, v in TRANS.items():
    print(f"  {k:5s} " + "  ".join(f"{s}: ratio {x['scale_ratio']:.2f} fold {x['fold']:.2f}" for s, x in v.items()))
