#!/usr/bin/env python3
"""EXPLORATORY: 5 dose bands (small / small-mid / mid / mid-high / high).

WHY BANDS AT ALL. A sprayer applies a dose, and in practice a small number of
discrete settings is what hardware actually supports. Bands are also a hypothesis
worth testing rather than just an interface convenience: quantising a noisy
estimate can REDUCE dosing error, because it collapses small errors to zero -- a
plant mis-estimated by 8% lands in the same band and gets the identical dose. The
question is whether that gain outweighs the loss at band boundaries, where a
plant just over an edge jumps a whole level.

HOW IT IS EVALUATED, AND WHY IT HAS TO BE THIS WAY. Band edges and the per-band
dose have to be learned from data, so scoring them on the same plants they were
learned from would be fitting the test set -- the exact failure this project
already retracted two conclusions for. Everything here is therefore
LEAVE-ONE-OUT: for each plant, the edges and the doses are computed from the
other 33, then applied to the held-out plant. No plant contributes to its own
prediction.

WHAT IS COMPARED, all on the same 34 plants:

  flat rate            spray every plant the same. The no-vision baseline.
  continuous           spray proportional to the predicted volume.
  5 bands              assign a band from the predicted volume, spray that
                       band's dose.
  3 bands              the same, coarser -- included because a coarser scheme
                       has less boundary risk and might do better at this n.
  oracle bands         bands assigned from the TRUE volume. Not achievable; it
                       is the ceiling on what banding can give, and separates
                       "banding is a bad idea" from "our estimate is too noisy
                       to band well".

Two edge rules are tested: equal-frequency (quintiles) and equal-width in log
volume. Log spacing is the physically motivated one -- these volumes span 34x, so
equal-width in litres would put almost everything in the bottom band.

Reads the 34 plants assembled by `dosing_all_batches.py` logic (same three
batches, same single pipeline, median anchor -- the variant the 6/6 sign test
independently supports).

Writes results/newdata/dose_classes.{json,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.stats import wilcoxon

from canopy_volume import anchor_and_measure
from fixed_height_pipeline import MAIN_CAM_FX_AT_5712, MAIN_CAM_LONG_PX
from reconstruct_volume import get_metric3d_depth, segment_plant

Image.MAX_IMAGE_PIXELS = None
OUT = Path("results/newdata")
CACHE = Path("results/depth_cache")
LONG_PX = 1920
BAND_NAMES = ["small", "small-mid", "mid", "mid-high", "high"]


def volume(photo: Path, H: float, key: str) -> float:
    im = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
    w, h = im.size
    s = LONG_PX / max(w, h)
    rgb = np.asarray(im.resize((round(w * s), round(h * s)), Image.LANCZOS))
    fx = MAIN_CAM_FX_AT_5712 * max(rgb.shape[:2]) / MAIN_CAM_LONG_PX
    f = CACHE / f"{key}_m3d.npy"
    depth = np.load(f) if f.exists() else get_metric3d_depth(rgb, fx)
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(f, depth)
    mask = segment_plant(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)).astype(bool)
    res, _, _ = anchor_and_measure(depth, mask, H, fx, fx)
    return res["volume_cm3"] / 1000.0


def collect():
    """The 34 plants, each normalised WITHIN its batch so batch scale cannot leak."""
    out = []
    sc = json.loads((OUT / "scores.json").read_text())["subjects"]
    out.append(("new19", [(r["id"], r["vol_metric3d_hsv_median_L"], r["ref_lidar_L"])
                          for r in sc]))

    rows = []
    for r in json.loads(Path("results/realworld/photos.json").read_text())["rows"]:
        p = Path("Real World data") / r["photo"]
        if r.get("lidar_plant_L") and p.exists():
            rows.append((r["photo"], volume(p, 1.0, f"rwphoto_{p.stem}"),
                         r["lidar_plant_L"]))
    out.append(("field0817", rows))

    rows = []
    for r in json.loads(Path("results/realworld/combined_n15.json").read_text())["rows"]:
        p = Path("Fixed Height Images") / r["photo"]
        if r["set"] == "indoor" and p.exists():
            rows.append((r["photo"], volume(p, 1.0, f"ind_{p.stem}"), r["lidar_L"]))
    out.append(("indoor", rows))

    ids, pred, true, batch = [], [], [], []
    for name, rows in out:
        p = np.array([r[1] for r in rows], float)
        t = np.array([r[2] for r in rows], float)
        ids += [r[0] for r in rows]
        pred += list(p / p.mean())
        true += list(t / t.mean())
        batch += [name] * len(rows)
    return ids, np.array(pred), np.array(true), np.array(batch)


def edges(v, k, rule):
    if rule == "quantile":
        return np.quantile(v, np.arange(1, k) / k)
    lo, hi = np.log(v.min()), np.log(v.max())
    return np.exp(np.linspace(lo, hi, k + 1)[1:-1])


def assign(v, e):
    return np.digitize(v, e)


def loo_band_dose(pred, true, k, rule, oracle=False):
    """Leave-one-out banded dose. Edges and per-band doses come from the other n-1."""
    n = len(pred)
    dose = np.empty(n)
    band = np.empty(n, int)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        src = true[m] if oracle else pred[m]
        e = edges(src, k, rule)
        b_tr = assign(src, e)
        # each band's dose = the mean TRUE size of the training plants in it
        doses = np.array([true[m][b_tr == j].mean() if (b_tr == j).any() else np.nan
                          for j in range(k)])
        if np.isnan(doses).any():                       # fill an empty band
            ok = ~np.isnan(doses)
            doses = np.interp(np.arange(k), np.arange(k)[ok], doses[ok])
        bi = int(assign(np.array([true[i] if oracle else pred[i]]), e)[0])
        band[i] = bi
        dose[i] = doses[bi]
    return dose, band


def err(dose, true):
    return np.abs(dose / dose.mean() - true / true.mean())


def main() -> None:
    ids, pred, true, batch = collect()
    n = len(ids)
    print(f"{n} plants across {len(set(batch))} batches "
          f"({', '.join(f'{b}={int((batch==b).sum())}' for b in dict.fromkeys(batch))})\n")

    e_flat = err(np.ones(n), true)
    e_cont = err(pred, true)

    schemes = {"flat rate (no vision)": e_flat,
               "continuous prediction": e_cont}
    detail = {}
    for k in (3, 5):
        for rule in ("quantile", "logwidth"):
            d, b = loo_band_dose(pred, true, k, rule)
            schemes[f"{k} bands ({rule})"] = err(d, true)
            if k == 5 and rule == "quantile":
                detail["bands5"] = b
        d, b = loo_band_dose(pred, true, k, "quantile", oracle=True)
        schemes[f"{k} bands ORACLE (unreachable)"] = err(d, true)

    print(f"{'scheme':38}{'dose error':>12}{'vs flat':>10}{'p vs flat':>11}")
    print("-" * 72)
    base = e_flat.mean()
    rows = []
    for name, e in schemes.items():
        red = (base - e.mean()) / base * 100
        p = (wilcoxon(e, e_flat, alternative="less").pvalue
             if name != "flat rate (no vision)" else float("nan"))
        print(f"{name:38}{e.mean():>12.3f}{red:>9.1f}%{p:>11.4f}")
        rows.append({"scheme": name, "dose_error": round(float(e.mean()), 4),
                     "reduction_pct": round(float(red), 2),
                     "p_vs_flat": None if name.startswith("flat") else float(p)})

    print("\nIs banding better than the continuous estimate?")
    for k in (3, 5):
        e = schemes[f"{k} bands (quantile)"]
        p = wilcoxon(e, e_cont).pvalue
        d = (e_cont.mean() - e.mean()) / e_cont.mean() * 100
        print(f"  {k} bands vs continuous: {d:+.1f}%  p={p:.3f}  "
              f"{'better' if d > 0 else 'worse'}, "
              f"{'significant' if p < 0.05 else 'not significant'}")

    print("\n5-BAND CLASSIFICATION (leave-one-out, quantile edges)")
    b_pred = detail["bands5"]
    _, b_true = loo_band_dose(pred, true, 5, "quantile", oracle=True)
    exact = (b_pred == b_true).mean()
    within1 = (np.abs(b_pred - b_true) <= 1).mean()
    print(f"  exact band          {exact*100:>5.1f}%   (chance 20%)")
    print(f"  within one band     {within1*100:>5.1f}%   (chance 52%)")
    print(f"\n  confusion (rows = true band, cols = predicted)")
    print("            " + "".join(f"{x:>11}" for x in BAND_NAMES))
    for i in range(5):
        row = [int(((b_true == i) & (b_pred == j)).sum()) for j in range(5)]
        print(f"  {BAND_NAMES[i]:>10}" + "".join(f"{x:>11}" for x in row))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dose_classes.json").write_text(json.dumps(
        {"n": n, "schemes": rows,
         "band5_exact": round(float(exact), 4),
         "band5_within1": round(float(within1), 4),
         "plants": [{"id": i, "batch": bb, "pred": float(p), "true": float(t),
                     "band_pred": int(x), "band_true": int(y)}
                    for i, bb, p, t, x, y in
                    zip(ids, batch, pred, true, b_pred, b_true)]}, indent=2))
    with (OUT / "dose_classes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n-> {OUT/'dose_classes.json'}")


if __name__ == "__main__":
    main()
