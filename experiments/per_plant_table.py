#!/usr/bin/env python3
"""The per-plant table: actual volume from the LiDAR scan vs both pipelines.

THE PIPELINE, START TO END (identical for both backbones except the depth step):

  1  CAPTURE      one top-down photo, iPhone 16 Pro Max main 1x lens, camera at a
                  tape-measured height H above the ground (100 cm for all but
                  S5 Plant 4, which was 122 cm and is run at its own H because
                  volume scales as H^3).
  2  RESIZE       EXIF-oriented, resampled to 1920 px on the long edge. fx is
                  scaled from the calibrated MAIN_CAM_FX_AT_5712 = 4118 px; a
                  cropped frame keeps the original angular pixel size, so its fx
                  is corrected by native/actual long edge (V is prop. to 1/fx^2).
  3  SEGMENT      HSV plant mask (`segment_plant_checked`), plus a quality gate
                  that flags masks sitting off the support or swallowing it.
  4  DEPTH        >>> THE ONLY DIFFERENCE BETWEEN THE TWO PIPELINES <<<
                  Pipeline A: Metric3D v2      Pipeline B: Depth Anything V2
                  (metric-indoor-small). Both produce a metric depth map.
  5  ANCHOR       *** GROUND IS TAKEN AROUND THAT PLANT ONLY. *** A ring is
                  formed around the plant's own mask, its depth histogram is
                  Otsu-split, the NEAR cluster is kept (the surface the plant
                  stands on, not the floor behind it), and a plane is fitted
                  through it. This is the 2026-08-10 support-surface anchor; the
                  bug it replaced took a global median over ALL background
                  pixels, which on a bimodal scene lands between two surfaces and
                  roughly doubled every volume. `support_spread_cm` in the table
                  is the p90 flatness of that fitted local surface -- small means
                  the ground really was found.
  6  INTEGRATE    canopy height above that local plane, integrated over the mask
                  with per-pixel ground footprint (d/fx)(d/fy) -> litres.

THE REFERENCE ("actual"), also localised to the plant:
  the 3D Scanner App LiDAR mesh, up = +Y (ARKit is gravity-aligned), ground
  OFFSET from RANSAC, cropped to CROP_R = 0.45 m around the orbit centre that
  ARKit's own per-frame camera poses point at, everything below MIN_H = 2 cm
  discarded as bare ground, then a 1 cm height field over the connected blob at
  that centre. So both sides measure the same plant against its own local ground.

CALIBRATION IS LEAVE-ONE-OUT. Image volume and mesh volume are not on the same
scale, so a single factor k = geomean(actual/raw) converts one to the other. For
every row that factor is fitted on the OTHER plants of the same environment and
applied to this one, so no plant contributes to its own prediction. The table is
therefore out-of-sample, not a fit.

Writes results/paper_volume/per_plant_table.{md,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

A_RAW, B_RAW = "vol_hsv_support_L", "vol_dav2_hsv_support_L"
# PREREGISTRATION §3.3 E2, decided from the mesh BEFORE any image volume existed
# (§9 D6). `weed 5` is the sparse-blob case: its reference is a 93 cm2 footprint
# and 0.23 L, so any ratio against it explodes. Rows are kept and marked, never
# silently dropped, but the summary is reported with and without them.
E2 = {"plant 5", "weed 3", "weed 5"}
REF = "heightfield_L"


def loo_pred(rows, raw_key):
    """Leave-one-out scale, fitted within environment."""
    out = {}
    for env in {r["environment"] for r in rows}:
        grp = [r for r in rows
               if r["environment"] == env and r.get(raw_key) and r.get(REF)]
        for i, r in enumerate(grp):
            others = grp[:i] + grp[i + 1:]
            k = float(np.exp(np.mean([np.log(o[REF] / o[raw_key]) for o in others])))
            out[r["subject_id"]] = (r[raw_key] * k, k)
    return out


def main() -> None:
    img = {r["subject_id"]: r for r in
           json.load(open("results/dataset/image_volumes_all.json"))}
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    rows = []
    for sid, a in img.items():
        if sid in ops and ops[sid].get(REF):
            rows.append({**a, REF: ops[sid][REF], "tilt_deg": ops[sid].get("tilt_deg"),
                         "n_plant_pts": ops[sid].get("n_plant_pts")})
    pa, pb = loo_pred(rows, A_RAW), loo_pred(rows, B_RAW)

    rows.sort(key=lambda r: (r["session"], r["subject_id"]))
    tbl, csvrows = [], []
    for r in rows:
        sid = r["subject_id"]
        act = r[REF]
        a = pa.get(sid)
        b = pb.get(sid)
        rec = {
            "plant": sid, "name": r["label"], "session": r["session"],
            "class": r["subject_class"], "environment": r["environment"],
            "H_cm": round(r["H_m"] * 100),
            "actual_L_lidar": round(act, 2),
            "A_metric3d_raw_L": r.get(A_RAW),
            "A_metric3d_pred_L": round(a[0], 2) if a else None,
            "A_ratio": round(a[0] / act, 2) if a else None,
            "B_dav2_raw_L": r.get(B_RAW),
            "B_dav2_pred_L": round(b[0], 2) if b else None,
            "B_ratio": round(b[0] / act, 2) if b else None,
            "mask_frac": r.get("maskfrac_hsv"),
            "mask_gate_ok": r.get("maskok_hsv"),
            "support_spread_cm": r.get("support_spread_cm"),
            "ground_tilt_deg": r.get("tilt_deg"),
            "excluded_E2": r["label"].lower() in E2 and r["session"] == "S5",
        }
        csvrows.append(rec)
        tbl.append(rec)

    L = []
    P = L.append
    P("# Per-plant volume: LiDAR actual vs two pipelines\n")
    P(__doc__.split("Writes")[0].split("THE PIPELINE")[1].join(["## Pipeline, start to end\n\n```\nTHE PIPELINE", "```\n"]))
    P("**Pipeline A = Metric3D v2. Pipeline B = Depth Anything V2.** Everything else")
    P("in the two pipelines is byte-identical; only step 4 differs.\n")
    P("`pred` columns are **leave-one-out calibrated** — the scale factor for each row")
    P("was fitted on the other plants of the same environment, never on that plant.")
    P("`ratio` = predicted / actual; 1.00 is perfect.\n")

    for env, envname in (("field", "Field plants and weeds"),
                         ("indoor_board", "Indoor ornamentals (board background)")):
        sub = [t for t in tbl if t["environment"] == env]
        if not sub:
            continue
        P(f"\n## {envname}  (n = {len(sub)})\n")
        P("| plant | name | class | actual L<br>(LiDAR scan) | A · Metric3D<br>pred L | A ratio | "
          "B · DA-V2<br>pred L | B ratio | mask frac | gate | support spread cm |")
        P("|---|---|---|---|---|---|---|---|---|---|---|")
        for t in sub:
            gate = "ok" if t["mask_gate_ok"] else "**FAIL**"
            if t["excluded_E2"]:
                gate += " ·⛔E2"
            P(f"| {t['plant']} | {t['name']} | {t['class']} | **{t['actual_L_lidar']}** | "
              f"{t['A_metric3d_pred_L']} | {t['A_ratio']} | {t['B_dav2_pred_L']} | "
              f"{t['B_ratio']} | {t['mask_frac']} | {gate} | {t['support_spread_cm']} |")
        P("")
        P("| pipeline | set | median fold-error | within 1.5× | within 2× | geo-mean ratio |")
        P("|---|---|---|---|---|---|")
        for tag, key in (("A · Metric3D", "A_ratio"), ("B · DA-V2", "B_ratio")):
            for setname, ss in (("all", sub),
                                ("minus E2", [t for t in sub if not t["excluded_E2"]])):
                rr = np.array([t[key] for t in ss if t[key]])
                if len(rr) < 3:
                    continue
                P(f"| {tag} | {setname} (n={len(rr)}) | "
                  f"{float(np.exp(np.median(np.abs(np.log(rr))))):.2f}× | "
                  f"{np.mean((rr >= 1/1.5) & (rr <= 1.5))*100:.0f}% | "
                  f"{np.mean((rr >= 0.5) & (rr <= 2))*100:.0f}% | "
                  f"{float(np.exp(np.mean(np.log(rr)))):.2f}× |")
        if env == "field":
            P("")
            P("⛔ `weed 5` is a pre-registered E2 exclusion: its LiDAR reference is a")
            P("93 cm² footprint and **0.23 L**, so its ratio (170×) is a property of a")
            P("failed reconstruction, not of the pipeline. It is shown for completeness")
            P("and removed from the *minus E2* rows.")

    fa = np.array([t["A_ratio"] for t in tbl if t["A_ratio"]])
    fb = np.array([t["B_ratio"] for t in tbl if t["B_ratio"]])
    P("\n\n## Which pipeline is better?\n")
    P("| | median fold-error | within 1.5× | within 2× |")
    P("|---|---|---|---|")
    for tag, rr in (("A · Metric3D", fa), ("B · Depth Anything V2", fb)):
        P(f"| {tag} | {float(np.exp(np.median(np.abs(np.log(rr))))):.2f}× | "
          f"{np.mean((rr>=1/1.5)&(rr<=1.5))*100:.0f}% | {np.mean((rr>=0.5)&(rr<=2))*100:.0f}% |")
    from scipy import stats as st
    ea = np.abs(np.log(fa))
    eb = np.abs(np.log(fb))
    pv = float(st.wilcoxon(ea, eb).pvalue)
    P("")
    P(f"Paired Wilcoxon on per-plant |log error|: **p = {pv:.3f}** — "
      + ("the two backbones are **not distinguishable**, consistent with the "
         "2026-08-10 A/B which also ended in a wash once the anchor was fixed."
         if pv >= 0.05 else "the backbones differ."))
    P("")
    P("⚠️ Read the `gate` and `mask frac` columns before quoting any single row. A")
    P("failed gate means the HSV mask swallowed neighbouring foliage or the support,")
    P("so that plant's image volume is measuring more than the plant.")

    out = Path("results/paper_volume")
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_plant_table.md").write_text("\n".join(L) + "\n")
    with open(out / "per_plant_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csvrows[0]))
        w.writeheader()
        w.writerows(csvrows)
    print("\n".join(L))


if __name__ == "__main__":
    main()
