#!/usr/bin/env python3
"""Where does P8's plant volume error come from? (2026-10-18, innovation step 1, TRAINING used for design)

P8 volume = matched operator on the MoGe-2 point map scaled to the nominal camera height
          = mean height of occupied 1 cm cells x footprint (cells), the same two terms as the LiDAR reference
          (scanner_mean_h_cm, scanner_footprint_cm2 in full_metrics.json per_image).
Prints per plant ln(P8/ref) for volume, mean height and footprint (raw, before the volume constant).
Writes results/appl/innov/p8_error_split.json
"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "experiments"))
import newpipe_geometry as G
from matched_operator_volume import matched_volume

NP = ROOT / "results/appl/newpipe"
G.PM, G.MASK = "mogek", None
FM = {r["subject_id"]: r for r in json.load(open(ROOT / "results/appl/full_metrics.json"))["per_image"]}
D = {p["subject_id"]: p for p in json.load(open(ROOT / "results/appl/paper_0926_data.json"))["plants"]}


def p8_terms(t, mask_tag=None):
    z = np.load(NP / "pm_mogek" / f"{t['id']}.npz")
    P, valid = z["points"].astype(np.float64), z["valid"]
    mask = cv2.imread(str(NP / "inputs" / (f"{t['id']}_mask_{mask_tag}.png" if mask_tag else f"{t['id']}_mask.png")), 0) > 0
    mask &= valid
    gpts = P[valid & ~G.ndimage.binary_dilation(mask, iterations=15)]
    sub = gpts[G.RNG.choice(len(gpts), min(40000, len(gpts)), replace=False)]
    n, d, _ = G.fit_plane(sub, thr=0.01 * float(np.median(sub[:, 2])))
    s = t["H_nom_m"] / d
    Q = P * s
    h = np.clip(Q @ n + d * s, 0, None); h[~valid] = 0
    dc = np.where(valid, Q[..., 2], np.nan).astype(np.float32)
    fx = float(z["intrinsics"][0, 0] * mask.shape[1])
    vol, info = matched_volume(np.where(mask, h, 0).astype(np.float32), dc, mask, fx, fx)
    return vol, info, dict(P=P, Q=Q, h=h, mask=mask, valid=valid, n=n, d=d * s, fx=fx, dc=dc)


TAG = sys.argv[1] if len(sys.argv) > 1 else None


def main():
    man = [t for t in json.load(open(NP / "manifest.json")) if t["kind"] == "plant"]
    rows = []
    for t in man:
        sid = t["id"][3:]
        f = FM.get(sid); p = D.get(sid)
        if not f or not f.get("scanner_footprint_cm2") or not p:
            continue
        vol, info, _ = p8_terms(t, TAG)
        r = {"id": sid, "target": p["target"], "group": p["group"], "split": p["split"], "excluded": p["excluded"],
             "ref_V_L": f["reference_L"], "ref_h_cm": f["scanner_mean_h_cm"], "ref_fp_cm2": f["scanner_footprint_cm2"],
             "p8_V_L": vol, "p8_h_cm": info.get("mean_h_cm"), "p8_fp_cm2": info.get("footprint_cm2"),
             "tape_h_cm": p["tape_h_cm"]}
        for k in ("V_L", "h_cm", "fp_cm2"):
            a, b = r[f"p8_{k}"], r[f"ref_{k}"]
            r[f"ln_{k}"] = float(np.log(a / b)) if a and b else None
        rows.append(r)
        if None in (r["p8_h_cm"], r["ref_V_L"], r["ref_h_cm"]):
            print(r["target"], "missing", r["p8_V_L"], r["ref_V_L"], r["ref_h_cm"]); continue
        print(r["target"], r["group"], r["split"], "V %.2f/%.2f h %.1f/%.1f fp %.0f/%.0f" % (
            r["p8_V_L"], r["ref_V_L"], r["p8_h_cm"], r["ref_h_cm"], r["p8_fp_cm2"], r["ref_fp_cm2"]))
    json.dump(rows, open(ROOT / f"results/appl/innov/p8_error_split{'_' + TAG if TAG else ''}.json", "w"), indent=1)
    for g in ("crop", "weed"):
        tr = [r for r in rows if r["group"] == g and r["split"] == "training" and not r["excluded"] and None not in (r["ln_V_L"], r["ln_h_cm"], r["ln_fp_cm2"])]
        print(g, "TRAINING n", len(tr), " median ln ratio  V %.2f  h %.2f  fp %.2f" % tuple(
            np.median([r[k] for r in tr]) for k in ("ln_V_L", "ln_h_cm", "ln_fp_cm2")),
              " spread(sd) V %.2f h %.2f fp %.2f" % tuple(np.std([r[k] for r in tr]) for k in ("ln_V_L", "ln_h_cm", "ln_fp_cm2")))


if __name__ == "__main__":
    main()
