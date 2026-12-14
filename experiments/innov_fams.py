#!/usr/bin/env python3
"""FAMS: focus-anchored metric scale (new pipeline stage, 2026-10-18).

Every iPhone photo records the distance at which the camera focused (Apple maker note AFMeasuredDepth, cm) and the
lens actuator position (FocusPosition), plus the autofocus region (EXIF SubjectArea). P8 scales the MoGe-2 point map
so that the camera-to-ground distance equals an ASSUMED camera height (1.0 m, never recorded). FAMS instead scales it
so that the network's depth inside the autofocus region equals the distance the phone measured:

    s = d_AF / median(Z_net over valid pixels in the autofocus region)      (rule fixed before scoring)

Everything else is P8 unchanged: same point maps (pm_mogek), same masks, same RANSAC ground plane outside the mask,
same object grid rule and plant matched operator. Variants:
  FAMS_af    d_AF = AFMeasuredDepth; photos without it fall back to the lens variant
  FAMS_lens  d_AF from FocusPosition through the thin-lens fit  FP = a + b / d  fitted on TRAINING photos only
             (any autofocus camera reports a lens position; no depth sensor in the loop)
  P8         nominal camera height (reproduces the published P8 within RANSAC noise)
Writes results/appl/innov/fams_geometry.json
"""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "experiments"))
import newpipe_geometry as G
STAT = int(sys.argv[1]) if len(sys.argv) > 1 else 50     # percentile of network depth in the autofocus region
from known_object_validation import CROP_CM, dims
from matched_operator_volume import matched_volume

NP = ROOT / "results/appl/newpipe"
ET = ROOT / "third_party/exiftool_dl/exiftool-master/exiftool"
G.RNG = np.random.default_rng(2026)


def original_photo(t):
    if t["kind"] == "object" and not t["id"].startswith("obj_S3"):
        for d in ("7 Files", "New 5 Objects"):
            p = Path(d) / f"{t['name']}.DNG"
            if p.exists():
                return p
        return None
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    return Path(inv[t["id"].split("_", 1)[1]]["photo"])


def af_meta(p):
    if p is None or not p.exists():
        return {}
    j = json.loads(subprocess.run(["perl", str(ET), "-j", "-n", "-AFMeasuredDepth", "-FocusPosition", "-SubjectArea",
                                   "-ImageWidth", "-ImageHeight", "-LensModel", str(p)],
                                  capture_output=True, text=True).stdout)[0]
    sa = j.get("SubjectArea")
    return {"d_af_cm": j.get("AFMeasuredDepth") if isinstance(j.get("AFMeasuredDepth"), (int, float)) else None,
            "focus_pos": j.get("FocusPosition") if isinstance(j.get("FocusPosition"), (int, float)) else None,
            "subject_area": [float(v) for v in str(sa).split()] if sa else None,
            "sensor_wh": (j.get("ImageWidth"), j.get("ImageHeight")), "lens": j.get("LensModel")}


def af_region(meta, shape):
    """autofocus rectangle in the (possibly rotated) 1920 px frame; centre-relative, so a 90 degree rotation only
    swaps width and height"""
    h, w = shape
    W, H = meta["sensor_wh"]
    cx, cy, aw, ah = meta["subject_area"]
    fx, fy, fw, fh = cx / W, cy / H, aw / W, ah / H
    if (w < h) != (W < H):                       # rotated relative to the sensor
        fx, fy, fw, fh = fy, fx, fh, fw
    r = np.zeros(shape, bool)
    r[int(h * (fy - fh / 2)):int(h * (fy + fh / 2)), int(w * (fx - fw / 2)):int(w * (fx + fw / 2))] = True
    return r


def measure(t, P, valid, mask, n, d, s, fx):
    Q = P * s
    h = np.clip(Q @ n + d * s, 0, None); h[~valid] = 0
    e1, e2 = G.plane_basis(n)
    X, Y = Q @ e1, Q @ e2
    if t["kind"] == "object":
        r = G.object_measure(h, X, Y, mask)
        return {"H_cm": r["H_p95_cm"], "V_L": r["vol_L"], "cam_H_m": d * s}
    dc = np.where(valid, Q[..., 2], np.nan).astype(np.float32)
    hm = np.where(mask, h, 0).astype(np.float32)
    vol, info = matched_volume(hm, dc, mask, fx, fx)
    dm = dims(hm, dc, mask, fx, crop_cm=CROP_CM)
    return {"H_cm": dm.get("H_p95_cm"), "V_L": vol, "cam_H_m": d * s, "fp_cm2": info.get("footprint_cm2")}


def main():
    man = json.load(open(NP / "manifest.json"))
    pre = []
    for t in man:                                     # pass 1: metadata + network depth in the autofocus region
        meta = af_meta(original_photo(t))
        z = np.load(NP / "pm_mogek" / f"{t['id']}.npz")
        P, valid = z["points"].astype(np.float64), z["valid"]
        zr = float(np.percentile(P[..., 2][af_region(meta, valid.shape) & valid], STAT)) if meta.get("subject_area") else None
        pre.append((t, meta, zr))
    # thin-lens fit FP = a + b / d on TRAINING photos of the main (6.765 mm) camera that report AFMeasuredDepth
    tr = [(m["focus_pos"], m["d_af_cm"]) for t, m, _ in pre if t["split"] == "training" and m.get("d_af_cm")
          and m.get("focus_pos") and "6.765mm" in str(m.get("lens"))]
    A = np.c_[np.ones(len(tr)), [1 / dd for _, dd in tr]]
    (la, lb), *_ = np.linalg.lstsq(A, np.array([f for f, _ in tr], float), rcond=None)
    print(f"lens fit on {len(tr)} training photos: FP = {la:.1f} + {lb:.1f} / d_cm")
    rows = []
    for t, meta, zr in pre:                           # pass 2: same plane, three scales
        z = np.load(NP / "pm_mogek" / f"{t['id']}.npz")
        P, valid = z["points"].astype(np.float64), z["valid"]
        mask = cv2.imread(str(NP / "inputs" / f"{t['id']}_mask.png"), 0) > 0
        mask &= valid
        gpts = P[valid & ~G.ndimage.binary_dilation(mask, iterations=15)]
        sub = gpts[G.RNG.choice(len(gpts), min(40000, len(gpts)), replace=False)]
        n, d, _ = G.fit_plane(sub, thr=0.01 * float(np.median(sub[:, 2])))
        fx = float(z["intrinsics"][0, 0] * mask.shape[1])
        main_cam = "6.765mm" in str(meta.get("lens"))
        d_lens = lb / (meta["focus_pos"] - la) if main_cam and meta.get("focus_pos") and meta["focus_pos"] > la + 1 else None
        d_af = meta.get("d_af_cm") or d_lens
        r = {"id": t["id"], "kind": t["kind"], "split": t["split"], "H_nom_m": t["H_nom_m"], "z_af_net_m": zr,
             "plane_d_net_m": d, "d_lens_cm": d_lens, **{k: meta.get(k) for k in ("d_af_cm", "focus_pos", "lens")}}
        scales = {"P8": t["H_nom_m"] / d}
        if zr and d_af:
            scales["FAMS_af"] = d_af / 100 / zr
        if zr and d_lens:
            scales["FAMS_lens"] = d_lens / 100 / zr
        if "FAMS_af" in scales:            # equal-weight fusion of the two scale estimates in log space (no fitting)
            scales["FUSE"] = float(np.sqrt(scales["P8"] * scales["FAMS_af"]))
        for k, sc in scales.items():
            r[k] = {**measure(t, P, valid, mask, n, d, sc, fx), "s": sc}
        rows.append(r)
        print(t["id"][:28].ljust(28), "dAF", r["d_af_cm"], "dLens %.0f" % (d_lens or 0),
              "  camH " + "  ".join(f"{k} {r[k]['cam_H_m']:.2f}" for k in scales), flush=True)
    json.dump({"lens_fit": {"a": la, "b": lb, "n": len(tr)}, "rows": rows},
              open(ROOT / f"results/appl/innov/fams_geometry{'' if STAT == 50 else f'_p{STAT}'}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
