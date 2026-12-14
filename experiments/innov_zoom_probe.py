#!/usr/bin/env python3
"""Feasibility probe for a candidate new method (2026-10-13, Hemanth item 5: "create a new method or algorithm that
sits in the pipeline"): zoom-extrapolated relief.

Idea: a monocular network compresses the relief of a target that covers few pixels (09-24: a crop centred on the
object reduced the height error of Metric3D). If the measured relief h(k) grows in a regular way as the crop around
the target tightens (crop side = k x target extent), the limit of h(k) may be extrapolated instead of picking one
crop. This probe ONLY measures h(k); nothing is fitted or selected here.

Per target and crop factor k in K: crop a square of side k x max(mask bbox side) centred on the mask (clipped to
the photo), run MoGe-2 with the focal length P1 to P7 assume (field of view of the crop), fit the ground plane to
the crop's points outside the dilated mask (newpipe_geometry.fit_plane), rescale so the camera-to-plane distance is
the nominal camera height, and take the 95th percentile height of the mask points above the plane.

Writes results/appl/innov/zoom_probe.json
Usage: LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 NP_DEV=cuda:1 ~/miniconda3/envs/p8env/bin/python experiments/innov_zoom_probe.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.argv = sys.argv[:1]                                # newpipe_geometry reads an optional backbone key from argv
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from newpipe_geometry import fit_plane                  # noqa: E402

NP = ROOT / "results" / "appl" / "newpipe"
OUT = ROOT / "results" / "appl" / "innov"
DEV = torch.device(os.environ.get("NP_DEV", "cuda:0"))
K = [None, 6.0, 4.0, 3.0, 2.0, 1.5]                    # None = the whole photo


def truth():
    D = json.load(open(ROOT / "results" / "appl" / "paper_0926_data.json"))
    obj = {o["object"]: o["true_H_cm"] for o in D["objects"]}
    pl = {p["subject_id"]: p["tape_h_cm"] for p in D["plants"] if p["tape_h_cm"]}
    return obj, pl


def main():
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(DEV).eval()
    obj_t, pl_t = truth()
    man = json.load(open(NP / "manifest.json"))
    rows = []
    for t in man:
        sid = t["id"].split("_", 1)[1]
        true_h = obj_t.get(t["name"]) if t["kind"] == "object" else pl_t.get(sid)
        if not true_h:
            continue
        rgb = cv2.cvtColor(cv2.imread(str(NP / "inputs" / f"{t['id']}_rgb.png")), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(NP / "inputs" / f"{t['id']}_mask.png"), 0) > 0
        H, W = mask.shape
        ys, xs = np.nonzero(mask)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        ext = max(np.ptp(ys), np.ptp(xs))
        r = {"id": t["id"], "kind": t["kind"], "group": t["group"], "split": t["split"], "true_H_cm": true_h,
             "mask_frac": float(mask.mean()), "h": {}}
        for k in K:
            if k is None:
                y0, y1, x0, x1 = 0, H, 0, W
            else:
                half = k * ext / 2
                y0, y1 = int(max(0, cy - half)), int(min(H, cy + half))
                x0, x1 = int(max(0, cx - half)), int(min(W, cx + half))
            crop, m = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
            ring = ~ndimage.binary_dilation(m, iterations=15)
            if ring.mean() < 0.15:                     # too little ground left in the crop for a plane
                r["h"][str(k)] = None
                continue
            x = torch.tensor(crop / 255.0, dtype=torch.float32, device=DEV).permute(2, 0, 1)
            with torch.no_grad():
                o = model.infer(x, fov_x=math.degrees(2 * math.atan(crop.shape[1] / 2 / t["fx_assumed"])))
            P = o["points"].float().cpu().numpy().astype(np.float64)
            valid = o["mask"].cpu().numpy().astype(bool)
            g = P[valid & ring]
            rng = np.random.default_rng(2026)
            sub = g[rng.choice(len(g), min(40000, len(g)), replace=False)]
            n, d, _ = fit_plane(sub, thr=0.01 * float(np.median(sub[:, 2])))
            s = t["H_nom_m"] / d
            h = np.clip((P * s) @ n + d * s, 0, None)
            hv = h[m & valid]
            r["h"][str(k)] = round(float(np.percentile(hv, 95)) * 100, 2) if hv.size else None
        rows.append(r)
        print(f"{t['id']:32s} true {true_h:6.1f}  " + "  ".join(f"{k}:{v}" for k, v in r["h"].items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"K": [str(k) for k in K], "rows": rows}, open(OUT / "zoom_probe.json", "w"), indent=1)


if __name__ == "__main__":
    main()
