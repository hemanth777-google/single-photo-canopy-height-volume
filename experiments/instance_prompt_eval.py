#!/usr/bin/env python3
"""Can a promptable instance segmenter isolate ONE plant from a top-down photo?

mask_footprint_eval.py shows every colour-index mask the project owns produces a
ground footprint 2.5 times too large with rho 0.34 against the LiDAR blob, and
that SAM 2 under its geometric prompt collapses to rho 0.00. The oracle ablation
in error_budget.py says a correct footprint is worth fold 1.580 -> 1.313 and
rho 0.675 -> 0.878, so this channel is the single largest available gain.

The obvious modern answers are tested here, both zero-shot, both prompted in the
way the deployment actually allows (the sprayer knows the target is under the
optical axis, and nothing else):

  GDINO   Grounding DINO, open-vocabulary detection with the text prompt
          "plant.", keeping the box whose centre is nearest the optical axis
  SAM2PT  SAM 2 prompted with a single point at the optical axis

Both are scored on the quantity the operator integrates, the ground footprint,
not on pixel IoU. SAM 3 would be the first choice because it returns every
instance of a concept with separate IDs, but facebook/sam3 is gated on the Hub
and needs manual access approval, so it is not tested here.

Writes results/appl/instance_prompt_eval.{json,csv}
"""
from __future__ import annotations

import csv, json, math, os, sys, time
from pathlib import Path

import cv2
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

import depth_backends as db                                   # noqa: E402
from matched_operator_volume import matched_volume            # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402

GDINO_ID = "IDEA-Research/grounding-dino-base"
E2 = {("S5", "plant 5"), ("S5", "weed 3"), ("S5", "weed 5")}
_G = {}
_S = {}


def gdino_centre_box(rgb, prompt="plant.", thr=0.25):
    """Open-vocabulary boxes; keep the one whose centre is nearest the optical axis."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    if not _G:
        _G["p"] = AutoProcessor.from_pretrained(GDINO_ID)
        _G["m"] = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).eval()
    im = Image.fromarray(rgb)
    w, h = im.size
    inp = _G["p"](images=im, text=prompt, return_tensors="pt")
    with torch.no_grad():
        out = _G["m"](**inp)
    res = _G["p"].post_process_grounded_object_detection(
        out, inp.input_ids, threshold=thr, text_threshold=thr,
        target_sizes=[(h, w)])[0]
    boxes = res["boxes"].numpy()
    if len(boxes) == 0:
        return None, 0
    cx, cy = w / 2.0, h / 2.0
    d = [((b[0] + b[2]) / 2 - cx) ** 2 + ((b[1] + b[3]) / 2 - cy) ** 2 for b in boxes]
    b = boxes[int(np.argmin(d))]
    m = np.zeros((h, w), bool)
    m[max(0, int(b[1])):int(b[3]), max(0, int(b[0])):int(b[2])] = True
    return m, len(boxes)


def sam2_point(rgb):
    """SAM 2 with one positive point at the optical axis."""
    from ultralytics import SAM
    if "m" not in _S:
        _S["m"] = SAM("sam2_b.pt")
    h, w = rgb.shape[:2]
    res = _S["m"](rgb, points=[[w // 2, h // 2]], labels=[1], verbose=False)
    mk = res[0].masks
    if mk is None:
        return None
    m = mk.data.cpu().numpy().astype(bool)[0]
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), cv2.INTER_NEAREST).astype(bool)
    return m


def measure(depth, mask, H, fx):
    bg = ~mask
    if bg.sum() < 0.02 * mask.size:
        raise ValueError("mask too large for the anchor")
    soil = float(np.median(depth[bg]))
    if soil <= 0:
        raise ValueError("non-positive soil")
    dc = depth * (H / soil)
    hm = np.clip(H - dc, 0.0, None).astype(np.float32)
    hm[bg] = 0.0
    return matched_volume(hm, dc, mask, fx, fx, crop_r=0.45, min_h=0.02,
                          grid=True, isolate=True, centre="axis")


def loo(pred, ref):
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    e = []
    for i in range(len(pred)):
        m = np.ones(len(pred), bool); m[i] = False
        k = math.exp(np.mean(np.log(ref[m] / pred[m])))
        e.append(math.log(k * pred[i] / ref[i]))
    e = np.asarray(e)
    return dict(n=len(pred), fold=float(math.exp(np.median(np.abs(e)))),
                within_2x=float(100 * np.mean(np.abs(e) < math.log(2))),
                rho=float(stats.spearmanr(pred, ref)[0]),
                raw_ratio=float(math.exp(np.mean(np.log(pred / ref)))))


def main(limit=None):
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}
    per = {r["subject_id"]: r for r in
           json.load(open(f"{OUT}/full_metrics.json"))["per_image"]}
    subs = [r for r in inv if r.get("photo") and r.get("scan_dir")
            and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")]
    if limit:
        subs = subs[:limit]

    rows = []
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        ref = ops.get(sid, {}).get("heightfield_L")
        if not ref:
            continue
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception:
            continue
        H = (r.get("camera_height_cm") or 100) / 100.0
        d, kind, _ = db.get_depth(rgb, fx, cache_key(r), "metric3d")
        if kind != "metric_m":
            continue
        p = per.get(sid, {})
        row = dict(subject_id=sid, cls=r["subject_class"], env=r["environment"],
                   excl=(r["session"], r["label"].strip().lower()) in E2,
                   ref_L=float(ref), true_foot_cm2=p.get("scanner_footprint_cm2"))
        t0 = time.time()
        for tag, fn in (("gdino", lambda: gdino_centre_box(rgb)[0]),
                        ("sam2pt", lambda: sam2_point(rgb))):
            try:
                m = fn()
                if m is None or m.mean() < 1e-5:
                    row[f"err_{tag}"] = "empty mask"; continue
                row[f"maskfrac_{tag}"] = round(float(m.mean()), 4)
                v, info = measure(d, m, H, fx)
                row[f"V_{tag}"] = round(v, 4)
                row[f"foot_{tag}"] = info.get("footprint_cm2")
            except Exception as e:
                row[f"err_{tag}"] = str(e)[:50]
        rows.append(row)
        print(f"  [{n}/{len(subs)}] {sid:10s} true {row['true_foot_cm2'] or 0:5.0f} | "
              f"gdino {row.get('foot_gdino') or 0:5.0f} (frac {row.get('maskfrac_gdino') or 0:.2f}) | "
              f"sam2pt {row.get('foot_sam2pt') or 0:5.0f} (frac {row.get('maskfrac_sam2pt') or 0:.2f}) "
              f"{time.time()-t0:5.1f}s", flush=True)

    F = [x for x in rows if x["env"] == "field" and not x["excl"]]
    print(f"\n=== FIELD n={len(F)} ===")
    print(f"{'prompt':10s}{'maskfrac':>9s}{'footratio':>10s}{'footrho':>9s}"
          f"{'rawratio':>9s}{'LOOfold':>9s}{'rho':>7s}{'n':>4s}")
    res = {}
    for tag in ("gdino", "sam2pt"):
        ok = [x for x in F if (x.get(f"V_{tag}") or 0) > 0 and x.get("true_foot_cm2")]
        if len(ok) < 10:
            print(f"{tag:10s} only n={len(ok)} usable"); res[tag] = {"n": len(ok)}; continue
        pf = np.array([x[f"foot_{tag}"] for x in ok], float)
        tf = np.array([x["true_foot_cm2"] for x in ok], float)
        p = loo([x[f"V_{tag}"] for x in ok], [x["ref_L"] for x in ok])
        mf = float(np.median([x[f"maskfrac_{tag}"] for x in ok]))
        res[tag] = dict(p, mask_frac_median=mf,
                        foot_ratio_median=float(np.median(pf / tf)),
                        foot_rho=float(stats.spearmanr(pf, tf)[0]))
        print(f"{tag:10s}{100*mf:8.1f}%{np.median(pf/tf):10.2f}"
              f"{stats.spearmanr(pf,tf)[0]:9.3f}{p['raw_ratio']:9.3f}"
              f"{p['fold']:9.3f}{p['rho']:7.3f}{len(ok):4d}")
    print("\n  for comparison: ExG-ExR 2.53 / 0.338, oracle footprint 1.00 / 1.000 "
          "(fold 1.313, rho 0.878)")

    json.dump({"rows": rows, "summary": res},
              open(OUT / "instance_prompt_eval.json", "w"), indent=1)
    with open(OUT / "instance_prompt_eval.csv", "w", newline="") as fh:
        cols = sorted({k for x in rows for k in x})
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT/'instance_prompt_eval.json'}")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
