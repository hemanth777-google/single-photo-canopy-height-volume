#!/usr/bin/env python3
"""Fairness check: is our PlantMDE integration correct, or did we break it?

PlantMDE fails badly on our fixed-height rig (see plantmde_diagnostic.py). Before
reporting that as a property of the model we have to rule out the boring
explanations: wrong checkpoint, wrong channel order, wrong preprocessing, or
grading against the wrong quantity.

The PlantMDE repo ships one worked example with its own ground truth:
    third_party/PlantMDE/example/{rgb,depth,segmentation}/spinach_example.png

Reading the authors' own notebook (MDE_organ_wise.ipynb, cells 3 and 6) pins down
their intended protocol, and one step in it is easy to miss:

    image[rgb_mask == 0] = [70, 70, 70]

i.e. THE BACKGROUND IS REMOVED AND REPLACED WITH FLAT GREY BEFORE INFERENCE.
PlantMDE is meant to be run on a background-suppressed plant image, not on a raw
scene photo. That is exactly the condition our rig violates.

Two more conventions are ambiguous from the code alone, so we settle them
empirically instead of guessing:

  * Channel order. `DPTModel.image2tensor` internally does BGR->RGB, so it
    expects BGR. The notebook passes an RGB array into it, which swaps R and B.
    Our backend passes BGR so the network sees true RGB. We test both.
  * Grading target. The model predicts disparity; the notebook compares it
    against the array it calls `depth`. We correlate against both the raw GT and
    its reciprocal and report which one the model actually tracks.

We grade with Pearson over valid pixels, which is the authors' own metric
(util/metric.py::pearson_correlation, used by eval_rel_depth_segmentwise), plus
Spearman since only the ordering matters for our volume ranking.

Output: results/plantmde_sanity_check.json
"""
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr

EX = Path("third_party/PlantMDE/example")
GREY = 70  # the notebook's background fill value


def load_example():
    rgb = cv2.cvtColor(cv2.imread(str(EX / "rgb" / "spinach_example.png")), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(EX / "depth" / "spinach_example.png"),
                    cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH).astype(np.float64) / 256.0
    valid = gt > 0
    return rgb, gt, valid


def main():
    rgb, gt, valid = load_example()
    print(f"spinach_example  rgb{rgb.shape}  GT range [{gt.min():.2f}, {gt.max():.2f}]  "
          f"valid {valid.sum()} px ({valid.mean()*100:.0f}%)")

    from volume_estimator.depth.plantmde import PlantMDEBackend
    backend = PlantMDEBackend()
    ok, msg = backend.is_available()
    if not ok:
        raise SystemExit(msg)

    # Background-suppressed input, exactly as the notebook builds it.
    rgb_masked = rgb.copy()
    rgb_masked[~valid] = GREY

    print("\nSweeping the two ambiguous conventions plus the background step.")
    print("`swapped` feeds the network R/B-swapped input, which is what the notebook does.")
    print(f"\n{'background':<14}{'channels':<10}{'vs GT':>9}{'vs 1/GT':>10}"
           f"{'rho GT':>9}{'zero%':>8}")
    print("-" * 60)

    results = {}
    best = (None, -2.0)
    for bg_removed, swapped in itertools.product([True, False], [False, True]):
        img = rgb_masked if bg_removed else rgb
        # Our backend takes RGB and converts to BGR internally, so the network
        # sees true RGB. Pre-swapping here reproduces the notebook's convention.
        feed = img[..., ::-1].copy() if swapped else img
        pred = backend.get_depth(feed).astype(np.float64)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

        a = pred[valid]
        g = gt[valid]
        inv_g = 1.0 / np.clip(g, 1e-6, None)
        pe_d = pearsonr(a, g)[0]
        pe_i = pearsonr(a, inv_g)[0]
        sp_d = spearmanr(a, g).correlation
        zero = float((pred == 0).mean())

        key = f"bg_{'removed' if bg_removed else 'kept'}_ch_{'swapped' if swapped else 'rgb'}"
        results[key] = {"pearson_vs_gt": round(float(pe_d), 4),
                        "pearson_vs_inv_gt": round(float(pe_i), 4),
                        "spearman_vs_gt": round(float(sp_d), 4),
                        "pred_exact_zero_frac": round(zero, 4)}
        print(f"{'removed' if bg_removed else 'kept':<14}"
              f"{'swapped' if swapped else 'rgb':<10}{pe_d:>9.3f}{pe_i:>10.3f}"
              f"{sp_d:>9.3f}{zero*100:>7.1f}%")

        score = max(abs(pe_d), abs(pe_i))
        if score > best[1]:
            best = (key, score)

    print("-" * 60)
    print(f"\nStrongest agreement: {best[0]}  |correlation| = {best[1]:.3f}")
    verdict = ("integration OK - reproduces strong agreement on the authors' own example"
               if best[1] > 0.8 else
               "integration still SUSPECT - weak agreement under every convention tested")
    print(f"VERDICT: {verdict}")

    kept = results["bg_kept_ch_rgb"]
    removed = results["bg_removed_ch_rgb"]
    print(f"\nEffect of the background step alone (same channels):")
    print(f"  background KEPT    Pearson vs GT = {kept['pearson_vs_gt']:+.3f}")
    print(f"  background REMOVED Pearson vs GT = {removed['pearson_vs_gt']:+.3f}")
    print("  Our rig photos keep the background, so this row is the condition we ran under.")

    out = {"variants": results, "best_variant": best[0],
           "best_abs_correlation": round(best[1], 4), "verdict": verdict}
    json.dump(out, open("results/plantmde_sanity_check.json", "w"), indent=2)
    print("\nSaved results/plantmde_sanity_check.json")


if __name__ == "__main__":
    main()
