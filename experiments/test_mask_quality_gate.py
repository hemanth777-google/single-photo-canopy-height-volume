#!/usr/bin/env python3
"""Does the mask quality gate catch the failure it was written for?

A safety check that never fires is worthless, and one that fires on good input is
worse than nothing. So this tests both directions on real data:

  must PASS  the five plants under normal conditions, all three methods
  must FAIL  the HSV mask under the 1.3x white balance shift, which is the case
             where segmentation_robustness.py measured the ranking collapsing from
             1.000 to 0.000 while the pipeline happily printed a volume

Output: results/mask_quality_gate.json
"""
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruct_volume import load_image, segment_plant
from segment_plant_sam import find_support_and_objects, mask_quality, segment_plant_checked
from segmentation_robustness import p_wb, p_exposure, PERTURBATIONS
from fixed_height_pipeline import ROOT

RES_LONG = 1400


def small_of(path):
    bgr = load_image(str(path))
    s = RES_LONG / max(bgr.shape[:2])
    return cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)))


def main():
    plants = [(p.stem, small_of(p)) for p in sorted(ROOT.glob("*.JPG"))]
    results = {"pass_cases": [], "fail_cases": []}

    print("=" * 84)
    print("MUST PASS  five plants, normal conditions")
    print("=" * 84)
    print(f"{'plant':<24}{'method':<20}{'area%':>8}{'verdict':>10}  reasons")
    print("-" * 84)
    n_pass, n_pass_ok = 0, 0
    for name, bgr in plants:
        for method in ("hsv", "support_contrast", "sam2"):
            _m, info = segment_plant_checked(bgr, method=method, return_info=True)
            n_pass += 1
            n_pass_ok += int(info["ok"])
            results["pass_cases"].append({"plant": name, **info})
            print(f"{name:<24}{method:<20}{info['area_frac']*100:>7.2f}%"
                  f"{'PASS' if info['ok'] else 'FAIL':>10}  {'; '.join(info['reasons'])}")

    print("\n" + "=" * 84)
    print("MUST FAIL  the known catastrophic case: HSV under a 1.3x white balance shift")
    print("(segmentation_robustness.py: mask IoU 0.117, ranking 1.000 -> 0.000, silently)")
    print("=" * 84)
    print(f"{'plant':<24}{'area%':>8}{'verdict':>10}  reasons")
    print("-" * 84)
    n_fail, n_fail_caught = 0, 0
    for name, bgr in plants:
        shifted = p_wb(bgr, 1.3)
        board, _ = find_support_and_objects(shifted)
        mask = segment_plant(shifted)
        ok, reasons = mask_quality(mask, board)
        n_fail += 1
        n_fail_caught += int(not ok)
        results["fail_cases"].append({"plant": name, "ok": ok, "reasons": reasons,
                                      "area_frac": round(float(mask.mean()), 5)})
        print(f"{name:<24}{mask.mean()*100:>7.2f}%"
              f"{'PASS' if ok else 'CAUGHT':>10}  {'; '.join(reasons)}")

    print("\n" + "=" * 84)
    print(f"good masks accepted : {n_pass_ok}/{n_pass}")
    print(f"bad masks caught    : {n_fail_caught}/{n_fail}")
    verdict = ("gate works: accepts good masks and catches the known failure"
               if n_pass_ok == n_pass and n_fail_caught == n_fail else
               "gate is NOT yet reliable, see rows above")
    print(f"\n{verdict}")
    results["summary"] = {"good_accepted": f"{n_pass_ok}/{n_pass}",
                          "bad_caught": f"{n_fail_caught}/{n_fail}",
                          "verdict": verdict}
    json.dump(results, open("results/mask_quality_gate.json", "w"), indent=2)
    print("\nSaved results/mask_quality_gate.json")


if __name__ == "__main__":
    main()
