#!/usr/bin/env python3
"""TRACK 2: multi-view geometry, scored against the same LiDAR reference.

Route 1 of the 2026-08-29 field diagnosis, tested rather than asserted. The
diagnosis argued that monocular depth cannot work at this geometry because its
noise floor (~5 cm) is half the canopy signal (~10 cm), and named multi-view
stereo from the robot's own motion as the fix that needs no new sensor. That
claim has been sitting in the write-up unmeasured. This measures it.

WHY IT IS A SEPARATE TRACK. Every Track 1 stack consumes ONE photograph. This
consumes twelve views and the camera poses that relate them. That is a different
input, not a better method on the same input, and merging the two tables would
be dishonest. They share a reference and a calibration protocol so the numbers
sit on the same scale, and the `n_views` column is what separates them.

WHAT THE COMPARISON IS FAIR ABOUT
  - identical reference (LiDAR height field, `heightfield_L`)
  - identical volume operator on both sides: 1 cm cells, heights above the local
    ground, MIN_H = 2 cm, within CROP_R = 45 cm of the centre. So this measures
    GEOMETRY, not a difference in how volume is defined.
  - identical leave-one-out scale calibration in benchmark_metrics.

WHAT IT ASSUMES, STATED PLAINLY
  - ARKit camera poses stand in for robot odometry. A field robot has wheel
    encoders and an IMU, so this is a fair proxy, but it IS an assumption: a
    pose-free version would need SfM over the same frames, which would add its
    own failure modes. The paper must not claim pose-free operation.
  - The LiDAR mesh is NOT used anywhere in the estimate -- not for ground, not
    for the centre, not for the crop radius. Ground and centre come from the
    camera trajectory and the sweep itself. The reference therefore stays
    independent of the thing it scores.

Writes results/benchmark/track2_mvs.{json,csv}.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import mvs_planesweep as mvs

OUT = Path("results/benchmark")


def main(limit=None) -> None:
    inv = json.load(open("results/dataset/inventory.json"))
    ops = {r["subject_id"]: r for r in
           json.load(open("results/dataset/volume_operators.json"))}

    subs = [r for r in inv
            if r.get("scan_dir") and r.get("tier") != "X"
            and r["subject_class"] in ("crop", "weed", "ornamental")
            and ops.get(r["subject_id"], {}).get("heightfield_L")]
    if limit:
        subs = subs[:limit]
    print(f"{len(subs)} scanned subjects for multi-view\n", flush=True)

    rows = []
    for n, r in enumerate(subs, 1):
        sid = r["subject_id"]
        t0 = time.time()
        rec = {"subject_id": sid, "session": r["session"], "label": r["label"],
               "subject_class": r["subject_class"], "environment": r["environment"],
               "ref_heightfield_L": ops[sid]["heightfield_L"],
               "ref_tilt_deg": ops[sid].get("tilt_deg")}
        try:
            res, h, _grid = mvs.solve(Path(r["scan_dir"]))
            rec.update({f"mvs_{k}": v for k, v in res.items()})
            rec["raw_MVS-PLANESWEEP"] = round(res["volume_L"], 6)
        except Exception as e:
            rec["raw_MVS-PLANESWEEP"] = None
            rec["err_mvs"] = f"{type(e).__name__}:{str(e)[:90]}"
            traceback.print_exc()
        rows.append(rec)
        print(f"  [{n:2d}/{len(subs)}] {sid:8s} {r['label'][:18]:20s} "
              f"ref={rec['ref_heightfield_L']:8.3f} "
              f"mvs={rec.get('raw_MVS-PLANESWEEP')} "
              f"trust={rec.get('mvs_trusted_frac')} ({time.time()-t0:.0f}s)",
              flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(OUT / "track2_mvs.json", "w"), indent=1)

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT / "track2_mvs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    got = [r for r in rows if r.get("raw_MVS-PLANESWEEP")]
    if len(got) >= 5:
        from scipy.stats import spearmanr
        x = [r["raw_MVS-PLANESWEEP"] for r in got]
        y = [r["ref_heightfield_L"] for r in got]
        fld = [r for r in got if r["environment"] == "field"]
        print(f"\nall n={len(got)}  rho={spearmanr(x, y).correlation:+.3f}")
        if len(fld) >= 5:
            print(f"field n={len(fld)}  rho="
                  f"{spearmanr([r['raw_MVS-PLANESWEEP'] for r in fld], [r['ref_heightfield_L'] for r in fld]).correlation:+.3f}")
    print(f"\n{len(rows)} subjects -> {OUT}/track2_mvs.{{json,csv}}")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
