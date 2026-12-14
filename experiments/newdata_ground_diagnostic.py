#!/usr/bin/env python3
"""Why the frozen reference fails its plausibility gate on the 22 new subjects.

The §6.1 audit in `newdata_reference.py` came back bad: 8 of 22 scans have a
RANSAC ground plane tilted more than 5 deg off vertical (up to 21.2 deg), and the
resulting canopy heights disagree with the field tape record by factors from
0.20x to 2.54x. A reference that disagrees with a tape measure by 5x across the
set cannot grade anything, so the instrument is diagnosed here BEFORE any image
volume is computed.

TWO CANDIDATE GROUND ESTIMATES, one measurement to separate them:

  RANSAC          `mesh_plant_volume.ground_offset()` -- the frozen method. Fits
                  a plane to the whole mesh and takes its height. On the pilot's
                  five indoor scans the plane sat within 1.4 deg of +Y, so this
                  was safe. A field scan is not a room: it contains white plastic
                  mulch sheeting, raised beds and slopes, all of which are larger
                  and flatter than the soil around the plant, and RANSAC will
                  prefer them.

  RING            `realworld_dataset.robust_ground()` -- take up = +Y (ARKit is
                  gravity-aligned, so this is known a priori) and estimate only
                  the OFFSET, from the floor annulus 0.55-1.10 m around the
                  plant. Already validated on the 0817 field batch, where the
                  same RANSAC failure appeared on 3 of 10 scans.

The tape record decides between them. Canopy height is measured from the ground,
so a ground offset that is wrong by d puts every height out by d. Comparing each
candidate's canopy height against the tape height is therefore a direct test of
the ground estimate, using an instrument that knows nothing about either method.

Reads only meshes, ARKit poses and the tape record. Writes
results/newdata/ground_diagnostic.{json,csv}.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import trimesh

import mesh_plant_volume as mpv
from realworld_dataset import robust_ground

MANIFEST = Path("results/newdata/manifest.json")
OUT = Path("results/newdata")
MIN_H = 0.02
UP = np.array([0.0, 1.0, 0.0])


def frames_of(scan_dir: Path) -> list[dict]:
    """ARKit camera centres and view directions, as robust_ground expects."""
    out = []
    for f in sorted(scan_dir.glob("frame_*.json")):
        try:
            M = np.array(json.load(open(f))["cameraPoseARFrame"],
                         dtype=float).reshape(4, 4)
        except (KeyError, ValueError, OSError, json.JSONDecodeError):
            continue
        out.append({"C": M[:3, 3], "d": -M[:3, 2]})
    return out


def canopy_height(v: np.ndarray, y0: float, centre: np.ndarray,
                  crop: float = 0.45) -> float:
    """Max height above y0 inside the crop -- the quantity the tape measures."""
    h = v[:, 1] - y0
    near = (np.linalg.norm(v[:, [0, 2]] - centre, axis=1) < crop) & (h > MIN_H)
    return float(np.percentile(h[near], 99)) * 100 if near.sum() >= 50 else float("nan")


def main() -> None:
    subs = json.loads(MANIFEST.read_text())["subjects"]
    rows = []

    for s in subs:
        d = Path(s["scan_dir_assembled"])
        obj = d / "export_refined.obj"
        if not obj.exists():
            obj = d / "export.obj"
        v = np.asarray(trimesh.load(obj, force="mesh").vertices)
        frames = frames_of(d)

        # frozen: RANSAC plane over the whole mesh
        nrm, p0, inl = mpv.fit_ground_plane(v)
        y0_ransac = float(p0 @ UP)
        tilt = float(np.degrees(np.arccos(np.clip(abs(nrm @ UP), 0, 1))))

        # 0817 fix: +Y up, offset from the floor ring around the plant
        y0_ring, centre = robust_ground(v, frames)

        rows.append({
            "id": s["id"], "type": s["type"],
            "tape_h_cm": s["plant_h_mid_cm"],
            "tilt_deg": round(tilt, 2),
            "ransac_inlier_frac": round(inl / len(v), 3),
            "y0_ransac_m": round(y0_ransac, 4),
            "y0_ring_m": round(y0_ring, 4),
            "y0_disagree_cm": round((y0_ransac - y0_ring) * 100, 1),
            "h_ransac_cm": round(canopy_height(v, y0_ransac, centre), 1),
            "h_ring_cm": round(canopy_height(v, y0_ring, centre), 1),
        })

    for r in rows:
        t = r["tape_h_cm"]
        r["ratio_ransac"] = round(r["h_ransac_cm"] / t, 2) if t else None
        r["ratio_ring"] = round(r["h_ring_cm"] / t, 2) if t else None

    print("GROUND OFFSET: FROZEN RANSAC vs THE 0817 RING METHOD")
    print("Both judged against the field tape height. 1.00 is perfect.\n")
    print(f"{'subject':10} {'tilt':>6} {'y0 gap':>8} {'tape h':>7} "
          f"{'RANSAC h':>9} {'ratio':>6}   {'RING h':>8} {'ratio':>6}")
    print("-" * 76)
    for r in rows:
        print(f"{r['id']:10} {r['tilt_deg']:>5.1f}° {r['y0_disagree_cm']:>7.1f}c "
              f"{r['tape_h_cm']:>6.0f}c {r['h_ransac_cm']:>8.1f}c "
              f"{r['ratio_ransac']:>6.2f}   {r['h_ring_cm']:>7.1f}c "
              f"{r['ratio_ring']:>6.2f}")

    def score(key):
        v = np.array([r[key] for r in rows if r[key] is not None])
        return v

    a, b = score("ratio_ransac"), score("ratio_ring")
    print(f"\n{'':22}{'RANSAC (frozen)':>18}{'RING (0817)':>16}")
    print("-" * 56)
    for name, f in [("median ratio", np.median), ("mean |log2 error|",
                    lambda x: np.mean(np.abs(np.log2(x))))]:
        print(f"{name:22}{f(a):>18.3f}{f(b):>16.3f}")
    print(f"{'within 0.7-1.4x':22}{int(((a>=.7)&(a<=1.4)).sum()):>18}"
          f"{int(((b>=.7)&(b<=1.4)).sum()):>16}   of {len(a)}")
    print(f"{'worse than 2x out':22}{int(((a>2)|(a<0.5)).sum()):>18}"
          f"{int(((b>2)|(b<0.5)).sum()):>16}")
    print(f"{'spread (p90/p10)':22}"
          f"{np.percentile(a,90)/np.percentile(a,10):>18.2f}"
          f"{np.percentile(b,90)/np.percentile(b,10):>16.2f}")

    bad_tilt = [r["id"] for r in rows if r["tilt_deg"] > 5]
    print(f"\nscans whose RANSAC plane is >5° off gravity: {len(bad_tilt)} / {len(rows)}")
    print(f"  {bad_tilt}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ground_diagnostic.json").write_text(json.dumps(rows, indent=2))
    with (OUT / "ground_diagnostic.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {OUT/'ground_diagnostic.json'}, {OUT/'ground_diagnostic.csv'}")


if __name__ == "__main__":
    main()
