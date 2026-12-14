#!/usr/bin/env python3
"""STEP 1 of the confirmatory analysis: the LiDAR reference for the 22 new subjects.

PREREGISTRATION §6 fixes the order of operations, and this script is step 1-2 of
it: compute the full reference set, sanity-check it against physical plausibility,
freeze it, and only THEN let an image volume exist. Nothing here reads a photo.
The justification (§6.1) is the 2026-08-10 experience, where an inverted ground
normal produced a 68.5 cm "canopy height" for a small potted plant. That was
found by asking whether the reference was physically credible ON ITS OWN, not by
noticing a bad ratio -- which is only possible if the reference is computed and
interrogated before any image volume is available to rationalise it against.

WHAT IS NEW HERE, AND WHY IT MATTERS. The pilot had no independent measurement of
the plants, so "physical plausibility" meant one researcher's judgement about
whether 68 cm was credible. This batch has Hemanth's tape record -- height and
canopy width for every subject, measured in the field at capture time. That turns
the plausibility check from a judgement into a MEASUREMENT: the reference can be
regressed against a physically independent instrument before it is ever used.

THE CROP RADIUS IS THE LIVE QUESTION. `mesh_plant_volume.CROP_R` is 0.45 m,
i.e. a 0.90 m diameter disc around the orbit centre, and it was set on five
indoor pot plants. The tape record says five of the new subjects are WIDER than
that (Plant 2 at 100-110 cm, Plant 8, Plant 5, Weed 6, Weed 11), with four more
inside 75-90 cm. Running the frozen default would truncate exactly the largest
subjects, compressing the dynamic range the ordinal test depends on, and it would
do so silently. So the reference is computed across the whole pre-specified §5
sweep, `crop_R` in {0.30, 0.35, 0.45, 0.60} m, and the operating point is argued
from the tape measurements -- an instrument that knows nothing about either the
image pipeline or the ranking.

`mesh_plant_volume.py` is frozen (§10) so this IMPORTS it and sets the module
constant per run rather than editing the file; the file's hash is unchanged.
Setting a pre-specified sweep value is exactly what S5 asks for.

Writes results/newdata/reference.{json,csv} and prints the plausibility audit.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import trimesh

import mesh_plant_volume as mpv

MANIFEST = Path("results/newdata/manifest.json")
OUT = Path("results/newdata")

CROP_SWEEP = [0.30, 0.35, 0.45, 0.60]      # PREREGISTRATION §5, frozen range
CROP_FROZEN = 0.45                          # the pilot default


def equiv_diameter_cm(footprint_cm2: float) -> float:
    """Diameter of the circle with the same area as the measured footprint."""
    return 2.0 * math.sqrt(footprint_cm2 / math.pi)


def audit(row: dict, s: dict) -> list[str]:
    """E2-style flags, judged from the mesh and the tape record ALONE.

    §3.3 permits exclusion only on evidence available before the image volume
    exists. Everything used here -- mesh geometry, ARKit ground fit, and the
    field tape record -- satisfies that.
    """
    f = []
    if row["select"] != "camera_focus":
        f.append("NO_ORBIT_CENTRE")
    if row["plane_tilt_deg"] > 5.0:
        f.append(f"GROUND_TILT_{row['plane_tilt_deg']:.1f}DEG")
    if row["ground_inlier_frac"] < 0.10:
        f.append("WEAK_GROUND_FIT")
    if row["n_vertices_used"] < 200:
        f.append("SPARSE_BLOB")
    # Physical cross-checks against the tape, both directions.
    if s["plant_h_mid_cm"] > 0:
        hr = row["plant_max_h_cm"] / s["plant_h_mid_cm"]
        if hr > 2.0:
            f.append(f"TALLER_THAN_TAPE_{hr:.1f}X")
        elif hr < 0.35:
            f.append(f"SHORTER_THAN_TAPE_{hr:.2f}X")
    return f


def main() -> None:
    subs = json.loads(MANIFEST.read_text())["subjects"]
    rows = []

    for s in subs:
        scan_dir = Path(s["scan_dir_assembled"])
        obj = scan_dir / "export_refined.obj"
        if not obj.exists():
            obj = scan_dir / "export.obj"
        mesh = trimesh.load(obj, force="mesh")

        per_crop = {}
        for r_m in CROP_SWEEP:
            mpv.CROP_R = r_m
            got = mpv.plant_heightfield(mesh, scan_dir)
            per_crop[f"{r_m:.2f}"] = got
        mpv.CROP_R = CROP_FROZEN               # leave the module as we found it

        base = per_crop[f"{CROP_FROZEN:.2f}"]
        if base is None:
            print(f"  !! {s['id']}: no plant blob at the frozen crop radius")
            continue

        wtape = s["w_mid_cm"]
        row = {
            "id": s["id"], "type": s["type"], "scan": scan_dir.name,
            "tape_h_cm": s["plant_h_mid_cm"], "tape_w_cm": wtape,
            "select": base["select"], "plane_tilt_deg": base["plane_tilt_deg"],
            "ground_inlier_frac": base["ground_inlier_frac"],
            "n_vertices_used": base["n_vertices_used"],
        }
        for r_m in CROP_SWEEP:
            g = per_crop[f"{r_m:.2f}"]
            k = f"{r_m:.2f}"
            row[f"L@{k}"] = g["plant_L"] if g else None
            row[f"foot@{k}"] = g["plant_footprint_cm2"] if g else None
            row[f"maxh@{k}"] = g["plant_max_h_cm"] if g else None
            row[f"dia@{k}"] = (round(equiv_diameter_cm(g["plant_footprint_cm2"]), 1)
                               if g else None)
        row["plant_L"] = row[f"L@{CROP_FROZEN:.2f}"]
        row["plant_max_h_cm"] = row[f"maxh@{CROP_FROZEN:.2f}"]
        row["plant_footprint_cm2"] = row[f"foot@{CROP_FROZEN:.2f}"]
        row["flags"] = ";".join(audit(base, s))
        rows.append(row)

    # ---------------------------------------------------------------- audit
    print("PHYSICAL PLAUSIBILITY AUDIT  (PREREGISTRATION §6.1)")
    print("The reference is checked against the field tape record, which is a")
    print("physically independent instrument. No image volume exists yet.\n")
    print(f"{'subject':10} {'tape h':>7} {'LiDAR h':>8} {'h ratio':>8} "
          f"{'tape w':>7} {'LiDAR d':>8} {'d ratio':>8}  flags")
    print("-" * 88)
    for r in rows:
        hr = r["plant_max_h_cm"] / r["tape_h_cm"] if r["tape_h_cm"] else float("nan")
        dia = equiv_diameter_cm(r["plant_footprint_cm2"])
        dr = dia / r["tape_w_cm"] if r["tape_w_cm"] else float("nan")
        print(f"{r['id']:10} {r['tape_h_cm']:>6.0f}c {r['plant_max_h_cm']:>7.1f}c "
              f"{hr:>8.2f} {(r['tape_w_cm'] or 0):>6.0f}c {dia:>7.1f}c {dr:>8.2f}  "
              f"{r['flags']}")

    # -------------------------------------------- choosing the operating point
    print("\n\nCROP RADIUS vs THE TAPE  (decided before any image volume exists)")
    print("A crop that truncates the plant shows up as a footprint diameter that")
    print("stops growing while the tape width keeps going.\n")
    print(f"{'crop_R':>7} {'median d/tape_w':>16} {'n clipped':>10} "
          f"{'total L':>10} {'L range':>10}")
    print("-" * 60)
    best = None
    for r_m in CROP_SWEEP:
        k = f"{r_m:.2f}"
        drs, clipped, Ls = [], 0, []
        for r in rows:
            if not r["tape_w_cm"] or r[f"dia@{k}"] is None:
                continue
            drs.append(r[f"dia@{k}"] / r["tape_w_cm"])
            # A blob whose diameter has hit the crop window is being cut off.
            if r[f"dia@{k}"] >= 2 * r_m * 100 * 0.95:
                clipped += 1
            Ls.append(r[f"L@{k}"])
        med = float(np.median(drs))
        spread = max(Ls) / min(Ls)
        print(f"{r_m:>7.2f} {med:>16.3f} {clipped:>10} {sum(Ls):>10.1f} "
              f"{spread:>9.1f}x")
        if best is None or clipped < best[1]:
            best = (r_m, clipped, med)

    print(f"\nFewest truncated subjects at crop_R = {best[0]:.2f} m "
          f"({best[1]} clipped, median diameter/tape width {best[2]:.3f}).")

    OUT.mkdir(parents=True, exist_ok=True)
    ref = OUT / "reference.json"
    ref.write_text(json.dumps(
        {"crop_sweep": CROP_SWEEP, "crop_frozen": CROP_FROZEN,
         "n": len(rows), "subjects": rows}, indent=2))
    with (OUT / "reference.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    h = hashlib.sha256(ref.read_bytes()).hexdigest()[:16]
    print(f"\n-> {ref}  SHA-256 {h}")
    print(f"-> {OUT / 'reference.csv'}")
    print("\nFREEZE THIS HASH before computing any image volume (PREREGISTRATION §6 step 2).")


if __name__ == "__main__":
    main()
