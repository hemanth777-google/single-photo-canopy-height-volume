#!/usr/bin/env python3
"""Validate the dense-surface correction on known objects (2026-10-18).

For each scanned object of exactly known size, the PLANT reference rule (45 cm crop around the camera focus, 2 cm
floor, 1 cm grid, tallest point per cell, central blob after one 3x3 closing, NO hole filling) is applied to
  vertex  mesh vertices (as the plant reference)      dense  points sampled on the mesh triangles every ~2 mm
and both are compared with the exact top-down height-field volume of the object:
  box L*B*H, upright cylinder pi r^2 H, sphere resting on the ground (5/3) pi r^3 (column under the top surface).
Writes results/appl/innov/reference_sampling_objects.json
"""
import json, math, os, sys
from pathlib import Path
import numpy as np, trimesh
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import mesh_plant_volume as mpv
from innov_reference_sampling import blob

mpv.CROP_R = 0.45


def expected_L(shape, L, B, H):
    if shape == "box":
        return L * B * H / 1000
    if shape == "cylinder":
        return math.pi * (L / 2) ** 2 * H / 1000
    if shape == "sphere":
        return 5 / 3 * math.pi * (L / 2) ** 3 / 1000
    return None


def objects():
    for o in json.load(open("results/appl/ko7_truth.json")):
        yield o["object"], o["shape"], o["hand_L_cm"], o["hand_B_cm"], o["hand_H_cm"], Path(o["scan_dir"])
    for o in json.load(open("results/appl/ko5_new_objects.json"))["truth"]:
        yield o["object"], o["shape"], o["true_L_cm"], o["true_B_cm"], o["true_H_cm"], Path("New 5 Objects") / o["object"]


def main():
    rows = []
    for name, shape, L, B, H, d in objects():
        exp = expected_L(shape, L, B, H)
        obj = d / "export_refined.obj"
        obj = obj if obj.exists() else d / "export.obj"
        if exp is None or not obj.exists():
            print("skip", name, shape, obj.exists()); continue
        mesh = trimesh.load(obj, force="mesh")
        v = np.asarray(mesh.vertices)
        y0, _, _ = mpv.ground_offset(v)
        focus, _ = mpv.camera_focus_point(d, y0)
        centre = focus[[0, 2]] if focus is not None else v[:, [0, 2]][(v[:, 1] - y0) > mpv.MIN_H].mean(0)
        a = blob(v[:, [0, 2]], v[:, 1] - y0, centre)
        pts, _ = trimesh.sample.sample_surface(mesh, int(min(8e6, mesh.area / 0.002 ** 2)), seed=2026)
        c = blob(pts[:, [0, 2]], pts[:, 1] - y0, centre, region=a["region"])
        r = {"object": name, "shape": shape, "expected_L": exp, "vertex_L": a["L"], "dense_L": c["L"],
             "coverage": a["fp_cm2"] / c["fp_cm2"], "vertex_ratio": a["L"] / exp, "dense_ratio": c["L"] / exp}
        rows.append(r)
        print(f"{name:28s} {shape:8s} expected {exp:7.2f} L  vertex {a['L']:7.2f} ({r['vertex_ratio']:.2f}x)  "
              f"dense {c['L']:7.2f} ({r['dense_ratio']:.2f}x)  coverage {r['coverage']:.2f}", flush=True)
    json.dump(rows, open("results/appl/innov/reference_sampling_objects.json", "w"), indent=1)
    for k in ("vertex_ratio", "dense_ratio"):
        x = np.array([r[k] for r in rows])
        print(k, "median %.2f  MdAPE %.1f%%" % (np.median(x), 100 * np.median(np.abs(x - 1))))


if __name__ == "__main__":
    main()
