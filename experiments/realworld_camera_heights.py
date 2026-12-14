#!/usr/bin/env python3
"""Real World data: recover the EXACT camera height of every scan frame.

The 10 uploaded top-down photos (`Plant_*.dng/jpg`) carry no camera height --
iPhone EXIF has focal length but no SubjectDistance -- so their rig height is
unknown from metadata alone. The LiDAR scans, however, do carry it: 3D Scanner
App writes `cameraPoseARFrame` per frame in ARKit world, which is
gravity-aligned, so +Y is up by construction (same fact `mesh_plant_volume.py`
relies on). Combine that with the mesh's ground plane and every scan frame
becomes a plant image with a KNOWN metric camera height and KNOWN intrinsics.

Per frame we report:
  * height  -- camera Y above the scan's ground plane, metres
  * tilt    -- angle of the view axis from straight down (nadir), degrees
  * offset  -- how far the view ray hits the ground from the plant centre

Near-nadir frames (low tilt, small offset) are the ones that match the
frozen pipeline's top-down capture geometry, and they arrive with the scale
label the pipeline's RIG_HEIGHT_M constant otherwise has to assume.

Writes results/realworld/camera_heights.{json,csv}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from mesh_reference_volume import fit_ground_plane

ROOT = Path("Real World data/3D")
OUT = Path("results/realworld")
UP = np.array([0.0, 1.0, 0.0])
NADIR = np.array([0.0, -1.0, 0.0])
MIN_H = 0.02        # below 2 cm above the floor is bare ground
CROP_R = 0.45       # plant-centre search radius, matches mesh_plant_volume


def frame_geometry(scan_dir: Path):
    """Camera position and view direction for every frame, in ARKit world."""
    out = []
    for f in sorted(scan_dir.glob("frame_*.json")):
        try:
            j = json.load(open(f))
            M = np.array(j["cameraPoseARFrame"], dtype=float).reshape(4, 4)
        except (KeyError, ValueError, json.JSONDecodeError, OSError):
            continue
        C = M[:3, 3]            # camera centre, world
        d = -M[:3, 2]           # ARKit cameras look down their own -Z
        d = d / (np.linalg.norm(d) + 1e-12)
        K = j.get("intrinsics")
        out.append({
            "frame": f.stem,
            "jpg": str(f.with_suffix(".jpg")),
            "C": C,
            "d": d,
            "fx": float(K[0]) if K else float("nan"),
            "cx": float(K[2]) if K else float("nan"),
            "cy": float(K[5]) if K else float("nan"),
        })
    return out


def ground_hit(C, d, y0, max_t=5.0):
    """Where the view axis meets the ground plane Y = y0."""
    if abs(d[1]) < 1e-6:
        return None
    t = (y0 - C[1]) / d[1]
    if t <= 0 or t > max_t:
        return None
    return C + t * d


def plant_centre(mesh_v, y0, frames):
    """Ground point the operator orbited, else the centroid of raised vertices."""
    hits = [h for h in (ground_hit(f["C"], f["d"], y0) for f in frames) if h is not None]
    if hits:
        return np.median(np.array(hits), axis=0)[[0, 2]], "camera_focus"
    h = mesh_v[:, 1] - y0
    return mesh_v[h > MIN_H][:, [0, 2]].mean(axis=0), "centroid_fallback"


def analyse(scan_dir: Path):
    obj = scan_dir / "export_refined.obj"
    if not obj.exists():
        obj = scan_dir / "export.obj"
    mesh = trimesh.load(obj, force="mesh")
    v = np.asarray(mesh.vertices)

    nrm, p0, inl = fit_ground_plane(v)
    y0 = float(p0 @ UP)
    tilt_plane = float(np.degrees(np.arccos(np.clip(abs(nrm @ UP), 0, 1))))

    frames = frame_geometry(scan_dir)
    if not frames:
        return None
    centre, how = plant_centre(v, y0, frames)

    # plant top, so we can report height above the canopy as well as the ground
    h = v[:, 1] - y0
    near = (np.linalg.norm(v[:, [0, 2]] - centre, axis=1) < CROP_R) & (h > MIN_H)
    top_h = float(np.percentile(h[near], 99)) if near.sum() > 50 else 0.0

    rows = []
    for f in frames:
        hit = ground_hit(f["C"], f["d"], y0)
        off = float(np.linalg.norm(hit[[0, 2]] - centre)) if hit is not None else float("nan")
        rows.append({
            "frame": f["frame"],
            "jpg": f["jpg"],
            "cam_height_m": round(float(f["C"][1] - y0), 4),
            "tilt_from_nadir_deg": round(float(np.degrees(
                np.arccos(np.clip(f["d"] @ NADIR, -1, 1)))), 2),
            "ground_offset_m": round(off, 4) if off == off else None,
            "fx_px": round(f["fx"], 2),
        })

    title = json.load(open(scan_dir / "info.json")).get("title", "?")
    return {
        "scan": scan_dir.name,
        "title": title,
        "n_frames": len(rows),
        "ground_y0": round(y0, 4),
        "ground_plane_tilt_deg": round(tilt_plane, 2),
        "ground_inlier_frac": round(inl / len(v), 3),
        "plant_centre_xz": [round(float(c), 4) for c in centre],
        "centre_method": how,
        "canopy_top_m": round(top_h, 4),
        "frames": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scans = sorted(p for p in ROOT.iterdir() if p.is_dir())
    results = [r for r in (analyse(d) for d in scans) if r]

    print(f"{'scan':<22}{'title':<16}{'n':>4}{'tilt':>6}{'canopy':>8}"
          f"{'h_min':>8}{'h_med':>8}{'h_max':>8}   best near-nadir frame")
    print("-" * 108)
    for r in results:
        hs = np.array([f["cam_height_m"] for f in r["frames"]])
        best = min(r["frames"], key=lambda f: (f["tilt_from_nadir_deg"],
                                               f["ground_offset_m"] or 9))
        print(f"{r['scan']:<22}{r['title']:<16}{r['n_frames']:>4}"
              f"{r['ground_plane_tilt_deg']:>6.1f}{r['canopy_top_m']*100:>7.1f}cm"
              f"{hs.min():>8.2f}{np.median(hs):>8.2f}{hs.max():>8.2f}"
              f"   {best['frame']} tilt={best['tilt_from_nadir_deg']:.0f}deg "
              f"h={best['cam_height_m']:.2f}m")

    json.dump(results, open(OUT / "camera_heights.json", "w"), indent=2)
    with open(OUT / "camera_heights.csv", "w") as fh:
        fh.write("scan,title,frame,jpg,cam_height_m,tilt_from_nadir_deg,"
                 "ground_offset_m,fx_px,canopy_top_m\n")
        for r in results:
            for f in r["frames"]:
                fh.write(f"{r['scan']},{r['title']},{f['frame']},{f['jpg']},"
                         f"{f['cam_height_m']},{f['tilt_from_nadir_deg']},"
                         f"{f['ground_offset_m']},{f['fx_px']},{r['canopy_top_m']}\n")
    print(f"\nSaved -> {OUT}/camera_heights.json, camera_heights.csv")


if __name__ == "__main__":
    main()
