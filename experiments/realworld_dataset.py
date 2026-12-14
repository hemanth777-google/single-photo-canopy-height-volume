#!/usr/bin/env python3
"""Build the known-camera-height training/scaling set from `Real World data`.

WHY THIS EXISTS
The 10 uploaded top-down photos carry no camera height (iPhone EXIF has focal
length but no SubjectDistance), so their rig height is unknown from metadata.
The paired LiDAR scans do carry it: every frame has `cameraPoseARFrame` in
ARKit world, which is gravity-aligned (+Y up), plus true `intrinsics`. So each
scan frame is a plant image with a KNOWN metric camera height -- exactly the
scale label the frozen pipeline's RIG_HEIGHT_M constant otherwise assumes.

GROUND PLANE -- deliberately not RANSAC alone.
`mesh_reference_volume.fit_ground_plane` latches onto the wrong surface on
3 of these 10 scans (plant 9 is 25.9 deg off vertical and 21 cm off in height).
Camera height is measured relative to that plane, so a bad fit corrupts the
label. Since ARKit is gravity-aligned we already know up = +Y exactly, and only
the OFFSET needs estimating. We take it from the floor RING around the plant --
the same idea as `support_surface_anchor.py` -- which is robust to the plant,
walls and clutter that mislead a global plane fit.

Outputs results/realworld/dataset.{json,csv} and prints the selected set.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

from mesh_reference_volume import fit_ground_plane, M3_TO_L

ROOT = Path("Real World data/3D")
PHOTOS = Path("Real World data")
OUT = Path("results/realworld")
UP = np.array([0.0, 1.0, 0.0])
NADIR = np.array([0.0, -1.0, 0.0])

MIN_H = 0.02        # below 2 cm above the floor is bare ground
CELL_M = 0.01       # 1 cm grid, matches mesh vertex density
CROP_R = 0.45       # plant crop radius (mesh_plant_volume convention)
RING = (0.55, 1.10)  # floor annulus used for the ground offset

# selection thresholds for a usable known-height top-down frame
MAX_FRAME_TILT = 8.0    # deg from nadir
MAX_GROUND_TILT = 4.0   # deg, RANSAC-vs-+Y agreement as a scan QC signal
MAX_Y0_DISAGREE = 0.03  # m, ring estimate vs RANSAC


def poses(scan_dir: Path):
    out = []
    for f in sorted(scan_dir.glob("frame_*.json")):
        try:
            j = json.load(open(f))
            M = np.array(j["cameraPoseARFrame"], dtype=float).reshape(4, 4)
        except (KeyError, ValueError, json.JSONDecodeError, OSError):
            continue
        d = -M[:3, 2]
        K = j.get("intrinsics") or [np.nan] * 9
        out.append({"frame": f.stem, "jpg": f.with_suffix(".jpg"),
                    "C": M[:3, 3], "d": d / (np.linalg.norm(d) + 1e-12),
                    "fx": float(K[0]), "cx": float(K[2]), "cy": float(K[5])})
    return out


def ray_ground(C, d, y0, max_t=5.0):
    if abs(d[1]) < 1e-6:
        return None
    t = (y0 - C[1]) / d[1]
    return None if (t <= 0 or t > max_t) else C + t * d


def robust_ground(v, frames):
    """Ground offset along +Y from the floor ring around the plant.

    Bootstrap with the densest horizontal layer (the floor is the biggest flat
    slab in a room scan), locate the plant from the orbit centre, then take the
    ring median. One refinement pass is enough -- the centre moves <1 cm after.
    """
    hist, edges = np.histogram(v[:, 1], bins=200)
    y0 = float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2)

    centre = None
    for _ in range(2):
        hits = [h for h in (ray_ground(f["C"], f["d"], y0) for f in frames)
                if h is not None]
        if hits:
            centre = np.median(np.array(hits), axis=0)[[0, 2]]
        else:
            h = v[:, 1] - y0
            sel = v[h > MIN_H]
            centre = sel[:, [0, 2]].mean(axis=0) if len(sel) else v[:, [0, 2]].mean(axis=0)
        r = np.linalg.norm(v[:, [0, 2]] - centre, axis=1)
        ring = (r > RING[0]) & (r < RING[1])
        if ring.sum() >= 200:
            y0 = float(np.median(v[ring, 1]))
    return y0, centre


def plant_volume(v, y0, centre):
    """Plant-only height-field volume, same recipe as mesh_plant_volume.py."""
    h = v[:, 1] - y0
    xz = v[:, [0, 2]]
    near = (np.linalg.norm(xz - centre, axis=1) < CROP_R) & (h > MIN_H)
    if near.sum() < 50:
        return None
    p, ph = xz[near], h[near]
    lo = p.min(axis=0)
    nx, nz = (np.ceil((p.max(axis=0) - lo) / CELL_M).astype(int) + 1)
    ix = np.clip(((p[:, 0] - lo[0]) / CELL_M).astype(int), 0, nx - 1)
    iz = np.clip(((p[:, 1] - lo[1]) / CELL_M).astype(int), 0, nz - 1)
    top = np.full(nx * nz, -np.inf)
    np.maximum.at(top, ix * nz + iz, ph)
    top = top.reshape(nx, nz)
    occ = np.isfinite(top)
    lab, n = ndimage.label(ndimage.binary_closing(occ, np.ones((3, 3))))
    cx = int(np.clip((centre[0] - lo[0]) / CELL_M, 0, nx - 1))
    cz = int(np.clip((centre[1] - lo[1]) / CELL_M, 0, nz - 1))
    keep = int(lab[cx, cz])
    if keep == 0:
        keep = 1 + int(np.argmax(ndimage.sum(occ, lab, range(1, n + 1))))
    plant = occ & (lab == keep)
    hs = np.clip(top[plant], 0, None)
    return {
        "lidar_plant_L": round(float(hs.sum() * CELL_M ** 2) * M3_TO_L, 3),
        "footprint_cm2": round(float(plant.sum() * CELL_M ** 2) * 1e4, 1),
        "mean_h_cm": round(float(hs.mean()) * 100, 1),
        "max_h_cm": round(float(hs.max()) * 100, 1),
    }


def photo_for(idx: int):
    for ext in (".dng", ".jpg", ".JPG", ".DNG"):
        p = PHOTOS / f"Plant_{idx}{ext}"
        if p.exists():
            return str(p)
    return None


def analyse(scan_dir: Path):
    obj = scan_dir / "export_refined.obj"
    if not obj.exists():
        obj = scan_dir / "export.obj"
    v = np.asarray(trimesh.load(obj, force="mesh").vertices)
    frames = poses(scan_dir)
    if not frames:
        return None

    y0, centre = robust_ground(v, frames)
    nrm, p0, inl = fit_ground_plane(v)
    tilt = float(np.degrees(np.arccos(np.clip(abs(nrm @ UP), 0, 1))))
    disagree = abs(y0 - float(p0 @ UP))

    info = json.load(open(scan_dir / "info.json"))
    title = info.get("title", "?")
    idx = int("".join(c for c in title if c.isdigit()) or 0)

    rows = []
    for f in frames:
        hit = ray_ground(f["C"], f["d"], y0)
        off = float(np.linalg.norm(hit[[0, 2]] - centre)) if hit is not None else None
        rows.append({
            "frame": f["frame"],
            "jpg": str(f["jpg"]),
            "cam_height_m": round(float(f["C"][1] - y0), 4),
            "tilt_deg": round(float(np.degrees(np.arccos(np.clip(f["d"] @ NADIR, -1, 1)))), 2),
            "ground_offset_m": round(off, 4) if off is not None else None,
            "fx_px": round(f["fx"], 2), "cx": round(f["cx"], 1), "cy": round(f["cy"], 1),
        })

    vol = plant_volume(v, y0, centre) or {}
    good = [r for r in rows if r["tilt_deg"] <= MAX_FRAME_TILT]
    good.sort(key=lambda r: (r["tilt_deg"], r["ground_offset_m"] or 9))
    usable = (tilt <= MAX_GROUND_TILT and disagree <= MAX_Y0_DISAGREE and bool(good))

    return {
        "plant": idx, "title": title, "scan": scan_dir.name,
        "photo": photo_for(idx),
        "ground_y0": round(y0, 4),
        "ransac_tilt_deg": round(tilt, 2),
        "y0_disagreement_m": round(disagree, 4),
        "ground_inlier_frac": round(inl / len(v), 3),
        "plant_centre_xz": [round(float(c), 4) for c in centre],
        "n_frames": len(rows), "n_nadir_frames": len(good),
        "usable": bool(usable),
        "reject_reason": None if usable else (
            "ground plane unreliable" if (tilt > MAX_GROUND_TILT or disagree > MAX_Y0_DISAGREE)
            else "no near-nadir frame"),
        **vol,
        "best_frames": good[:5],
        "frames": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = [r for r in (analyse(d) for d in sorted(ROOT.iterdir()) if d.is_dir()) if r]
    res.sort(key=lambda r: r["plant"])

    print("ALL 10 PLANTS")
    print(f"{'#':>3} {'scan':<22}{'gnd_tilt':>9}{'y0_dis':>8}{'nadir':>7}"
          f"{'lidar_L':>9}{'mean_h':>8}{'best_h':>8}{'tilt':>6}  {'':<4}reason")
    print("-" * 104)
    for r in res:
        b = r["best_frames"][0] if r["best_frames"] else None
        print(f"{r['plant']:>3} {r['scan']:<22}{r['ransac_tilt_deg']:>8.1f}d"
              f"{r['y0_disagreement_m']*100:>7.1f}c{r['n_nadir_frames']:>7}"
              f"{r.get('lidar_plant_L', float('nan')):>9.2f}"
              f"{r.get('mean_h_cm', float('nan')):>7.1f}c"
              f"{(b['cam_height_m'] if b else float('nan')):>8.2f}"
              f"{(b['tilt_deg'] if b else float('nan')):>6.1f}"
              f"  {'OK  ' if r['usable'] else 'DROP'}"
              f"{'' if r['usable'] else ' ' + r['reject_reason']}")

    sel = [r for r in res if r["usable"]]
    sel.sort(key=lambda r: (r["ransac_tilt_deg"], r["best_frames"][0]["tilt_deg"]))
    five = sorted(sel[:5], key=lambda r: r["plant"])

    print(f"\nSELECTED {len(five)} known-camera-height images "
          f"(from {len(sel)} usable of {len(res)}):")
    print(f"{'#':>3} {'frame image':<52}{'TRUE h':>8}{'tilt':>6}{'fx':>9}{'lidar_L':>9}")
    print("-" * 88)
    for r in five:
        b = r["best_frames"][0]
        print(f"{r['plant']:>3} {b['jpg']:<52}{b['cam_height_m']:>8.3f}"
              f"{b['tilt_deg']:>6.1f}{b['fx_px']:>9.1f}{r['lidar_plant_L']:>9.2f}")

    for r in res:
        r["selected"] = r in five
    json.dump(res, open(OUT / "dataset.json", "w"), indent=2)
    with open(OUT / "dataset.csv", "w") as fh:
        fh.write("plant,scan,photo,selected,usable,frame,jpg,cam_height_m,tilt_deg,"
                 "fx_px,cx,cy,lidar_plant_L,mean_h_cm,footprint_cm2\n")
        for r in res:
            for b in r["best_frames"]:
                fh.write(f"{r['plant']},{r['scan']},{r['photo']},{r['selected']},"
                         f"{r['usable']},{b['frame']},{b['jpg']},{b['cam_height_m']},"
                         f"{b['tilt_deg']},{b['fx_px']},{b['cx']},{b['cy']},"
                         f"{r.get('lidar_plant_L')},{r.get('mean_h_cm')},"
                         f"{r.get('footprint_cm2')}\n")
    print(f"\nSaved -> {OUT}/dataset.json, dataset.csv")


if __name__ == "__main__":
    main()
