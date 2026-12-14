#!/usr/bin/env python3
"""Unified inventory of EVERY capture in this project, across all five sessions.

WHY THIS EXISTS
---------------
The data arrived in five separate sessions over ten weeks, each with its own
naming convention, its own directory layout and its own ground truth. Nothing so
far has described all of it in one place, so the paper cannot currently state
what the dataset *is*. Analyses have been written per batch, which is how the
n=15 pooling error happened (two strata on different volume scales, silently
merged). This script is the single source of truth for "what do we have".

It READS ONLY. It computes no image volume and it modifies no capture. The
frozen files of PREREGISTRATION §10 are not touched or imported.

CATEGORY SCHEME (five orthogonal axes -- see README of results/dataset/)
-----------------------------------------------------------------------
 A. subject_class  what the thing physically is
      crop | weed | ornamental | rigid_object
 B. environment    where and against what background
      field | indoor_board
 C. reference      which independent ground truth exists for it
      lidar_mesh, tape_hw, water_oz, rigid_dims  (a subject may have several)
 D. session        capture provenance, one protocol per session
      S1..S5
 E. tier           what the subject can actually be used FOR
      A  photo + scan + a reference independent of the scan  -> can validate
      B  photo + scan, scan is the only reference            -> can rank only
      C  incomplete pair (photo or scan missing)             -> descriptive only
      X  reconstruction failed / unusable

Writes results/dataset/inventory.{json,csv}.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np
import trimesh

OUT = Path("results/dataset")

# --------------------------------------------------------------------------
# Session definitions. Each entry says where the scans live, where the
# top-down photos live, and how a scan title maps to a photo.
# --------------------------------------------------------------------------

# S2 indoor pairing is taken from the 2026-08-10 WORKING_STATE table, which
# recorded it when the meshes were first isolated and verified visually
# (results/_diag_plant_crop.png). Scan dir -> photo file.
S2_PAIRS = {
    "2026_07_12_18_22_52": "Red Mandevilla 9 OZ.JPG",
    "2026_07_12_18_41_31": "Long 8 OZ .JPG",
    "2026_07_12_18_42_37": "Small Fake 2 8 OZ.JPG",
    "2026_07_12_18_43_40": "Small fake 1 8 OZ.JPG",
    "2026_07_12_18_44_37": "Small combined 16 OZ.JPG",
}

# Water-displacement ground truth, in fluid ounces, read off the photo filenames
# of the indoor set. This measures SOLID TISSUE volume, which is ~100x smaller
# than a canopy envelope -- it is a different physical quantity and must never
# be compared directly to a mesh volume. Kept because it is a true measurement.
OZ_TO_CM3 = 29.5735

# Rigid objects with tape-measured geometry: the only ambiguity-free targets.
RIGID = {
    "Largebox_39cmx27.5cmx21.5cm.jpeg": ("box_large", 39.0 * 27.5 * 21.5),
    "smallbox_20.9cmx13.5cmx11.5cm.jpeg": ("box_small", 20.9 * 13.5 * 11.5),
    "orange_8.72 OZ.jpeg": ("orange", 8.72 * OZ_TO_CM3),
}
RIGID_SCAN_TITLE = {"Big cardboardbox": "box_large", "small Cardbox": "box_small"}


def scan_title(d: Path) -> str | None:
    f = d / "info.json"
    if not f.exists():
        return None
    try:
        return json.load(open(f)).get("title")
    except Exception:
        return None


def mesh_stats(d: Path) -> dict:
    """Geometry facts about the scan's mesh. Cheap: loads vertices only."""
    obj = d / "export_refined.obj"
    if not obj.exists():
        obj = d / "export.obj"
    if not obj.exists():
        return {"mesh": None}
    try:
        m = trimesh.load(obj, force="mesh")
    except Exception as e:
        return {"mesh": obj.name, "mesh_error": str(e)[:80]}
    v = np.asarray(m.vertices)
    ext = v.max(0) - v.min(0) if len(v) else np.zeros(3)
    return {
        "mesh": obj.name,
        "n_vertices": int(len(v)),
        "n_faces": int(len(m.faces)),
        "watertight": bool(m.is_watertight),
        "n_components": int(len(m.split(only_watertight=False))),
        "extent_x_cm": round(float(ext[0]) * 100, 1),
        "extent_y_cm": round(float(ext[1]) * 100, 1),
        "extent_z_cm": round(float(ext[2]) * 100, 1),
    }


def n_frames(d: Path) -> int:
    return len(list(d.glob("frame_*.json")))


def started(d: Path) -> str | None:
    """Scan start time, from the directory name 2026_MM_DD_HH_MM_SS."""
    try:
        return dt.datetime.strptime(d.name, "%Y_%m_%d_%H_%M_%S").isoformat()
    except ValueError:
        return None


def rows() -> list[dict]:
    out: list[dict] = []

    # ---- S1: indoor ornamentals, June LiDAR session (no paired top-down photo)
    for d in sorted(Path("Main 3D scanner").glob("File_*/2026_*")):
        t = scan_title(d) or d.name
        nf = n_frames(d)
        out.append({
            "subject_id": f"S1-{len([r for r in out if r['session']=='S1'])+1:02d}",
            "session": "S1", "session_date": "2026-06-20",
            "subject_class": "ornamental", "environment": "indoor_board",
            "label": t, "scan_dir": str(d), "photo": None,
            "n_frames": nf, "scan_started": started(d),
            "reference": "lidar_mesh" if nf else "none",
            # The three 0-frame entries are TrueDepth captures, not orbit scans:
            # no per-frame poses means camera_focus isolation cannot run.
            "tier": "C" if nf else "X",
            "tier_reason": "no paired top-down photo" if nf
                           else "TrueDepth capture: 0 orbit frames, no poses",
            **mesh_stats(d),
        })

    # ---- S2: indoor ornamentals, July, paired top-down photos @100 cm
    base = Path("Fixed Height Images")
    for i, (dname, photo) in enumerate(sorted(S2_PAIRS.items()), 1):
        d = base / dname
        if not d.exists():
            continue
        p = base / photo
        oz = None
        for tok in photo.replace(".JPG", "").split():
            if tok.replace(".", "").isdigit():
                oz = float(tok)
        out.append({
            "subject_id": f"S2-{i:02d}", "session": "S2",
            "session_date": "2026-07-12",
            "subject_class": "ornamental", "environment": "indoor_board",
            "label": scan_title(d) or dname, "scan_dir": str(d),
            "photo": str(p) if p.exists() else None,
            "n_frames": n_frames(d), "scan_started": started(d),
            "water_oz": oz,
            "water_cm3": round(oz * OZ_TO_CM3, 1) if oz else None,
            "reference": "lidar_mesh+water_oz" if oz else "lidar_mesh",
            "tier": "A" if (p.exists() and oz) else "B",
            "tier_reason": "photo + scan + water displacement"
                           if (p.exists() and oz) else "photo + scan only",
            "camera_height_cm": 100,
            **mesh_stats(d),
        })

    # ---- S3: rigid known-geometry objects
    nd = base / "new dataset"
    seen_rigid = set()
    for d in sorted(nd.glob("2026_*")):
        t = scan_title(d) or d.name
        key = RIGID_SCAN_TITLE.get(t)
        photo = next((f for f, (k, _) in RIGID.items() if k == key), None)
        true_cm3 = next((v for f, (k, v) in RIGID.items() if k == key), None)
        seen_rigid.add(key)
        p = nd / photo if photo else None
        out.append({
            "subject_id": f"S3-{len(seen_rigid):02d}", "session": "S3",
            "session_date": "2026-07-14",
            "subject_class": "rigid_object", "environment": "indoor_board",
            "label": t, "scan_dir": str(d),
            "photo": str(p) if p and p.exists() else None,
            "n_frames": n_frames(d), "scan_started": started(d),
            "true_volume_cm3": round(true_cm3, 1) if true_cm3 else None,
            "reference": "lidar_mesh+rigid_dims" if true_cm3 else "lidar_mesh",
            "tier": "A" if (p and p.exists() and true_cm3) else "B",
            "tier_reason": "photo + scan + exact geometry",
            "camera_height_cm": 100,
            **mesh_stats(d),
        })
    # the orange has a photo and true volume but no scan
    for f, (k, v) in RIGID.items():
        if k in seen_rigid:
            continue
        p = nd / f
        out.append({
            "subject_id": f"S3-{len(seen_rigid)+1:02d}", "session": "S3",
            "session_date": "2026-07-14",
            "subject_class": "rigid_object", "environment": "indoor_board",
            "label": k, "scan_dir": None,
            "photo": str(p) if p.exists() else None,
            "true_volume_cm3": round(v, 1), "reference": "rigid_dims",
            "tier": "C", "tier_reason": "no LiDAR scan",
            "camera_height_cm": 100, "mesh": None,
        })
        seen_rigid.add(k)

    # ---- S4: field batch 1, 10 subjects, scans titled "plant N"
    d4 = Path("Real World data")
    for d in sorted((d4 / "3D").glob("2026_*")):
        t = (scan_title(d) or "").strip()
        num = "".join(c for c in t if c.isdigit())
        photo = None
        for ext in (".dng", ".jpg", ".DNG", ".JPG"):
            cand = d4 / f"Plant_{num}{ext}"
            if cand.exists():
                photo = cand
                break
        # "plant 1 random" was flagged 0817: 589 s photo-scan gap, sparse
        # sprawling canopy on gravel. Kept, flagged, never silently dropped.
        out.append({
            "subject_id": f"S4-P{int(num):02d}" if num else "S4-??",
            "session": "S4", "session_date": "2026-08-15",
            "subject_class": "crop", "environment": "field",
            "label": t, "scan_dir": str(d),
            "photo": str(photo) if photo else None,
            "n_frames": n_frames(d), "scan_started": started(d),
            "reference": "lidar_mesh",
            "tier": "B" if photo else "C",
            "tier_reason": "photo + scan; scan is the only reference"
                           if photo else "no paired photo",
            "camera_height_cm": 100,
            "flag": "SPRAWLING_ON_GRAVEL;589s_GAP" if "random" in t else "",
            **mesh_stats(d),
        })

    # ---- S5: field batch 2, 22 subjects, tape record attached
    d5 = Path("Real World data 2")
    try:
        import sys
        sys.path.insert(0, "experiments")
        from newdata_manifest import MEASURED  # tape record, single source
    except Exception:
        MEASURED = {}
    for d in sorted((d5 / "3D").glob("2026_*")):
        t = (scan_title(d) or "").strip()
        key = t.lower()
        kind = "weed" if key.startswith("weed") else "crop"
        num = "".join(c for c in t if c.isdigit())
        photo = None
        for ext in (".DNG", ".JPG", ".dng", ".jpg"):
            cand = d5 / f"{'Weed' if kind=='weed' else 'Plant'}_{num}{ext}"
            if cand.exists():
                photo = cand
                break
        m = MEASURED.get(key)
        h_cm = m[1] if m else 100
        tape_h = (m[2] + m[3]) / 2 if m else None
        wl, wh = (m[4], m[5]) if m else (None, None)
        tape_w = (wl + wh) / 2 if (wl is not None and wh is not None) else None
        out.append({
            "subject_id": f"S5-{'W' if kind=='weed' else 'P'}{int(num):02d}",
            "session": "S5", "session_date": "2026-08-22/23",
            "subject_class": kind, "environment": "field",
            "label": t, "scan_dir": str(d),
            "photo": str(photo) if photo else None,
            "n_frames": n_frames(d), "scan_started": started(d),
            "camera_height_cm": h_cm,
            "tape_height_cm": tape_h, "tape_width_cm": tape_w,
            "reference": "lidar_mesh+tape_hw" if tape_h is not None
                         else "lidar_mesh",
            "tier": "A" if (photo and tape_h is not None) else
                    ("B" if photo else "C"),
            "tier_reason": "photo + scan + independent tape record"
                           if (photo and tape_h is not None)
                           else "photo + scan only",
            "flag": (m[8] if m else ""),
            **mesh_stats(d),
        })
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rs = rows()
    json.dump(rs, open(OUT / "inventory.json", "w"), indent=1)
    cols: list[str] = []
    for r in rs:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(OUT / "inventory.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rs)

    print(f"{len(rs)} captures\n")
    for axis in ("session", "subject_class", "environment", "tier"):
        print(f"-- by {axis}")
        counts: dict = {}
        for r in rs:
            counts[r.get(axis)] = counts.get(r.get(axis), 0) + 1
        for k, v in sorted(counts.items(), key=lambda x: str(x[0])):
            print(f"     {str(k):16s} {v}")
    n_pair = sum(1 for r in rs if r.get("photo") and r.get("scan_dir"))
    print(f"\nphoto+scan pairs: {n_pair}")
    print(f"watertight meshes: {sum(1 for r in rs if r.get('watertight'))}"
          f" / {sum(1 for r in rs if r.get('mesh'))}")
    print(f"wrote {OUT}/inventory.json and .csv")


if __name__ == "__main__":
    main()
