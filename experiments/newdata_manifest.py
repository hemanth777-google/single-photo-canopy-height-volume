#!/usr/bin/env python3
"""Pair the 22 new subjects in `New 3D 2/` to their LiDAR scans, and attach the
tape-measured field record Hemanth supplied on 2026-08-24.

WHY THIS IS NOT A GUESS. The 0817 batch had to be paired by timestamp proximity
because the scan titles only said "plant 1..10". This batch is better: Hemanth
named the scans in the 3D Scanner app with the SAME names he gave the photos, so
each scan's `info.json` carries `title` = "plant 4", "Weed 9", etc. That is a
direct key, not an inference. Two independent checks confirm it:

  1. BIJECTION -- 22 photos, 22 scans, 22 distinct titles, no photo without a
     scan and no scan without a photo.
  2. TIME ORDER -- every scan starts AFTER its photo (gap 36 s .. 1555 s), and
     the photo order and the scan order are the same sequence apart from one
     adjacent swap (weed 3 / weed 4, photographed 57 s apart). A wrong mapping
     would have to survive both, which it does not.

So the pairing is recorded here as fact. The timestamp columns are kept in the
output so the check can be re-read rather than taken on trust.

THE MEASUREMENT TABLE is Hemanth's, tape-measured at capture time. It is a
SECOND ground truth, independent of the LiDAR mesh, and it does not share the
height-field reference's known failure mode (over-counting sparse sprawling
canopies -- the plant-1 finding of 0817). Canopy widths are recorded as ranges;
`w_lo_cm` / `w_hi_cm` keep the range and `w_mid_cm` is its midpoint.

⚠️ CAMERA HEIGHT IS NOT CONSTANT. 21 of 22 were shot at 100 cm; `Plant 4` was
shot at 122 cm. Volume goes as H^3, so Plant 4 alone carries a (1.22)^3 = 1.816x
inflation if it is run at the frozen RIG_HEIGHT_M = 1.0. It must be run at its
own height or excluded -- it cannot be silently pooled. See `h_cm`.

This script only READS metadata. It computes no image volume, in keeping with
PREREGISTRATION §5 (reference first, images second).

Writes results/newdata/manifest.{json,csv}.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
from pathlib import Path

from PIL import ExifTags, Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path("New 3D 2")
OUT = Path("results/newdata")
ASSEMBLED = Path("Real World data 2")

# iPhone 16 Pro Max main-camera native frame sizes, either orientation. Anything
# else has been cropped or edited, which invalidates the fx-from-width scaling
# the pipeline relies on (fx is calibrated as a FRACTION of full sensor width).
NATIVE_SIZES = {(6048, 8064), (8064, 6048), (5712, 4284), (4284, 5712)}

# Hemanth's field record, 2026-08-24.
#   id: (type, camera height cm, plant height cm lo, hi, canopy width top lo, hi,
#        canopy width side lo, hi, note)
MEASURED = {
    "weed 1":   ("weed",  100, 38, 38, 45, 55, 45, 55, ""),
    "weed 2":   ("weed",  100, 40, 40, 35, 45, 27, 37, ""),
    "plant 1":  ("plant", 100, 51, 51, 77, 87, 71, 81, ""),
    "plant 2":  ("plant", 100, 62, 62, 100, 110, 91, 101, ""),
    "plant 3":  ("plant", 100, 48, 48, 61, 71, 65, 75,
                 "small branch extends downward, widths read larger"),
    "plant 4":  ("plant", 122, 83, 83, 65, 75, 62, 72,
                 "CAPTURED AT 122 cm, not 100 cm"),
    "plant 5":  ("plant", 100, 90, 90, 84, 94, 84, 94, ""),
    "weed 3":   ("weed",  100, 66, 66, None, None, None, None,
                 "no canopy-width measurement recorded"),
    "weed 4":   ("weed",  100, 0, 10, 74, 84, 74, 84, ""),
    "weed 5":   ("weed",  100, 0, 10, 66, 76, 66, 76, ""),
    "plant 6":  ("plant", 100, 34, 34, 65, 75, 65, 75, ""),
    "plant 7":  ("plant", 100, 18, 18, 29, 39, 29, 39, ""),
    "plant 8":  ("plant", 100, 53, 53, 86, 96, 86, 96, ""),
    "plant 9":  ("plant", 100, 46, 46, 41, 51, 41, 51, ""),
    "plant 10": ("plant", 100, 45, 45, 67, 77, 67, 77, ""),
    "weed 6":   ("weed",  100, 39, 39, 83, 93, 83, 93, ""),
    "weed 7":   ("weed",  100, 35, 35, 62, 72, 62, 72, ""),
    "weed 8":   ("weed",  100, 25, 25, 48, 58, 48, 58, ""),
    "weed 9":   ("weed",  100, 10, 17, 63, 73, 63, 73, ""),
    "weed 10":  ("weed",  100, 18, 18, 56, 66, 56, 66, ""),
    "weed 11":  ("weed",  100, 15, 15, 82, 92, 82, 92, ""),
    "plant 11": ("plant", 100, 38, 38, 38, 48, 38, 48, ""),
}


def canon(name: str) -> str:
    """'Plant 2 + Light weed' -> 'plant 2'.  'Weed 10.DNG' -> 'weed 10'."""
    n = name.lower().replace("+ light weed", "").strip()
    m = re.match(r"(plant|weed)\s*(\d+)", n)
    return f"{m.group(1)} {int(m.group(2))}" if m else n


def photo_exif(path: Path) -> dict:
    with Image.open(path) as im:
        w, h = im.size
        ex = im.getexif()
        sub = {ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items()}
        top = {ExifTags.TAGS.get(k, k): v for k, v in ex.items()}
    return {
        "w": w,
        "h": h,
        "shot_at": sub.get("DateTimeOriginal") or top.get("DateTime"),
        "focal_mm": float(sub["FocalLength"]) if sub.get("FocalLength") else None,
        "model": top.get("Model"),
    }


def collect() -> list[dict]:
    photos, scans = {}, {}

    for p in ROOT.rglob("*"):
        if "3D Scanner" in str(p) or not p.is_file():
            continue
        if p.suffix.lower() in {".dng", ".jpg", ".jpeg"}:
            photos[canon(p.stem)] = p

    for info in ROOT.rglob("info.json"):
        d = json.loads(info.read_text())
        sess = info.parent.name
        # 16 of 22 sessions are SPLIT across the two Drive export parts with no
        # overlap, so a session's files live in two directories. Record both.
        scans.setdefault(canon(d["title"]), {"title": d["title"], "dirs": []})
        scans[canon(d["title"])].update(
            session=sess,
            verts=d.get("numVertices"),
            faces=d.get("numFaces"),
            frames=d.get("numImages"),
            device=d.get("device"),
        )

    for d in ROOT.rglob("3D Scanner app data 2/*"):
        if d.is_dir():
            for key, s in scans.items():
                if s.get("session") == d.name:
                    s["dirs"].append(str(d))

    assert set(photos) == set(scans), (
        f"NOT a bijection: photo-only={set(photos) - set(scans)} "
        f"scan-only={set(scans) - set(photos)}"
    )

    rows = []
    for key in sorted(photos, key=lambda k: (k.split()[0], int(k.split()[1]))):
        ex = photo_exif(photos[key])
        s = scans[key]
        shot = dt.datetime.strptime(ex["shot_at"], "%Y:%m:%d %H:%M:%S")
        started = dt.datetime.strptime(s["session"], "%Y_%m_%d_%H_%M_%S")
        typ, h_cm, ph_lo, ph_hi, wt_lo, wt_hi, ws_lo, ws_hi, note = MEASURED[key]

        flags = []
        if h_cm != 100:
            flags.append(f"CAMERA_HEIGHT_{h_cm}CM")
        if (ex["w"], ex["h"]) not in NATIVE_SIZES:
            flags.append("CROPPED_FRAME")
        if wt_lo is None:
            flags.append("NO_CANOPY_WIDTH")
        if "+ light weed" in photos[key].stem.lower():
            flags.append("MIXED_SUBJECT")
        if ph_lo != ph_hi:
            flags.append("HEIGHT_IS_A_RANGE")

        widths = [w for w in (wt_lo, wt_hi, ws_lo, ws_hi) if w is not None]
        # Paths in the assembled tree built by `newdata_assemble.py`. Analysis
        # code should read THESE, not the raw two-part export: 16 of 22 scan
        # sessions are split across the export parts, so a raw session directory
        # is missing roughly two thirds of its per-frame pose files.
        canon_id = f"{key.split()[0].capitalize()}_{key.split()[1]}"
        asm_photo = ASSEMBLED / (canon_id + photos[key].suffix.upper())
        asm_scan = ASSEMBLED / "3D" / s["session"]
        rows.append({
            "id": key,
            "type": typ,
            "photo": str(photos[key]),
            "photo_assembled": str(asm_photo),
            "scan_dir_assembled": str(asm_scan),
            "assembled": asm_photo.exists() and asm_scan.is_dir(),
            "photo_w": ex["w"],
            "photo_h": ex["h"],
            "photo_shot_at": shot.isoformat(sep=" "),
            "focal_mm": ex["focal_mm"],
            "camera": ex["model"],
            "scan_title": s["title"],
            "scan_session": s["session"],
            "scan_started_at": started.isoformat(sep=" "),
            "gap_s": int((started - shot).total_seconds()),
            "scan_verts": s["verts"],
            "scan_frames": s["frames"],
            "scan_dirs": ";".join(sorted(s["dirs"])),
            "scan_split_across_parts": len(s["dirs"]) > 1,
            "h_cm": h_cm,
            "plant_h_lo_cm": ph_lo,
            "plant_h_hi_cm": ph_hi,
            "plant_h_mid_cm": (ph_lo + ph_hi) / 2,
            "w_top_lo_cm": wt_lo,
            "w_top_hi_cm": wt_hi,
            "w_side_lo_cm": ws_lo,
            "w_side_hi_cm": ws_hi,
            "w_mid_cm": (sum(widths) / len(widths)) if widths else None,
            "h3_correction": round((h_cm / 100.0) ** 3, 4),
            "note": note,
            "flags": ";".join(flags),
        })
    return rows


def main() -> None:
    rows = collect()
    OUT.mkdir(parents=True, exist_ok=True)

    gaps = [r["gap_s"] for r in rows]
    by_photo = [r["id"] for r in sorted(rows, key=lambda r: r["photo_shot_at"])]
    by_scan = [r["id"] for r in sorted(rows, key=lambda r: r["scan_started_at"])]
    swaps = sum(a != b for a, b in zip(by_photo, by_scan))

    summary = {
        "n": len(rows),
        "n_plant": sum(r["type"] == "plant" for r in rows),
        "n_weed": sum(r["type"] == "weed" for r in rows),
        "bijection": True,
        "all_scans_after_photo": all(g > 0 for g in gaps),
        "gap_s_min": min(gaps),
        "gap_s_max": max(gaps),
        "order_positions_differing": swaps,
        "sessions_split_across_export_parts":
            sum(r["scan_split_across_parts"] for r in rows),
        "camera_heights_cm": sorted({r["h_cm"] for r in rows}),
        "n_at_100cm": sum(r["h_cm"] == 100 for r in rows),
        "flagged": {r["id"]: r["flags"] for r in rows if r["flags"]},
        "assembled_tree": str(ASSEMBLED),
        "n_assembled": sum(r["assembled"] for r in rows),
    }

    (OUT / "manifest.json").write_text(
        json.dumps({"summary": summary, "subjects": rows}, indent=2))
    with (OUT / "manifest.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"{summary['n']} subjects "
          f"({summary['n_plant']} plant / {summary['n_weed']} weed)")
    print(f"bijection photo<->scan : OK")
    print(f"scan always after photo: {summary['all_scans_after_photo']} "
          f"(gap {summary['gap_s_min']}-{summary['gap_s_max']} s)")
    print(f"order mismatch positions: {swaps} / {len(rows)}")
    print(f"camera heights present : {summary['camera_heights_cm']} "
          f"({summary['n_at_100cm']}/22 at 100 cm)")
    print(f"sessions split across export parts: "
          f"{summary['sessions_split_across_export_parts']}/22\n")
    print(f"{'id':10} {'type':6} {'H':>4} {'h_cm':>5} {'w_mid':>6} "
          f"{'verts':>6} {'gap':>6}  flags")
    for r in rows:
        print(f"{r['id']:10} {r['type']:6} {r['h_cm']:>4} "
              f"{r['plant_h_mid_cm']:>5.0f} "
              f"{(f'{r['w_mid_cm']:.0f}' if r['w_mid_cm'] else '--'):>6} "
              f"{r['scan_verts']:>6} {r['gap_s']:>5}s  {r['flags']}")
    print(f"\n-> {OUT}/manifest.json, {OUT}/manifest.csv")


if __name__ == "__main__":
    main()
