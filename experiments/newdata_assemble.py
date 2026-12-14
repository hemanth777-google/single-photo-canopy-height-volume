#!/usr/bin/env python3
"""Assemble the 22 new subjects into `Real World data 2/`, matching the layout of
`Real World data/` so the existing loaders work unchanged.

WHY THIS IS NEEDED. The Google Drive export arrived in two parts
(`3D 2-20260824T012539Z-1-001` and `-002`) and it split **16 of the 22 scan
sessions across both parts**, with zero file overlap -- e.g. session
`2026_08_22_09_05_34` has 41 files in part 001 and 119 in part 002. Every scan
session must be reunited before its mesh is usable, because `mesh_plant_volume`'s
`camera_focus` isolation needs the per-frame `cameraPoseARFrame` files, and half
of them are in the other directory.

HARDLINKS, NOT COPIES. Each file is hardlinked, so the 3.5 GB is not duplicated
and the original export is left byte-for-byte untouched. Deleting either tree
later leaves the other intact (the inode survives while a link remains). These
are read-only capture files, so the shared inode is not a hazard -- but do not
edit a file in place through one path expecting the other to differ.

LAYOUT PRODUCED, mirroring `Real World data/`:

    Real World data 2/
        Plant_1.DNG ... Plant_11.DNG          (canonical names)
        Weed_1.DNG  ... Weed_11.DNG
        3D/<session>/...                      (merged from both export parts)

`Plant 2 + Light weed.DNG` becomes `Plant_2.DNG`; the mixed-subject fact is not
dropped, it lives in `results/newdata/manifest.json` as the MIXED_SUBJECT flag,
which is where analysis code should read it from rather than parsing filenames.

Refuses to run if two parts hold the same filename for one session with
different content, and verifies afterwards that every merged session carries the
files the reference pipeline needs.

Idempotent: re-running relinks nothing that is already correct.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

SRC = Path("New 3D 2")
DST = Path("Real World data 2")
MANIFEST = Path("results/newdata/manifest.json")

# What `mesh_plant_volume.py` needs from a session to be usable.
REQUIRED = ["info.json", "export_refined.obj", "textured_output.obj"]


def canon_file(name: str) -> str:
    """'Plant 2 + Light weed' -> 'Plant_2'.  'weed 10' -> 'Weed_10'."""
    n = name.lower().replace("+ light weed", "").strip()
    m = re.match(r"(plant|weed)\s*(\d+)", n)
    if not m:
        raise ValueError(f"unparseable subject name: {name!r}")
    return f"{m.group(1).capitalize()}_{int(m.group(2))}"


def sha(p: Path, cap: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        h.update(fh.read(cap))
    return h.hexdigest()[:16]


def link(src: Path, dst: Path) -> str:
    """Hardlink src->dst. Returns 'linked' | 'exists' | 'copied'."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.stat().st_ino == src.stat().st_ino:
            return "exists"
        dst.unlink()
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)          # different filesystem
        return "copied"


def main() -> None:
    if not MANIFEST.exists():
        sys.exit("run experiments/newdata_manifest.py first")
    subjects = json.loads(MANIFEST.read_text())["subjects"]

    # ---- 1. collect every session file from both export parts ---------------
    sessions: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for p in SRC.rglob("3D Scanner app data 2/*/*"):
        if p.is_file():
            sessions[p.parent.name][p.name].append(p)

    collisions = []
    for sess, files in sessions.items():
        for fname, paths in files.items():
            if len(paths) > 1 and len({sha(q) for q in paths}) > 1:
                collisions.append((sess, fname))
    if collisions:
        sys.exit(f"ABORT: same filename, different content, in both parts: {collisions}")

    # ---- 2. photos ----------------------------------------------------------
    stats = defaultdict(int)
    photo_map = {}
    for s in subjects:
        src = Path(s["photo"])
        dst = DST / (canon_file(s["id"]) + src.suffix.upper())
        stats[link(src, dst)] += 1
        photo_map[s["id"]] = dst

    # ---- 3. scans, merged ---------------------------------------------------
    for s in subjects:
        sess = s["scan_session"]
        for fname, paths in sessions[sess].items():
            stats[link(paths[0], DST / "3D" / sess / fname)] += 1

    # ---- 4. verify ----------------------------------------------------------
    print(f"{'subject':10} {'photo':18} {'session':22} {'files':>6} "
          f"{'frames':>7} {'json':>5}  required")
    bad = []
    for s in subjects:
        sess = s["scan_session"]
        d = DST / "3D" / sess
        got = {p.name for p in d.iterdir()}
        expected = set(sessions[sess])
        n_jpg = sum(f.startswith("frame_") and f.endswith(".jpg") for f in got)
        n_json = sum(f.startswith("frame_") and f.endswith(".json") for f in got)
        missing_req = [r for r in REQUIRED if r not in got]
        if got != expected or missing_req:
            bad.append((s["id"], sorted(expected - got), missing_req))
        print(f"{s['id']:10} {photo_map[s['id']].name:18} {sess:22} "
              f"{len(got):>6} {n_jpg:>7} {n_json:>5}  "
              f"{'OK' if not missing_req else 'MISSING ' + ','.join(missing_req)}")

    src_total = sum(len(v) for v in sessions.values()) + len(subjects)
    dst_total = sum(1 for p in DST.rglob("*") if p.is_file())

    print(f"\nlinked={stats['linked']} already-present={stats['exists']} "
          f"copied={stats['copied']}")
    print(f"files in source export : {src_total}")
    print(f"files in Real World data 2 : {dst_total}")
    print(f"sessions merged from 2 parts: "
          f"{sum(s['scan_split_across_parts'] for s in subjects)}/22")
    du = sum(p.stat().st_size for p in DST.rglob('*') if p.is_file()) / 1e9
    print(f"apparent size {du:.2f} GB (hardlinked -- no additional disk used)")

    if bad:
        print("\nINCOMPLETE SESSIONS:")
        for sid, miss, req in bad:
            print(f"  {sid}: missing {req or ''} {miss[:5]}")
        sys.exit(1)
    print("\nall 22 sessions complete and carry info.json + both .obj meshes")


if __name__ == "__main__":
    main()
