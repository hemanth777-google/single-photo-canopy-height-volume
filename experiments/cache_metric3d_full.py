#!/usr/bin/env python3
"""R1: cache the depth confidence and surface normals Metric3D already computes.

Runs src/metric3d_full.run() over every inventory subject that has a photo and
asserts, per image, that the recomputed depth still matches the frozen
results/depth_cache/*_m3d.npy. Writes three new cache entries per image and a
manifest with the check.

Writes results/appl/m3d_full_cache.json
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "results" / "appl"

import metric3d_full as mf                                    # noqa: E402
from unified_image_volumes import cache_key, load_photo       # noqa: E402


def main():
    inv = json.load(open("results/dataset/inventory.json"))
    subs = [r for r in inv if r.get("photo")]
    print(f"{len(subs)} subjects with a photo", flush=True)

    rows, t_all = [], time.time()
    for n, r in enumerate(subs, 1):
        sid, key = r["subject_id"], cache_key(r)
        t0 = time.time()
        try:
            rgb, fx, _ = load_photo(r["photo"])
        except Exception as e:
            print(f"  [{n}/{len(subs)}] {sid:10s} photo FAILED {e}", flush=True)
            rows.append({"subject_id": sid, "ok": False, "err": str(e)[:80]})
            continue
        depth, dconf, nxyz, nconf = mf.run(rgb, fx)
        ok, rel = mf.verify_against_cache(depth, key)
        np.save(mf.CACHE / f"{key}_m3dconf.npy", dconf.astype(np.float16))
        np.save(mf.CACHE / f"{key}_m3dnrm.npy", nxyz.astype(np.float16))
        np.save(mf.CACHE / f"{key}_m3dnconf.npy", nconf.astype(np.float16))
        if not (mf.CACHE / f"{key}_m3d.npy").exists():
            np.save(mf.CACHE / f"{key}_m3d.npy", depth.astype(np.float16))

        z = mf.normal_zenith_deg(nxyz)
        rows.append({"subject_id": sid, "key": key, "ok": True,
                     "cache_match": bool(ok), "rel_diff": rel,
                     "dconf_p05": float(np.percentile(dconf, 5)),
                     "dconf_p50": float(np.percentile(dconf, 50)),
                     "dconf_p95": float(np.percentile(dconf, 95)),
                     "zenith_p05": float(np.percentile(z, 5)),
                     "zenith_p50": float(np.percentile(z, 50)),
                     "zenith_p95": float(np.percentile(z, 95))})
        print(f"  [{n}/{len(subs)}] {sid:10s} match={ok} rel={rel:.1e} "
              f"conf p50 {rows[-1]['dconf_p50']:.3f}  zen p50 {rows[-1]['zenith_p50']:.1f} deg "
              f"{time.time()-t0:.1f}s", flush=True)

    bad = [r for r in rows if r.get("ok") and not r["cache_match"]]
    print(f"\ndone in {time.time()-t_all:.0f}s | {len(rows)} subjects | "
          f"{len(bad)} depth-cache mismatches", flush=True)
    json.dump(rows, open(OUT / "m3d_full_cache.json", "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
