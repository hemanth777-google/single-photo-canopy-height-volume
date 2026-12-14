#!/usr/bin/env python3
"""Scan-Supervised Relief Calibration, step 1: pixel-aligned height pairs.

For every near-nadir scan frame already run through Metric3D
(results/dataset/multiview_frames.json, depth cached in results/depth_cache/mv):

  TRUE height     the LiDAR mesh is projected into the frame with the frame's own
                  ARKit pose and intrinsics; a z-buffer keeps the visible vertex in
                  each low-resolution pixel, and its height above the RANSAC ground
                  plane is the true canopy height behind that pixel.
  PREDICTED height the cached Metric3D depth is back-projected along each pixel ray,
                  rotated into world coordinates with the true pose, and scaled by one
                  factor so the median non-vegetation pixel sits on the ground plane
                  (the tilt-correct form of the median anchor used on the photographs;
                  it reduces to h = H - s*d for a nadir camera).

Pairs are kept on ExG-ExR vegetation pixels within 0.45 m of the plant centre.
Pre-specification: results/innovation/PREREG_SSRC.md

Writes results/innovation/ssrc_pairs.npz and ssrc_frames.csv, plus one visual check.
"""
from __future__ import annotations

import csv, json, os, sys
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import segmenters as sg                                         # noqa: E402
from mesh_plant_volume import CROP_R, camera_focus_point, ground_offset  # noqa: E402

OUT = ROOT / "results" / "innovation"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "results" / "depth_cache" / "mv"
DS = 16                 # 1920x1440 -> 120x90; about 1 to 2 cm per cell at 1 to 1.8 m
RING = 0.60             # vertices kept within this radius so edge pixels still see ground


def block(a, f, how):
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    b = a[:h, :w].reshape(h // f, f, w // f, f)
    return np.nanmedian(b, axis=(1, 3)) if how == "median" else b.mean(axis=(1, 3))


def true_height_map(V, hv, M, K, W, H):
    """z-buffer the mesh vertices into a (H/DS, W/DS) grid of visible heights."""
    Rt = np.linalg.inv(M)
    Pc = (Rt[:3, :3] @ V.T).T + Rt[:3, 3]
    front = Pc[:, 2] < -0.05
    Pc, h = Pc[front], hv[front]
    X = Pc.copy(); X[:, 1] *= -1; X[:, 2] *= -1
    uv = (K @ X.T).T
    u, v, z = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2], X[:, 2]
    gw, gh = W // DS, H // DS
    iu, iv = (u // DS).astype(int), (v // DS).astype(int)
    ok = (iu >= 0) & (iu < gw) & (iv >= 0) & (iv < gh)
    iu, iv, z, h = iu[ok], iv[ok], z[ok], h[ok]
    order = np.argsort(-z)                    # far first, near overwrites
    out = np.full((gh, gw), np.nan)
    out[iv[order], iu[order]] = h[order]
    return out


def predicted_height_map(dep, bg, M, K, y0):
    """Tilt-correct median anchor on the downsampled grid. Returns heights (m) and scale."""
    gh, gw = dep.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uu = (np.arange(gw) + 0.5) * DS
    vv = (np.arange(gh) + 0.5) * DS
    U, Vv = np.meshgrid(uu, vv)
    ray = np.stack([(U - cx) / fx, -(Vv - cy) / fy, -np.ones_like(U)], -1)   # ARKit camera
    wy = (ray @ M[:3, :3].T)[..., 1]              # world-Y component of each ray
    C_y = M[1, 3]
    ok = bg & np.isfinite(dep) & (dep > 0) & (wy < -0.2)
    if ok.sum() < 30:
        return None, None
    s = float(np.median((y0 - C_y) / (dep[ok] * wy[ok])))
    h = C_y - y0 + s * dep * wy
    return np.clip(h, 0.0, None), s


def main(check_sid=None):
    frames = json.load(open("results/dataset/multiview_frames.json"))
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    by = {}
    for f in frames:
        by.setdefault(f["subject_id"], []).append(f)

    HH, HT, SID, FID, rows = [], [], [], [], []
    for sid, fs in sorted(by.items()):
        r = inv[sid]
        scan = Path(r["scan_dir"])
        obj = scan / "export_refined.obj"
        if not obj.exists():
            obj = scan / "export.obj"
        V = np.asarray(trimesh.load(obj, force="mesh").vertices)
        y0, _, _ = ground_offset(V)
        c, _ = camera_focus_point(scan, y0)
        hv_all = V[:, 1] - y0
        cxz = c[[0, 2]] if c is not None else V[hv_all > 0.02][:, [0, 2]].mean(0)
        rad = np.linalg.norm(V[:, [0, 2]] - cxz, axis=1)
        keep = rad < RING
        Vk, hk, radk = V[keep], np.clip(hv_all[keep], 0, None), rad[keep]
        for f in fs:
            jpg, fj = scan / f"{f['frame']}.jpg", scan / f"{f['frame']}.json"
            dep_f = CACHE / f"{sid}_{f['frame']}.npy"
            if not (jpg.exists() and fj.exists() and dep_f.exists()):
                continue
            rgb = np.asarray(Image.open(jpg).convert("RGB"))
            H, W = rgb.shape[:2]
            dep = np.load(dep_f).astype(np.float64)
            if dep.shape != (H, W):
                continue
            j = json.load(open(fj))
            M = np.array(j["cameraPoseARFrame"], float).reshape(4, 4)
            K = np.array(j["intrinsics"], float).reshape(3, 3)
            mask = sg.segment(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "exgr")[0]
            m_ds = block(mask.astype(float), DS, "mean") > 0.5
            d_ds = block(dep, DS, "median")
            ht = true_height_map(Vk, hk, M, K, W, H)
            # radius of the visible surface from the plant centre, same z-buffer
            rt = true_height_map(Vk, radk, M, K, W, H)
            hp, s = predicted_height_map(d_ds, ~m_ds, M, K, y0)
            if hp is None:
                continue
            sel = m_ds & np.isfinite(ht) & (rt < CROP_R)
            n = int(sel.sum())
            rows.append(dict(subject_id=sid, cls=r["subject_class"], session=r["session"],
                             frame=f["frame"], H_m=f["H_m"], tilt_deg=f["tilt_deg"], scale=round(s, 4),
                             n_pairs=n,
                             pred_mean_h_cm=round(float(hp[sel].mean() * 100), 2) if n else None,
                             true_mean_h_cm=round(float(ht[sel].mean() * 100), 2) if n else None))
            if n:
                HH.append(hp[sel].astype(np.float32)); HT.append(ht[sel].astype(np.float32))
                SID += [sid] * n; FID += [f"{sid}_{f['frame']}"] * n
            if sid == check_sid and f is fs[0]:
                import matplotlib; matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
                ax[0].imshow(rgb); ax[0].set_axis_off()
                a1 = ax[1].imshow(ht * 100, vmin=0, vmax=60); ax[1].set_axis_off(); plt.colorbar(a1, ax=ax[1])
                a2 = ax[2].imshow(np.where(m_ds, hp, np.nan) * 100, vmin=0, vmax=60); ax[2].set_axis_off()
                plt.colorbar(a2, ax=ax[2])
                fig.savefig(OUT / f"_check_{sid}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
        got = [x for x in rows if x["subject_id"] == sid]
        print(f"  {sid:8s} {r['subject_class']:10s} frames={len(got)} pairs={sum(x['n_pairs'] for x in got)}"
              f"  pred/true mean h = "
              + ", ".join(f"{x['pred_mean_h_cm']}/{x['true_mean_h_cm']}" for x in got if x['n_pairs']),
              flush=True)

    np.savez_compressed(OUT / "ssrc_pairs.npz", h_pred=np.concatenate(HH), h_true=np.concatenate(HT),
                        subject=np.array(SID), frame=np.array(FID))
    with open(OUT / "ssrc_frames.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n{len(rows)} frames, {sum(x['n_pairs'] for x in rows)} pairs, "
          f"{len({x['subject_id'] for x in rows})} subjects")


if __name__ == "__main__":
    main(check_sid=sys.argv[1] if len(sys.argv) > 1 else "S5-P03")
