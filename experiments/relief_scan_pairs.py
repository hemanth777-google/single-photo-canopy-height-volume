#!/usr/bin/env python3
"""Pixel-aligned relief pairs on the LiDAR scan frames (2026-10-20).

For each near-nadir scan frame (results/dataset/multiview_frames.json, 5 per subject) with a MoGe-2 point map
(relief_scan_moge.py):
  TRUE   the scan mesh, sampled every 3 mm over its triangles within 0.6 m of the plant centre, z-buffered into the
         frame with the frame's own ARKit pose and intrinsics (OpenCV camera: x right, y down, z forward)
  NET    the MoGe-2 point map, same pixels
Both are reduced to a DS x DS grid. For each side, rho = (depth of the GROUND PLANE along the pixel ray) /
(depth of the surface), which is 1 on the ground and > 1 above it; it does not depend on the metric scale, so it
measures relief alone. True ground: the mesh RANSAC floor (mesh_plant_volume.ground_offset). Network ground: the
same RANSAC rule as the photo pipeline (newpipe_geometry.fit_plane) outside the dilated plant mask.
Pairs are kept on ExG-ExR plant pixels whose true surface lies within 0.45 m of the plant centre.
Writes results/appl/newpipe/scan_relief_pairs.npz
"""
import json, os, sys
from pathlib import Path
import cv2, numpy as np, trimesh
from PIL import Image
from scipy import ndimage
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "src"))
import segmenters as sg
import newpipe_geometry as G
from mesh_plant_volume import ground_offset, camera_focus_point
DS = 8
OUT = ROOT / "results/appl/newpipe"
G.RNG = np.random.default_rng(2026)


def block_median(a, f):
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    b = a[:h, :w].reshape(h // f, f, w // f, f, *a.shape[2:])
    return np.nanmedian(b, axis=(1, 3))


def main():
    frames = json.load(open("results/dataset/multiview_frames.json"))
    inv = {r["subject_id"]: r for r in json.load(open("results/dataset/inventory.json"))}
    by = {}
    for f in frames:
        by.setdefault(f["subject_id"], []).append(f)
    acc = {k: [] for k in ("sid", "frame", "rho_n", "rho_t", "h_t", "h_n", "H_t", "u", "v", "Zn", "Zgn", "Zt", "Zgt", "d_n")}
    for sid, fs in sorted(by.items()):
        scan = Path(inv[sid]["scan_dir"])
        obj = scan / "export_refined.obj"
        obj = obj if obj.exists() else scan / "export.obj"
        mesh = trimesh.load(obj, force="mesh")
        V = np.asarray(mesh.vertices)
        y0, _, _ = ground_offset(V)
        c, _ = camera_focus_point(scan, y0)
        cxz = c[[0, 2]] if c is not None else V[(V[:, 1] - y0) > 0.02][:, [0, 2]].mean(0)
        n_pts = int(min(4e6, mesh.area / 0.003 ** 2))
        S, _ = trimesh.sample.sample_surface(mesh, n_pts, seed=2026)
        rad = np.linalg.norm(S[:, [0, 2]] - cxz, axis=1)
        S, rad = S[rad < 0.6], rad[rad < 0.6]
        n_sid = 0
        for f in fs:
            fz = OUT / "scan_mogek" / f"{sid}_{f['frame']}.npz"
            if not fz.exists():
                continue
            rgb = np.asarray(Image.open(scan / f"{f['frame']}.jpg").convert("RGB"))
            Hh, Ww = rgb.shape[:2]
            j = json.load(open(scan / f"{f['frame']}.json"))
            M = np.array(j["cameraPoseARFrame"], float).reshape(4, 4)
            K = np.array(j["intrinsics"], float).reshape(3, 3)
            R, C = M[:3, :3], M[:3, 3]
            Pc = (S - C) @ R                                   # ARKit camera coords (x right, y up, z back)
            X = np.stack([Pc[:, 0], -Pc[:, 1], -Pc[:, 2]], 1)  # OpenCV
            ok = X[:, 2] > 0.05
            X, rr = X[ok], rad[ok]
            u = K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2]
            v = K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]
            gw, gh = Ww // DS, Hh // DS
            iu, iv = (u // DS).astype(int), (v // DS).astype(int)
            k = (iu >= 0) & (iu < gw) & (iv >= 0) & (iv < gh)
            iu, iv, z, rr = iu[k], iv[k], X[k, 2], rr[k]
            order = np.argsort(-z)                            # far first, near overwrites
            Zt = np.full((gh, gw), np.nan); Rt = np.full((gh, gw), np.nan)
            Zt[iv[order], iu[order]] = z[order]; Rt[iv[order], iu[order]] = rr[order]
            # true ground plane in OpenCV camera coords: world n=(0,1,0), n.P = y0
            nw = np.array([0.0, 1.0, 0.0]); nc = R.T @ nw; nc = np.array([nc[0], -nc[1], -nc[2]])
            dc = nw @ C - y0                                  # plane: nc . X + dc = 0, camera on positive side
            uu = (np.arange(gw) + 0.5) * DS; vv = (np.arange(gh) + 0.5) * DS
            U, Vv = np.meshgrid(uu, vv)
            ray = np.stack([(U - K[0, 2]) / K[0, 0], (Vv - K[1, 2]) / K[1, 1], np.ones_like(U)], -1)
            Zg_t = -dc / (ray @ nc)
            rho_t = Zg_t / Zt
            H_t = dc
            # network
            z_ = np.load(fz)
            P, valid = z_["points"].astype(np.float64), z_["valid"]
            mask = sg.segment(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), "exgr")[0].astype(bool)
            gp = P[valid & ~ndimage.binary_dilation(mask, iterations=15)]
            if len(gp) < 1000:
                continue
            sub = gp[G.RNG.choice(len(gp), min(40000, len(gp)), replace=False)]
            n, d, _ = G.fit_plane(sub, thr=0.01 * float(np.median(sub[:, 2])))
            Pn = block_median(np.where(valid[..., None], P, np.nan), DS)[:gh, :gw]
            rn = Pn / Pn[..., 2:3]
            Zg_n = -d / (rn @ n)
            rho_n = Zg_n / Pn[..., 2]
            h_n = np.clip(Pn @ n + d, 0, None) * (H_t / d)     # network height scaled to the TRUE camera height
            h_t = H_t * (1 - 1 / rho_t)                         # nadir approximation of true height
            m = block_median(mask.astype(float), DS)[:gh, :gw] > 0.5
            sel = m & np.isfinite(rho_t) & np.isfinite(rho_n) & (Rt < 0.45)
            if sel.sum() < 20:
                continue
            for key, val in (("rho_n", rho_n), ("rho_t", rho_t), ("h_t", h_t), ("h_n", h_n), ("Zn", Pn[..., 2]),
                             ("Zgn", Zg_n), ("Zt", Zt), ("Zgt", Zg_t)):
                acc[key].append(val[sel].astype(np.float32))
            acc["sid"] += [sid] * int(sel.sum()); acc["frame"] += [f"{sid}_{f['frame']}"] * int(sel.sum())
            acc["H_t"].append(np.full(int(sel.sum()), H_t, np.float32))
            acc["d_n"].append(np.full(int(sel.sum()), d, np.float32))
            yy, xx = np.nonzero(sel); acc["u"].append(xx.astype(np.int16)); acc["v"].append(yy.astype(np.int16))
            n_sid += int(sel.sum())
            print(f"  {sid} {f['frame']} H_true {H_t:.2f} m  pairs {int(sel.sum())}  median rho_n {np.median(rho_n[sel]):.3f} "
                  f"rho_t {np.median(rho_t[sel]):.3f}", flush=True)
    out = {k: (np.concatenate(v) if k not in ("sid", "frame") else np.array(v)) for k, v in acc.items()}
    np.savez_compressed(OUT / "scan_relief_pairs.npz", **out)
    print("pairs", len(out["sid"]), "subjects", len(set(out["sid"])))


if __name__ == "__main__":
    main()
