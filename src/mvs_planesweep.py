#!/usr/bin/env python3
"""Multi-view plane-sweep canopy height field. NO depth sensor, NO LiDAR mesh.

WHY THIS IS IN THE BENCHMARK
----------------------------
Route 1 of the 2026-08-29 field diagnosis. That diagnosis measured the thing
that actually blocks this project: monocular depth noise (p90 ground flatness,
median 5.25 cm) is half the signal being measured (canopy mean height, median
10.3 cm), so SNR ~ 2 and often below 1. No segmenter, anchor, reference or
volume operator can move that. The diagnosis named multi-view geometry from the
robot's own motion as the fix that needs no new sensor, and then left the claim
untested. This tests it.

Triangulating a canopy from a 20-50 cm baseline is a different error regime from
asking a network what depth a pixel is: error scales with baseline and matching
accuracy, not with a learned metric prior.

METHOD: NCC PLANE SWEEP IN REFERENCE-VIEW SPACE
-----------------------------------------------
A first implementation swept world-space cells and scored each candidate height
by the VARIANCE of the colours the views reported. It failed badly -- volumes of
200-290 L against references of 4-95 L -- and the failure is instructive enough
to keep in the record. Across a 360 degree orbit the same leaf is seen at wildly
different angles and exposures, so raw colour agreement is a weak cue, and with
no normalisation the arg-min lands almost anywhere. Confidence looked high
precisely because the cost curve was noise.

What is implemented instead is the standard formulation:

  1. Choose the most NADIR frame as the reference view.
  2. For each candidate height y, the world plane Y = y induces a HOMOGRAPHY
     from the reference image to each source image. Warp every source into the
     reference frame through it.
  3. Score with normalised cross-correlation over a window. NCC is invariant to
     per-view gain and offset, which is what makes it survive the exposure and
     view-angle changes that defeated the variance cost.
  4. Winner-take-all over height per REFERENCE PIXEL, gated on an absolute NCC
     floor so that untextured or occluded pixels are rejected rather than
     assigned an arbitrary height.
  5. Intersect each accepted pixel's ray with its winning plane to get a world
     point, then rasterise into a 1 cm (x, z) grid keeping the topmost surface.

The height field is then integrated exactly as the LiDAR reference is: 1 cm
cells, heights above the local ground, MIN_H = 2 cm, within CROP_R = 45 cm of the
centre. Same operator on both sides, so the comparison is of GEOMETRY.

WHAT IS AND IS NOT USED
-----------------------
USED     the scan's RGB frames, their ARKit camera poses, and their per-frame
         intrinsics. Poses stand in for the odometry a field robot already has
         (wheel encoders + IMU). This is a fair proxy but it IS an assumption,
         and the paper must not claim pose-free operation; a pose-free version
         would run SfM over the same frames and inherit its failure modes.
NOT USED the LiDAR mesh, in any form -- not for the ground plane, not for the
         plant centre, not for the crop radius. Ground and centre come from the
         camera trajectory and the sweep itself, so the reference stays
         independent of the estimate it scores.

Occluded interior is not recovered, the same honest limit the height-field
reference has.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CELL_M = 0.01        # 1 cm, matches the reference height field
CROP_R = 0.45        # 45 cm around the centre, matches the reference
MIN_H = 0.02         # under 2 cm is bare ground, matches the reference
H_MAX = 0.90         # tallest canopy the sweep will consider, metres
H_MIN = -0.10        # allow below the bootstrap ground, so y0 can be found
N_VIEWS = 11         # frames spread around the orbit (1 reference + sources)
IMG_LONG = 640       # views are downsampled to this; K is scaled to match
MIN_VIEWS = 3        # a pixel/height needs this many valid sources
NCC_WIN = 9          # NCC window, pixels
NCC_MIN = 0.55       # absolute NCC floor; below this the pixel is rejected
RING_LO, RING_HI = 1.15, 1.9   # annulus (x CROP_R) used to find bare ground
BASE_MIN, BASE_MAX = 0.06, 0.60  # source baseline window, metres
ANG_MAX = 35.0       # max viewing-direction difference from the reference, deg
D = np.diag([1.0, -1.0, -1.0])  # ARKit (-Z forward, +Y up) -> CV (+Z forward)


# ---------------------------------------------------------------------------
# loading and view selection
# ---------------------------------------------------------------------------

def _load_frames(scan_dir: Path):
    out = []
    for fj in sorted(scan_dir.glob("frame_*.json")):
        fi = fj.with_suffix(".jpg")
        if not fi.exists():
            continue
        try:
            j = json.load(open(fj))
            M = np.array(j["cameraPoseARFrame"], float).reshape(4, 4)
            K = np.array(j["intrinsics"], float).reshape(3, 3)
        except Exception:
            continue
        out.append((M, K, fi))
    return out


def _nadir_score(M):
    """1.0 when the camera looks straight down (-Y in ARKit world)."""
    d = -M[:3, 2]
    d = d / (np.linalg.norm(d) + 1e-12)
    return float(-d[1])


def _select(frames, centre_xz, n=N_VIEWS):
    """Most-nadir frame as reference, plus SMALL-BASELINE neighbours.

    A first version spread the sources evenly over the whole 360 degree orbit,
    on the theory that more parallax is better. It matched almost nothing: NCC
    accepted 79-181 pixels out of 307k, because a leaf photographed from
    straight above and from near-horizontal on the far side of the orbit simply
    does not correlate. Wide baseline buys depth precision only where the
    correspondence survives, and here it does not.

    Neighbours are therefore chosen inside a baseline WINDOW and a viewing-angle
    cone. At a ~1 m standoff a 20 cm baseline already shifts a 10 cm height
    difference by ~11 px at this resolution, which is ample; the binding
    constraint is appearance stability, not parallax.
    """
    ref_i = int(np.argmax([_nadir_score(M) for M, _, _ in frames]))
    Mr = frames[ref_i][0]
    Cr, dr = Mr[:3, 3], -Mr[:3, 2]
    dr = dr / (np.linalg.norm(dr) + 1e-12)

    cand = []
    for i, (M, _K, _f) in enumerate(frames):
        if i == ref_i:
            continue
        C, d = M[:3, 3], -M[:3, 2]
        d = d / (np.linalg.norm(d) + 1e-12)
        b = float(np.linalg.norm(C - Cr))
        ang = float(np.degrees(np.arccos(np.clip(d @ dr, -1, 1))))
        if BASE_MIN <= b <= BASE_MAX and ang <= ANG_MAX:
            cand.append((i, b, ang))
    if len(cand) < MIN_VIEWS:
        # relax rather than fail: keep the closest frames by baseline
        alt = sorted(((i, float(np.linalg.norm(frames[i][0][:3, 3] - Cr)))
                      for i in range(len(frames)) if i != ref_i),
                     key=lambda z: z[1])
        return ref_i, [i for i, _ in alt[:n - 1]]

    # spread the picks across the baseline window so they are not all identical
    cand.sort(key=lambda z: z[1])
    if len(cand) <= n - 1:
        return ref_i, [i for i, _, _ in cand]
    idx = np.linspace(0, len(cand) - 1, n - 1).round().astype(int)
    return ref_i, [cand[k][0] for k in dict.fromkeys(idx.tolist())]


def _prep(frames, idxs):
    """Load, downsample, and return (P world->cv cam 3x4, K, gray, shape)."""
    out = []
    for i in idxs:
        M, K, fi = frames[i]
        im = Image.open(fi).convert("RGB")
        w, h = im.size
        s = IMG_LONG / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        g = np.asarray(im.convert("L"), np.float32) / 255.0
        Ks = K.copy()
        Ks[:2, :] *= s
        Rt = np.linalg.inv(M)
        R = D @ Rt[:3, :3]
        t = D @ Rt[:3, 3]
        out.append({"R": R, "t": t, "K": Ks, "g": g, "shape": g.shape})
    return out


# ---------------------------------------------------------------------------
# NCC
# ---------------------------------------------------------------------------

def _ncc(a, b, valid, win=NCC_WIN):
    """Windowed NCC between two same-size images, only where `valid`."""
    k = (win, win)
    v = valid.astype(np.float32)
    av, bv = a * v, b * v
    n = cv2.blur(v, k)
    ok = n > 0.6
    n_safe = np.maximum(n, 1e-6)
    ma = cv2.blur(av, k) / n_safe
    mb = cv2.blur(bv, k) / n_safe
    saa = cv2.blur(av * a, k) / n_safe - ma * ma
    sbb = cv2.blur(bv * b, k) / n_safe - mb * mb
    sab = cv2.blur(av * b, k) / n_safe - ma * mb
    den = np.sqrt(np.maximum(saa, 0) * np.maximum(sbb, 0))
    out = np.where(den > 1e-6, sab / np.maximum(den, 1e-9), 0.0)
    return np.clip(out, -1, 1), ok & (den > 1e-6)


def _sweep(ref, srcs, ys):
    """Best NCC and winning height per reference pixel."""
    H, W = ref["shape"]
    Kr_inv = np.linalg.inv(ref["K"])
    best = np.full((H, W), -2.0, np.float32)
    best_y = np.full((H, W), np.nan, np.float32)

    n_w = np.array([0.0, 1.0, 0.0])
    a = ref["R"] @ n_w                       # plane normal in ref cam coords
    a_t = float(a @ ref["t"])

    for y in ys:
        d = y + a_t                          # plane: a . X_cam = d
        if abs(d) < 1e-6:
            continue
        acc = np.zeros((H, W), np.float32)
        cnt = np.zeros((H, W), np.float32)
        for s in srcs:
            R_sr = s["R"] @ ref["R"].T
            t_sr = s["t"] - R_sr @ ref["t"]
            # X_s = R X_r + t, and on the plane a.X_r = d, so t = t (a.X_r)/d
            # and X_s = (R + t a^T / d) X_r. PLUS, not minus: the minus form is
            # for a plane written a.X + d = 0. Getting this backwards put the
            # warp 62 px out and made every NCC score look like noise.
            Hm = s["K"] @ (R_sr + np.outer(t_sr, a) / d) @ Kr_inv
            if not np.isfinite(Hm).all() or abs(np.linalg.det(Hm)) < 1e-12:
                continue
            warped = cv2.warpPerspective(
                s["g"], Hm, (W, H), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0)
            valid = warped >= 0
            if valid.mean() < 0.02:
                continue
            # read NCC_WIN at CALL time: `def _ncc(..., win=NCC_WIN)` binds the
            # default once at import, so tuning the module global silently did
            # nothing and a window sweep returned three identical rows.
            c, ok = _ncc(ref["g"], np.where(valid, warped, 0), valid, win=NCC_WIN)
            m = ok & valid
            acc[m] += c[m]
            cnt[m] += 1
        good = cnt >= MIN_VIEWS
        if not good.any():
            continue
        score = np.where(good, acc / np.maximum(cnt, 1), -2.0)
        upd = score > best
        best[upd] = score[upd]
        best_y[upd] = y
    return best, best_y


# ---------------------------------------------------------------------------
# ground
# ---------------------------------------------------------------------------

def _ground_from_ring(vals, fallback, sep_m=0.04):
    """Ground height from the annulus, robust to a two-surface scene.

    On the indoor captures the plant stands on a narrow BOARD on a floor, so the
    annulus straddles two surfaces and a plain median lands between them, or on
    the floor, inflating every canopy height by the board thickness. Same bimodal
    failure the 2026-08-10 support anchor was built for.
    """
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if v.size < 30:
        return float(fallback), "fallback_trajectory"
    lo, hi = v.min(), v.max()
    if hi - lo < sep_m:
        return float(np.median(v)), "single_surface"
    q = ((v - lo) / (hi - lo) * 255).astype(np.uint8)
    t, _ = cv2.threshold(q, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = lo + (t / 255.0) * (hi - lo)
    upper, lower = v[v > thr], v[v <= thr]
    if upper.size < 15 or lower.size < 15:
        return float(np.median(v)), "single_surface"
    if abs(np.median(upper) - np.median(lower)) < sep_m:
        return float(np.median(v)), "single_surface"
    return float(np.median(upper)), "two_surfaces_upper"


# ---------------------------------------------------------------------------
def solve(scan_dir: Path):
    """Height-field volume in litres from RGB + poses only."""
    scan_dir = Path(scan_dir)
    frames = _load_frames(scan_dir)
    if len(frames) < MIN_VIEWS + 2:
        raise ValueError(f"only {len(frames)} usable frames in {scan_dir}")

    # --- bootstrap centre and ground from the trajectory alone ---------------
    cams = np.array([M[:3, 3] for M, _, _ in frames])
    dirs = np.array([-M[:3, 2] for M, _, _ in frames])
    y_guess = float(np.median(cams[:, 1])) - 1.0
    hits = []
    for C, dd in zip(cams, dirs):
        if abs(dd[1]) < 1e-6:
            continue
        t = (y_guess - C[1]) / dd[1]
        if 0 < t <= 5.0:
            hits.append(C + t * dd)
    centre = np.median(np.array(hits), 0) if hits else cams.mean(0)
    centre_xz = (float(centre[0]), float(centre[2]))

    ref_i, src_i = _select(frames, centre_xz)
    views = _prep(frames, [ref_i] + list(src_i))
    ref, srcs = views[0], views[1:]
    if len(srcs) < MIN_VIEWS:
        raise ValueError(f"only {len(srcs)} source views")

    ys = np.arange(y_guess + H_MIN, y_guess + H_MAX + CELL_M / 2, CELL_M)
    best, best_y = _sweep(ref, srcs, ys)

    accept = np.isfinite(best_y) & (best >= NCC_MIN)
    if accept.sum() < 500:
        raise ValueError(f"only {int(accept.sum())} pixels passed NCC>={NCC_MIN}")

    # --- back-project accepted pixels onto their winning planes --------------
    Hh, Ww = ref["shape"]
    vv, uu = np.nonzero(accept)
    yv = best_y[accept].astype(np.float64)
    Kr_inv = np.linalg.inv(ref["K"])
    rays = (Kr_inv @ np.stack([uu, vv, np.ones_like(uu)], 0).astype(np.float64))
    Rt_ref = ref["R"].T
    C_world = -Rt_ref @ ref["t"]
    dir_world = Rt_ref @ rays                          # (3, N)
    denom = dir_world[1]
    okd = np.abs(denom) > 1e-9
    tpar = np.where(okd, (yv - C_world[1]) / np.where(okd, denom, 1), np.nan)
    okd &= np.isfinite(tpar) & (tpar > 0)
    P = C_world[:, None] + dir_world * tpar            # (3, N)
    px, py, pz = P[0][okd], P[1][okd], P[2][okd]

    # --- rasterise the topmost surface into a 1 cm grid ----------------------
    g = np.arange(-CROP_R * RING_HI, CROP_R * RING_HI + CELL_M / 2, CELL_M)
    G = len(g)
    ix = np.round((px - (centre_xz[0] + g[0])) / CELL_M).astype(np.int64)
    iz = np.round((pz - (centre_xz[1] + g[0])) / CELL_M).astype(np.int64)
    inb = (ix >= 0) & (ix < G) & (iz >= 0) & (iz < G)
    # -inf, NOT nan: np.maximum propagates NaN, so a NaN-initialised raster
    # stays NaN at every cell no matter how many points land in it. That zeroed
    # the whole grid on the first NCC run.
    top = np.full((G, G), -np.inf)
    np.maximum.at(top, (iz[inb], ix[inb]), py[inb])
    top = np.where(np.isinf(top), np.nan, top)

    gx, gz = np.meshgrid(centre_xz[0] + g, centre_xz[1] + g, indexing="xy")
    rr = np.hypot(gx - centre_xz[0], gz - centre_xz[1])
    ring = (rr > CROP_R * RING_LO) & (rr < CROP_R * RING_HI) & np.isfinite(top)
    y0, ring_mode = _ground_from_ring(top[ring], y_guess)
    ring_sel = ring & (np.abs(top - y0) < 0.05)
    ring_flat_cm = (float(np.percentile(np.abs(top[ring_sel] - y0), 90)) * 100
                    if ring_sel.sum() >= 20 else None)

    inside = rr <= CROP_R
    h = np.where(np.isfinite(top), top - y0, 0.0)
    h = np.where(h > MIN_H, h, 0.0)
    h = np.where(inside, h, 0.0)

    filled = int((np.isfinite(top) & inside).sum())
    vol_m3 = float(h.sum()) * CELL_M * CELL_M
    return {
        "volume_L": vol_m3 * 1000.0,
        "n_frames_total": len(frames),
        "n_views_used": len(views),
        "ref_nadir_score": round(_nadir_score(frames[ref_i][0]), 3),
        "y0_m": round(y0, 4),
        "ground_mode": ring_mode,
        "ground_ring_flatness_cm_p90": (round(ring_flat_cm, 2)
                                        if ring_flat_cm is not None else None),
        "px_accepted": int(accept.sum()),
        "px_accept_frac": round(float(accept.mean()), 4),
        "median_ncc": round(float(np.median(best[accept])), 3),
        "cells_inside": int(inside.sum()),
        "cells_filled": filled,
        "fill_frac": round(filled / max(1, int(inside.sum())), 3),
        "cells_with_canopy": int((h > 0).sum()),
        "canopy_mean_h_cm": (round(float(h[h > 0].mean()) * 100, 2)
                             if (h > 0).any() else 0.0),
        "canopy_max_h_cm": round(float(h.max()) * 100, 2),
    }, h, (gx, gz)
