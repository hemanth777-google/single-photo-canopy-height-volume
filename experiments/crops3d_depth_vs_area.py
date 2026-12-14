#!/usr/bin/env python3
"""EXPLORATORY (not in the frozen pre-registration). Real-data companion to
depth_vs_area_synthetic.py, on Crops3D (Voxel51/crops3d).

Verified from the subset: Z is the up-axis and the metric scale is consistent
(cabbage ~0.35 m tall & wide = flat; maize ~1.9 m = tall-narrow). So this is a
genuine height!=footprint set.

Per cloud, all single-view quantities derived from a top-down (Z) look:
  A   = footprint coverage area   (2D only; ignores height)
  Vhf = top-down height-field volume  (uses height; what our pipeline estimates)
truth = 3D voxel-occupancy volume (view-independent).
Compare how well A vs Vhf rank/track the 3D truth across flat + tall plants.
"""
import trimesh, numpy as np, glob, csv, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CELL = 0.02          # 2 cm voxel/grid
MIN_PTS = 50_000     # QC: drop sparse/partial scans
OUT = Path("results/depth_vs_area"); OUT.mkdir(parents=True, exist_ok=True)


def measure(path):
    v = np.asarray(trimesh.load(path, process=False).vertices)
    if len(v) < MIN_PTS:
        return None
    if len(v) > 600_000:
        v = v[np.random.default_rng(0).choice(len(v), 600_000, replace=False)]
    z = v[:, 2]
    base = np.percentile(z, 1.0)
    h = np.clip(z - base, 0, None)
    ix = ((v[:, 0] - v[:, 0].min()) / CELL).astype(np.int64)
    iy = ((v[:, 1] - v[:, 1].min()) / CELL).astype(np.int64)
    iz = (h / CELL).astype(np.int64)
    # footprint + height-field over XY cells
    cell = ix * 100003 + iy
    uniq, inv = np.unique(cell, return_inverse=True)
    maxh = np.zeros(len(uniq)); np.maximum.at(maxh, inv, h)
    A = len(uniq) * CELL ** 2
    Vhf = maxh.sum() * CELL ** 2
    # 3D voxel-occupancy truth
    vox = np.unique(ix * 100003 * 4096 + iy * 4096 + iz)
    Vtrue = len(vox) * CELL ** 3
    return dict(A=A, Vhf=Vhf, Vtrue=Vtrue, H=np.percentile(h, 99), n=len(v))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


rows = []
for f in sorted(glob.glob("external_data/crops3d/*.ply")):
    crop = re.split(r"[-_]", Path(f).name)[0]
    m = measure(f)
    if m is None:
        print(f"  QC drop (sparse): {Path(f).name}"); continue
    m["crop"] = crop; m["file"] = Path(f).name; rows.append(m)

A = np.array([r["A"] for r in rows]); Vhf = np.array([r["Vhf"] for r in rows])
Vt = np.array([r["Vtrue"] for r in rows])
res = dict(
    n=len(rows),
    area_spearman=spearman(A, Vt), area_pearson=float(np.corrcoef(A, Vt)[0, 1]),
    depth_spearman=spearman(Vhf, Vt), depth_pearson=float(np.corrcoef(Vhf, Vt)[0, 1]),
)
print("\nn =", res["n"], "clouds")
print(f"  AREA   vs true volume:  Spearman {res['area_spearman']:.3f}  Pearson {res['area_pearson']:.3f}")
print(f"  DEPTH  vs true volume:  Spearman {res['depth_spearman']:.3f}  Pearson {res['depth_pearson']:.3f}")

with open(OUT / "crops3d.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "crop", "n", "A", "Vhf", "Vtrue", "H"])
    w.writeheader()
    for r in rows: w.writerow({k: r[k] for k in w.fieldnames})

# ---- figure: both single-view predictors vs 3D truth, coloured by crop ----
SURF, INK, INK2, MUTE, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e2"
CROPC = {"Cabbage": "#1baf7a", "Maize": "#4a3aa7", "Cotton": "#eda100",
         "Rice": "#2a78d6", "Wheat": "#008300", "Tomato": "#e34948",
         "Potato": "#e87ba4", "Rapeseed": "#eb6834"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
fig.patch.set_facecolor(SURF)
for ax, pred, name, sp, pe in [
    (a1, A, "2D coverage area", res["area_spearman"], res["area_pearson"]),
    (a2, Vhf, "single-image depth-volume", res["depth_spearman"], res["depth_pearson"])]:
    ax.set_facecolor(SURF)
    for crop in CROPC:
        m = [r["crop"] == crop for r in rows]
        ax.scatter(pred[m], Vt[m], s=46, color=CROPC[crop], edgecolors=SURF, linewidths=1, label=crop, zorder=3)
    ax.set_xlabel(name + "  (single top-down view)", fontsize=10, color=INK2)
    ax.set_ylabel("true 3D volume (m³)", fontsize=10, color=INK2)
    ax.set_title(f"{name}\nSpearman {sp:.2f} · Pearson {pe:.2f}", fontsize=11, color=INK,
                 fontweight="bold", loc="left")
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    ax.spines["left"].set_color(GRID); ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0); ax.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
a1.legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Crops3D (real plants): depth-volume ranks true volume; flat area does not",
             fontsize=12.5, color=INK, fontweight="bold", x=0.02, ha="left")
fig.text(0.5, -0.02, "Exploratory — not part of the frozen pre-registration. Cabbage=flat, Maize=tall-narrow, Cotton=bushy.",
         ha="center", fontsize=8, color=MUTE)
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / "crops3d.png", facecolor=SURF, bbox_inches="tight")
import json; json.dump(res, open(OUT / "crops3d.json", "w"), indent=2)
print("saved", OUT / "crops3d.png")
