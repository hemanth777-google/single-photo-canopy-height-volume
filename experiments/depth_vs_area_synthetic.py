#!/usr/bin/env python3
"""EXPLORATORY (not part of the frozen pre-registration).

Question the paper must answer: when does a single-image DEPTH/volume estimate beat
flat 2D coverage AREA at ranking plants by true volume?

Mechanism: model each plant as a paraboloid canopy with footprint radius R and height
H. True (height-field) volume V = H·πR²/2; footprint area A = πR². If every plant has
the same shape (H/R fixed), A is monotone in V and area ranks perfectly — which is
exactly our 5 near-flat plants. As the height-to-footprint aspect ratio VARIES across
plants (real foliage + weeds), A and V decouple: a tall-narrow high-volume plant has a
small footprint and area ranks it below a wide-flat low-volume plant. Depth-volume,
even with a realistic per-plant relative error (our monocular depth was ~±15 cm ≈ 20%
of canopy height), keeps measuring V directly.

We sweep the aspect-ratio spread and compare each predictor's Spearman rank vs true V.
Output: results/depth_vs_area/curve.{png,csv} + a scatter at high diversity.
"""
import numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
OUT = Path("results/depth_vs_area"); OUT.mkdir(parents=True, exist_ok=True)
N = 400                     # plants per spread level
DEPTH_REL_ERR = 0.20        # per-plant relative depth/volume error (~±15cm/typ height)
SPREADS = np.linspace(0.0, 1.0, 11)   # lognormal sigma of the aspect ratio H/R


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def sample(n, spread):
    V = np.exp(rng.uniform(np.log(0.5), np.log(20.0), n))     # true volume (arb units)
    aspect = np.exp(rng.normal(np.log(0.6), spread, n))        # H/R, median 0.6
    # paraboloid: V = (pi*aspect/2) R^3  ->  R, H, A
    R = (2 * V / (np.pi * aspect)) ** (1 / 3)
    H = aspect * R
    A = np.pi * R ** 2                                         # footprint area (2D)
    depth_vol = V * (1 + rng.normal(0, DEPTH_REL_ERR, n))      # single-view depth est.
    return V, A, depth_vol


rows = []
for s in SPREADS:
    sa, sd = [], []
    for _ in range(15):                                       # repeats for a stable mean
        V, A, dv = sample(N, s)
        sa.append(spearman(A, V)); sd.append(spearman(dv, V))
    rows.append((s, np.mean(sa), np.std(sa), np.mean(sd), np.std(sd)))
    print(f"aspect_spread={s:.2f}  area rho={np.mean(sa):.3f}  depth rho={np.mean(sd):.3f}")

import csv
with open(OUT / "curve.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["aspect_spread", "area_rho", "area_sd", "depth_rho", "depth_sd"])
    w.writerows([[round(x, 4) for x in r] for r in rows])

# ---- figure ----
SURF, INK, INK2, MUTE, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e2"
C_AREA, C_DEPTH = "#eb6834", "#2a78d6"
sp = np.array([r[0] for r in rows])
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150, gridspec_kw={"width_ratios": [1.25, 1]})
fig.patch.set_facecolor(SURF)
for a in (ax, ax2): a.set_facecolor(SURF)

am, asd = np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
dm, dsd = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
ax.fill_between(sp, am-asd, am+asd, color=C_AREA, alpha=0.15)
ax.fill_between(sp, dm-dsd, dm+dsd, color=C_DEPTH, alpha=0.15)
ax.plot(sp, am, color=C_AREA, lw=2.4, label="2D coverage area")
ax.plot(sp, dm, color=C_DEPTH, lw=2.4, label="single-image depth-volume")
ax.axvline(0.12, color=MUTE, ls=":", lw=1.3)
ax.text(0.13, 0.62, "our 5 plants\n(near-flat →\narea ties)", color=MUTE, fontsize=8.5, va="center")
ax.set_xlabel("shape diversity  (height-to-footprint spread)", fontsize=10, color=INK2)
ax.set_ylabel("Spearman rank vs true volume", fontsize=10, color=INK2)
ax.set_title("Area ranking collapses as plants get diverse; depth holds",
             fontsize=12, color=INK, fontweight="bold", loc="left", pad=10)
ax.legend(loc="lower left", frameon=False, fontsize=9.5); ax.set_ylim(0.4, 1.02)

# scatter at high diversity
V, A, dv = sample(N, 0.9)
ax2.scatter(A/np.median(A), V, s=14, color=C_AREA, alpha=0.5, edgecolors="none", label="area")
ax2.scatter(dv/np.median(dv), V, s=14, color=C_DEPTH, alpha=0.5, edgecolors="none", label="depth-volume")
ax2.set_xlabel("predictor (normalised)", fontsize=10, color=INK2)
ax2.set_ylabel("true volume", fontsize=10, color=INK2)
ax2.set_title("At high diversity: area scatters, depth tracks", fontsize=11, color=INK,
              fontweight="bold", loc="left", pad=10)
ax2.legend(loc="upper left", frameon=False, fontsize=9.5)
for a in (ax, ax2):
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    a.spines["left"].set_color(GRID); a.spines["bottom"].set_color(GRID)
    a.tick_params(length=0); a.grid(True, color=GRID, lw=0.7); a.set_axisbelow(True)
fig.text(0.5, -0.02, "Exploratory synthetic study — not part of the frozen pre-registration.",
         ha="center", fontsize=8, color=MUTE)
plt.tight_layout()
fig.savefig(OUT / "curve.png", facecolor=SURF, bbox_inches="tight")
print("saved", OUT / "curve.png")
