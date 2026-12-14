#!/usr/bin/env python3
"""Figures for the Weed Research version of the manuscript (2026-10-23).

Same data and style as make_paper_0926_figures.py, with P8 (MoGe-2 + ground plane fitted in the photograph) added,
so every figure covers the eight pipelines of the tables.

  figwr_pipelines.png      stages and the option each of the eight pipelines takes
  figwr_plant_volume.png   plant volume against the LiDAR reference, one panel per pipeline (P1 to P8)
  figwr_height.png         height against the manual measurement, one panel per pipeline (P1 to P8)

TIFF copies for submission are written by the manuscript builder. No titles inside the images.
Usage: venv/bin/python figures/make_paper_wr_figures.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "report_builders"))
from paper_0926_common import LABEL, SEVEN  # noqa: E402

A = ROOT / "results" / "appl"
D = json.load(open(A / "paper_0926_data.json"))
P8 = json.load(open(A / "paper_p8_data.json"))
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, EDGE = "#1f2328", "#5b6068", "#e3e5e8", "#b9bec6"
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 8.5,
                     "savefig.dpi": 600, "axes.edgecolor": EDGE, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5})
PIDS = SEVEN + ["P8"]
NAME = {**LABEL, "P8": "P8"}


def pipelines():
    stages = [
        ("Photograph", [("one top-down\nphotograph", "all eight"), ("camera height H = 1 m", "all eight")]),
        ("Mask", [("HSV window (plants)", "P1, P3"), ("ExG$-$ExR index (plants)", "P2, P4 to P8"),
                  ("object mask (objects)", "all eight")]),
        ("Depth network", [("Metric3D v2\nViT-Small", "P1 to P3, P7"), ("Metric3D v2\nViT-Large", "P4"),
                           ("ZoeDepth", "P5"), ("Depth Anything\nV2 outdoor", "P6"), ("MoGe-2\nViT-Large", "P8")]),
        ("Ground anchor", [("background median", "P1, P2, P3"), ("floor ring", "P4 to P7"),
                           ("ground plane fitted\nin the photograph", "P8")]),
        ("Volume operator", [("per-pixel sum", "P1"), ("matched grid", "P2 to P8")]),
        ("Calibration", [("relief calibration", "P7"), ("plant volume constant", "all eight"),
                         ("plant height constant", "all eight")]),
        ("Output", [("height", ""), ("volume", ""), ("glyphosate rate step", "")]),
    ]
    W, rowh, gap = 6.5, 0.74, 0.2
    Hh = len(stages) * rowh + (len(stages) - 1) * gap + 0.1
    fig = plt.figure(figsize=(W, Hh))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, Hh); ax.axis("off")
    LIGHT = "#eaf2fb"
    sx, sw = 0.05, 1.62
    for i, (title, opts) in enumerate(stages):
        y = Hh - 0.05 - (i + 1) * rowh - i * gap
        ax.add_patch(FancyBboxPatch((sx, y), sw, rowh, boxstyle="round,pad=0,rounding_size=0.08", fc=BLUE, ec="none"))
        ax.text(sx + 0.12, y + rowh / 2, f"{i + 1}", ha="left", va="center", fontsize=11, weight="bold", color="white")
        ax.text(sx + 0.34, y + rowh / 2, title, ha="left", va="center", fontsize=9.5, weight="bold", color="white")
        if i < len(stages) - 1:
            ax.annotate("", xy=(sx + sw / 2, y - gap + 0.01), xytext=(sx + sw / 2, y - 0.01),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4, mutation_scale=12))
        x = sx + sw + 0.12
        avail = W - x - 0.05
        n = max(len(opts), 3)
        pw = (avail - 0.06 * (n - 1)) / n
        for j, (o, ids) in enumerate(opts):
            px = x + j * (pw + 0.06)
            ax.add_patch(FancyBboxPatch((px, y + 0.03), pw, rowh - 0.06, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=LIGHT, ec="#b8cfee", lw=0.8))
            fs = 8.0 if n >= 5 else 8.6
            if ids:
                two = "\n" in o
                ax.text(px + pw / 2, y + rowh * (0.62 if two else 0.64), o, ha="center", va="center", fontsize=fs,
                        color=INK, linespacing=1.05)
                ax.text(px + pw / 2, y + rowh * (0.2 if two else 0.28), ids, ha="center", va="center", fontsize=fs,
                        color=BLUE, weight="bold")
            else:
                ax.text(px + pw / 2, y + rowh / 2, o, ha="center", va="center", fontsize=fs, color=INK)
    fig.savefig(A / "figwr_pipelines.png", dpi=600)
    plt.close(fig)


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _sc(ax, x, y, mk, col, lab, which):
    if which == "testing":
        ax.scatter(x, y, s=20, marker=mk, color=col, edgecolor="white", linewidth=0.6, label=lab, zorder=4)
    else:
        ax.scatter(x, y, s=17, marker=mk, facecolor="none", edgecolor=col, linewidth=1.0, label=lab, zorder=3)


def _rows(pid):
    """plant rows with V (calibrated volume), Hc (calibrated height); object rows with H (raw height)"""
    if pid == "P8":
        pl = [{"group": x["group"], "split": x["split"], "excluded": x["excluded"], "lidar": x["lidar_V_L"],
               "V": x.get("V_L"), "tape": x["tape_h_cm"], "Hc": x.get("Hcal_cm")} for x in P8["plants"]]
        ob = [{"split": o["split"], "true": o["true_H_cm"], "H": o["H_cm"]} for o in P8["objects"]]
    else:
        pl = [{"group": x["group"], "split": x["split"], "excluded": x["excluded"], "lidar": x["lidar_V_L"],
               "V": x[f"{pid}_V_L"], "tape": x["tape_h_cm"], "Hc": x.get(f"{pid}_Hcal_cm")} for x in D["plants"]]
        ob = [{"split": o["split"], "true": o["true_H_cm"], "H": o[f"{pid}_H_cm"]} for o in D["objects"]]
    return pl, ob


def _legend(fig, axes, ncol):
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.2)


def plant_volume():
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 5.2), sharex=True, sharey=True)
    lim = (0.2, 400)
    for ax, pid in zip(axes.ravel(), PIDS):
        pl, _ = _rows(pid)
        pl = [p for p in pl if not p["excluded"]]
        for g, col, mk, lab in (("crop", BLUE, "o", "Crop"), ("weed", ORANGE, "^", "Weed"),
                                ("indoor", AQUA, "s", "Indoor plant")):
            for which in ("training", "testing"):
                rs = [p for p in pl if p["group"] == g and p["V"] and p["split"] == which]
                _sc(ax, [p["lidar"] for p in rs], [p["V"] for p in rs], mk, col, f"{lab}, {which}", which)
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(NAME[pid], fontsize=10, pad=3)
        _style(ax)
    fig.supxlabel("LiDAR reference volume (L)", fontsize=10, y=0.165)
    fig.supylabel("Pipeline volume after calibration (L)", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.4, h_pad=0.6)
    _legend(fig, axes, 3)
    fig.savefig(A / "figwr_plant_volume.png", dpi=600)
    plt.close(fig)


def height():
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 5.2), sharex=True, sharey=True)
    lim = (0, 100)
    for ax, pid in zip(axes.ravel(), PIDS):
        pl, ob = _rows(pid)
        for which in ("training", "testing"):
            os_ = [o for o in ob if o["true"] and o["split"] == which]
            _sc(ax, [o["true"] for o in os_], [o["H"] for o in os_], "s", AQUA, f"Object, {which} (uncalibrated)",
                which)
        for g, col, mk, lab in (("crop", BLUE, "o", "Crop"), ("weed", ORANGE, "^", "Weed")):
            for which in ("training", "testing"):
                rs = [p for p in pl if p["group"] == g and p["tape"] and p["split"] == which]
                _sc(ax, [p["tape"] for p in rs], [p["Hc"] for p in rs], mk, col, f"{lab}, {which} (calibrated)",
                    which)
        ax.plot(lim, lim, color=MUTED, lw=0.8, ls="--")
        ax.axvline(15.24, color="#c8ccd2", lw=1.2, zorder=0)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(NAME[pid], fontsize=10, pad=3)
        _style(ax)
    fig.supxlabel("Manual height (cm)", fontsize=10, y=0.165)
    fig.supylabel("Pipeline height (cm)", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.4, h_pad=0.6)
    _legend(fig, axes, 3)
    fig.savefig(A / "figwr_height.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    pipelines(); plant_volume(); height()
    print("wrote figwr_*.png")
