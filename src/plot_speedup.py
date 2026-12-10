#!/usr/bin/env python3
"""Speedup over Naive, per workload set and over all workloads.

Two panels sharing the y-axis (workload sets):
    left   kernel-time speedup   naive / schedule, kernel time only
    right  total-time speedup    naive_total / schedule_total (kernel + schedule construction)

Each dot is the geometric mean over the workloads in that set; the thin bar behind it
spans the set's min..max speedup. The bottom row ("All") pools every workload.

Usage:
    python3 plot_speedup.py [data_dir] [-o out.png]
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_kernel_times import FALLBACK_COLORS, GRID, SERIES_STYLE, TEXT, TEXT_MUTED

SETS = [  # (directory, display name), top to bottom
    ("ascending", "Ascending"), ("descending", "Descending"), ("shuffled", "Shuffled"),
    ("count", "Count"), ("grain", "Grain"), ("lognormal", "Lognormal"),
    ("balanced", "Balanced"), ("offby1", "Off-by-one"),
]
POLICIES = ["lpt", "online", "online_lpt", "sm_aware", "stealing"]
MARKERS = {"lpt": "s", "online": "v", "online_lpt": "D", "sm_aware": "o", "stealing": "^"}


def style(p):
    if p in SERIES_STYLE:
        return SERIES_STYLE[p]
    return ("Stealing", FALLBACK_COLORS[0])


def gmean(x):
    return float(np.exp(np.log(x).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("-o", "--out", default=None)
    args = ap.parse_args()

    frames = {}
    for d, _ in SETS:
        path = os.path.join(args.data_dir, d, "kernel_times.csv")
        if os.path.exists(path):
            frames[d] = pd.read_csv(path)
    rows = [(name, frames[d]) for d, name in SETS if d in frames]
    rows.append(("All", pd.concat(frames.values())))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, sharex=True)
    dodge = np.linspace(-0.3, 0.3, len(POLICIES))
    lo_g, hi_g = 1.0, 1.0
    for ax, suffix, title in [(axes[0], "", "Kernel time"), (axes[1], "_total", "Total time")]:
        lo_all, hi_all = 1.0, 1.0
        for i, (name, df) in enumerate(rows):
            y = len(rows) - 1 - i
            if name == "All":
                ax.axhspan(y - 0.5, y + 0.5, color="#f4f3ef", zorder=0, lw=0)
            for k, p in enumerate(POLICIES):
                sp = (df["naive" + suffix] / df[p + suffix]).to_numpy()
                g = gmean(sp)
                hi_row = sp.max()
                lo_all, hi_all = min(lo_all, sp.min()), max(hi_all, sp.max())
                label, color = style(p)
                yy = y + dodge[::-1][k]
                ax.plot([sp.min(), sp.max()], [yy, yy], color=color, lw=1.2, alpha=0.35,
                        solid_capstyle="round", zorder=2)
                ax.plot(g, yy, MARKERS[p], color=color, ms=6.5, mec="white", mew=1.2, zorder=3)
                if name == "All":
                    ax.text(hi_row + 0.01, yy, f"{g:.2f}", va="center", ha="left", fontsize=7,
                            color=TEXT, zorder=4)
        ax.axvline(1.0, color="#52514e", lw=1, ls="--", zorder=1)
        pad = 0.04
        lo_g, hi_g = min(lo_g, lo_all - pad), max(hi_g, hi_all + 0.08)
        ax.set_title(f"{title} speedup over Naive", fontsize=10, color=TEXT, loc="left", pad=10)
        ax.set_xlabel("Speedup (Naive time / approach time; > 1 is faster)", color=TEXT_MUTED,
                      fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8, length=0)

    axes[0].set_xlim(lo_g, hi_g)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r[0] for r in rows][::-1], fontsize=9, color=TEXT)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)

    handles = [Line2D([], [], marker=MARKERS[p], color=style(p)[1], ls="", ms=7,
                      mec="white", mew=1.2, label=style(p)[0]) for p in POLICIES]
    handles.append(Line2D([], [], color="#999999", lw=1.2, label="min–max over the set"))
    handles.append(Line2D([], [], color="#52514e", lw=1, ls="--", label="Naive (1.0)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=8.5, labelcolor=TEXT, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "Markers: geometric mean over the workloads in each set. "
             "All: every workload pooled, with its geometric mean printed at the right.",
             fontsize=7.5, color=TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))

    out = args.out or os.path.join(args.data_dir, "speedup_summary.png")
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
