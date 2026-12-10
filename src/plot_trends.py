#!/usr/bin/env python3
"""Trend plots: how each schedule responds to the variable a dataset sweeps.

One figure per dataset, two panels over the same x-axis (each with its own y-axis):
    left   kernel time (ms), median of repeated runs; shaded band = min..max of the runs
           when kernel_times.csv has <schedule>_min / _max columns
    right  efficiency vs the lower bound, lb_kernel / kernel (1.0 = optimal), from
           lower_bound.csv (run lower_bound.py first; panel omitted without it)

The x-axis is the swept variable, parsed from each workload's label with X_SPECS.
Workloads with the same x (e.g. different seeds) are averaged into the line, and each
one is also drawn as a faint dot. Datasets with no spec, or labels that don't parse
(e.g. offby1, whose workloads are pairs rather than a sweep), get one categorical tick
per workload instead, drawn as unconnected points.

Efficiency can exceed 1.0 for stealing: the bound assumes a tile runs on one block.

Usage:
    python3 plot_trends.py [data_dir]

Writes <dataset>/trends.png.
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_kernel_times import series_for

# dataset (without any _split suffix) -> (x-axis title, regex for x in the label, reference lines)
X_SPECS = {
    "ascending": ("Long sequence length (tokens)", r"long seq (\d+) tok", []),
    "descending": ("Long sequence length (tokens)", r"long seq (\d+) tok", []),
    "count": ("Long tiles (cost 23 each)", r"= (\d+) tiles", [(46, "SMs"), (92, "slots")]),
    "grain": ("Long-tile cost in KV blocks (total long work fixed)", r"cost (\d+)", []),
    "lognormal": ("Lognormal sigma (tail weight), 3 seeds each", r"sigma ([\d.]+)", []),
    "shuffled": ("Long sequence length (tokens), 3 orders each", r"long seq (\d+) tok", []),
    "balanced": ("Sequences (768-1024 tokens each)", r"^(\d+) seqs", []),
}

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e4e3df"
REF = "#9a9893"


def parse_x(labels: pd.Series, pattern: str):
    """x per workload, or None if any label doesn't match."""
    xs = []
    for lab in labels:
        m = re.search(pattern, lab) if isinstance(lab, str) else None
        if not m:
            return None
        xs.append(float(m.group(1)))
    return np.array(xs)


def style(ax, ylabel):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, length=0, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)


def draw(ax, x, df, col, color, lo_col=None, hi_col=None, line=True):
    g = df.assign(x=x).groupby("x")
    mean = g[col].mean()
    if lo_col in df.columns and hi_col in df.columns:
        ax.fill_between(mean.index, g[lo_col].min(), g[hi_col].max(), color=color,
                        alpha=0.15, linewidth=0)
    ax.plot(mean.index, mean.values, color=color, linewidth=2 if line else 0, marker="o",
            markersize=5)
    if g.size().max() > 1:   # replicates: show each one
        ax.scatter(x, df[col], color=color, s=10, alpha=0.4, linewidths=0)


def plot_dataset(ds_dir: str):
    dataset = os.path.basename(os.path.normpath(ds_dir))
    kt = pd.read_csv(os.path.join(ds_dir, "kernel_times.csv")).sort_values("workload")
    kt = kt.reset_index(drop=True)
    series = series_for(kt)
    if not series:
        print(f"{dataset}: no kernel-time columns; skipped")
        return

    lb_path = os.path.join(ds_dir, "lower_bound.csv")
    eff = None
    if os.path.exists(lb_path):
        lb = pd.read_csv(lb_path)
        eff = kt[["workload"]].merge(lb, on="workload", how="left")
        if not any(f"{c}_kernel_eff" in eff.columns for c, _, _ in series):
            eff = None

    title, pattern, refs = X_SPECS.get(re.sub(r"_split.*$", "", dataset), (None, None, []))
    x = parse_x(kt["label"], pattern) if pattern and "label" in kt.columns else None
    categorical = x is None
    if categorical:
        x = np.arange(len(kt), dtype=float)
        ticks = kt["label"].str.replace(" tok", "").tolist() if "label" in kt.columns else [f"w{w}" for w in kt["workload"]]
        title, refs = "Workload", []

    panels = 2 if eff is not None else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.4 * panels, 4.0), dpi=150, squeeze=False)
    axes = axes[0]
    for col, _, color in series:
        draw(axes[0], x, kt, col, color, f"{col}_min", f"{col}_max", line=not categorical)
        if eff is not None and f"{col}_kernel_eff" in eff.columns:
            draw(axes[1], x, eff, f"{col}_kernel_eff", color, line=not categorical)
    style(axes[0], "Kernel time (ms)")
    axes[0].set_ylim(bottom=0)
    if eff is not None:
        style(axes[1], "Efficiency vs lower bound (1.0 = optimal)")
        axes[1].axhline(1.0, color=REF, linestyle="--", linewidth=1)
        # can exceed 1: the bound assumes a tile runs on one block, which stealing breaks
        top = np.nanmax(eff[[f"{c}_kernel_eff" for c, _, _ in series
                             if f"{c}_kernel_eff" in eff.columns]].to_numpy())
        axes[1].set_ylim(0, max(1.05, top + 0.05))

    ux = np.unique(x)
    log_x = not categorical and ux.min() > 0 and ux.max() / ux.min() >= 8
    for ax in axes:
        if log_x:
            ax.set_xscale("log", base=2)
        ax.set_xticks(ux)
        if categorical:
            ax.set_xticklabels(ticks, rotation=30, ha="right", fontsize=7)
        else:
            ax.set_xticklabels([f"{v:g}" for v in ux])
            ax.minorticks_off()
        ax.set_xlabel(title, color=TEXT_MUTED, fontsize=9)
        for xv, name in refs:
            ax.axvline(xv, color=REF, linestyle=":", linewidth=1)
            ax.text(xv, 1.0, f" {name}", transform=ax.get_xaxis_transform(), fontsize=7,
                    color=TEXT_MUTED, va="top")

    handles = [Line2D([], [], color=color, linewidth=2, marker="o", markersize=5, label=label)
               for _, label, color in series]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=len(handles),
               frameon=False, fontsize=8, labelcolor=TEXT)
    band = " (band = min-max of runs)" if any(f"{c}_min" in kt.columns for c, _, _ in series) else ""
    fig.suptitle(f"{dataset}: kernel time{band} and efficiency vs {title[0].lower() + title.split(' (')[0][1:]}",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=5)
    out = os.path.join(ds_dir, "trends.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"{dataset}: wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", default="data")
    args = parser.parse_args()
    dirs = sorted(os.path.dirname(p) for p in
                  glob.glob(os.path.join(args.data_dir, "*", "kernel_times.csv")))
    if not dirs:
        raise SystemExit(f"No kernel_times.csv files found under {args.data_dir}/")
    for d in dirs:
        plot_dataset(d)


if __name__ == "__main__":
    main()
