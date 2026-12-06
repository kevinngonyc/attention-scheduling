#!/usr/bin/env python3
"""Plot total (schedule construction + kernel) time per schedule from
data/*/kernel_times.csv.

Every <method>_total column is drawn as its own line, labelled and colored the
same way as in plot_kernel_times.py. For each dataset, one figure is produced
per x-variable that actually varies (same rule as plot_kernel_times.py).

Also prints, per dataset and method, the largest share of total time spent
building the schedule, to show where scheduling cost is not amortized.

Usage:
    python3 plot_total_times.py [data_dir] [--show]

If lower_bound.py has written <dataset>/lower_bound.csv, its lb_kernel is drawn
as a dashed "Lower bound" line (scheduling time is >= 0, so it bounds totals too).

Figures are written next to each CSV as <dataset>/total_times_<x>.png.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

from plot_kernel_times import (FALLBACK_COLORS, FALLBACK_MARKERS, SERIES_STYLE, TEXT,
                               TEXT_MUTED, X_LABELS, X_VARS, draw_lower_bound,
                               ends_separated, is_varying, style_axes, with_lower_bound)

SUFFIX = "_total"


def total_series(df: pd.DataFrame):
    """(column, method, label, color, marker) for each <method>_total column."""
    series, extra = [], 0
    for col in df.columns:
        if not col.endswith(SUFFIX) or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        method = col[: -len(SUFFIX)]
        if method in SERIES_STYLE:
            label, color, marker = SERIES_STYLE[method]
        else:
            label = method.replace("_", " ").title()
            color = FALLBACK_COLORS[extra % len(FALLBACK_COLORS)]
            marker = FALLBACK_MARKERS[extra % len(FALLBACK_MARKERS)]
            extra += 1
        series.append((col, method, label, color, marker))
    return series


def plot(df: pd.DataFrame, dataset: str, x: str, series, out_path: str):
    df = df.sort_values(x)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    cols = [c for c, *_ in series]
    y_span = max(df[cols].max().max(), 1e-9)
    # Direct-label line ends only when they won't collide (legend covers the rest)
    label_ends = ends_separated([df[c].iloc[-1] for c in cols], y_span)
    for col, _, label, color, marker in series:
        ax.plot(df[x], df[col], color=color, linewidth=2, marker=marker,
                markersize=6, markeredgecolor="white", markeredgewidth=1.2,
                label=label)
        if label_ends:
            ax.annotate(label, (df[x].iloc[-1], df[col].iloc[-1]),
                        xytext=(6, 0), textcoords="offset points",
                        va="center", color=TEXT, fontsize=9)

    if x == "num_seqs" and df[x].min() > 0 and df[x].max() / df[x].min() >= 8:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(df[x].unique()))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    ax.set_xlabel(X_LABELS[x], color=TEXT_MUTED)
    draw_lower_bound(ax, df, x)
    ax.set_ylabel("Total time: schedule + kernel (ms)", color=TEXT_MUTED)
    ax.set_title(f"{dataset}: total time vs. {X_LABELS[x].lower()}",
                 color=TEXT, loc="left", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.margins(x=0.08)
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def print_overhead(df: pd.DataFrame, series):
    """Largest schedule share of total time per method, when *_sched is present."""
    parts = []
    for col, method, label, _, _ in series:
        sched = f"{method}_sched"
        if sched not in df.columns:
            continue
        share = (df[sched] / df[col].where(df[col] > 0)).max() * 100
        parts.append(f"{label} {share:.2f}%")
    if parts:
        print("  max schedule share of total: " + ", ".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", default="data")
    parser.add_argument("--show", action="store_true", help="also open figures interactively")
    args = parser.parse_args()

    csvs = sorted(glob.glob(os.path.join(args.data_dir, "*", "kernel_times.csv")))
    if not csvs:
        raise SystemExit(f"No kernel_times.csv files found under {args.data_dir}/")

    for csv in csvs:
        dataset = os.path.basename(os.path.dirname(csv))
        df = with_lower_bound(pd.read_csv(csv), csv)
        series = total_series(df)
        if not series:
            print(f"{dataset}: no *_total columns; skipped (rerun to regenerate the CSV)")
            continue
        xs = [x for x in X_VARS if x in df.columns and is_varying(df[x])]
        skipped = [x for x in X_VARS if x in df.columns and x not in xs]
        print(f"{dataset}: plotting {[m for _, m, *_ in series]} vs. {xs or 'nothing'}"
              + (f" (skipped {skipped})" if skipped else ""))
        print_overhead(df, series)
        for x in xs:
            out = os.path.join(os.path.dirname(csv), f"total_times_{x}.png")
            plot(df, dataset, x, series, out)
            print(f"  wrote {out}")

    if args.show:
        for png in sorted(glob.glob(os.path.join(args.data_dir, "*", "total_times_*.png"))):
            img = plt.imread(png)
            plt.figure(figsize=(6.4, 4.2))
            plt.imshow(img)
            plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
