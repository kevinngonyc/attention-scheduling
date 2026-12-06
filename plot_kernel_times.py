#!/usr/bin/env python3
"""Plot kernel times per schedule from data/*/kernel_times.csv.

Every column that is not an x-variable, "workload", *_sched (schedule-build time)
or *_total (schedule + kernel) is treated as a schedule's
kernel time and drawn as its own line, so new schedules need no script changes
(add an entry to SERIES_STYLE to give one a nicer label or fixed color).

For each dataset, one figure is produced per x-variable (num_seqs, num_tiles,
imbalance) that actually varies. A variable is skipped when a single value accounts
for more than MODE_THRESHOLD of the rows (e.g. num_seqs = 64 in every row).

Usage:
    python3 plot_kernel_times.py [data_dir] [--show]

If lower_bound.py has written <dataset>/lower_bound.csv, its lb_kernel is drawn
as a dashed "Lower bound" line.

Figures are written next to each CSV as <dataset>/kernel_times_<x>.png.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

X_VARS = ["num_seqs", "num_tiles", "imbalance", "skew"]
NON_SERIES = set(X_VARS) | {"workload", "lb_kernel"}
SERIES_STYLE = {  # column -> (label, color, marker)
    "naive": ("Naive", "#2a78d6", "o"),
    "lpt": ("LPT", "#eb6834", "s"),
    "online": ("Online", "#1baa7a", "^"),
    "online_lpt": ("Online LPT", "#8a5cd1", "D"),
}
FALLBACK_COLORS = ["#d6457a", "#b08a00", "#3b9fbf", "#7a7a7a"]
FALLBACK_MARKERS = ["v", "P", "X", "*"]
MODE_THRESHOLD = 0.5  # skip x if the most common value covers > this fraction
X_LABELS = {"num_seqs": "Number of sequences", "num_tiles": "Number of tiles",
            "imbalance": "Imbalance (max / mean sequence length)", "skew": "Skew"}

TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"


def is_varying(col: pd.Series) -> bool:
    values = col.round(3)
    if values.nunique() <= 1:
        return False
    mode_frac = values.value_counts().iloc[0] / len(values)
    return mode_frac <= MODE_THRESHOLD


def series_for(df: pd.DataFrame):
    """(column, label, color, marker) for each kernel-time column, in CSV order."""
    series, extra = [], 0
    for col in df.columns:
        if (col in NON_SERIES or col.endswith(("_sched", "_total"))
                or not pd.api.types.is_numeric_dtype(df[col])):
            continue
        if col in SERIES_STYLE:
            series.append((col, *SERIES_STYLE[col]))
        else:
            series.append((col, col.replace("_", " ").title(),
                           FALLBACK_COLORS[extra % len(FALLBACK_COLORS)],
                           FALLBACK_MARKERS[extra % len(FALLBACK_MARKERS)]))
            extra += 1
    return series


def ends_separated(ends, y_span, min_gap=0.06) -> bool:
    """True when every pair of line ends is at least min_gap * y_span apart."""
    ends = sorted(ends)
    return all((b - a) / y_span > min_gap for a, b in zip(ends, ends[1:]))


LB_COL = "lb_kernel"
LB_COLOR = "#52514e"


def with_lower_bound(df: pd.DataFrame, csv_path: str) -> pd.DataFrame:
    """Add the lb_kernel column from lower_bound.csv next to csv_path, if present
    (written by lower_bound.py)."""
    lb_path = os.path.join(os.path.dirname(csv_path), "lower_bound.csv")
    if not os.path.exists(lb_path) or "workload" not in df.columns:
        return df
    lb = pd.read_csv(lb_path)
    if LB_COL not in lb.columns:
        return df
    return df.merge(lb[["workload", LB_COL]], on="workload", how="left")


def draw_lower_bound(ax, df: pd.DataFrame, x: str):
    if LB_COL in df.columns and df[LB_COL].notna().any():
        ax.plot(df[x], df[LB_COL], color=LB_COLOR, linewidth=1.3, linestyle="--",
                label="Lower bound")


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(df: pd.DataFrame, dataset: str, x: str, series, out_path: str):
    df = df.sort_values(x)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    cols = [c for c, _, _, _ in series]
    y_span = max(df[cols].max().max(), 1e-9)
    # Direct-label line ends only when they won't collide (legend covers the rest)
    label_ends = ends_separated([df[c].iloc[-1] for c in cols], y_span)
    for col, label, color, marker in series:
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
    ax.set_ylabel("Kernel time (ms)", color=TEXT_MUTED)
    ax.set_title(f"{dataset}: kernel time vs. {X_LABELS[x].lower()}",
                 color=TEXT, loc="left", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.margins(x=0.08)
    style_axes(ax)
    ax.legend(frameon=False, labelcolor=TEXT, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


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
        series = series_for(df)
        if not series:
            print(f"{dataset}: no kernel-time columns; skipped")
            continue
        xs = [x for x in X_VARS if x in df.columns and is_varying(df[x])]
        skipped = [x for x in X_VARS if x in df.columns and x not in xs]
        print(f"{dataset}: plotting {[c for c, *_ in series]} vs. {xs or 'nothing'}"
              + (f" (skipped {skipped})" if skipped else ""))
        for x in xs:
            out = os.path.join(os.path.dirname(csv), f"kernel_times_{x}.png")
            plot(df, dataset, x, series, out)
            print(f"  wrote {out}")

    if args.show:
        for png in sorted(glob.glob(os.path.join(args.data_dir, "*", "kernel_times_*.png"))):
            img = plt.imread(png)
            plt.figure(figsize=(6.4, 4.2))
            plt.imshow(img)
            plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
