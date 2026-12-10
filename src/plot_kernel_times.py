#!/usr/bin/env python3
"""Bar charts of kernel time per schedule from data/*/kernel_times.csv.

One figure per dataset, one panel per workload. Each panel has one horizontal bar
per schedule (named on the axis, value at the tip; the fastest value is bold) on
its own x-scale, so small and large workloads are both readable. Panel titles give
the workload's label (what it tests, from the input file), or for older CSVs without
one its varying parameters (num_seqs, num_tiles, imbalance).

Every column that is not a parameter, "workload", *_sched (schedule-build time),
*_total (schedule + kernel) or lb_kernel is treated as a schedule's kernel time,
so new schedules need no script changes (add an entry to SERIES_STYLE to give
one a nicer label or fixed color).

If lower_bound.py has written <dataset>/lower_bound.csv, its lb_kernel is drawn
as a dashed "Lower bound" line in each panel. Bars are medians of repeated runs; when
the CSV has <schedule>_min / _max columns, whiskers show that min..max range.

Usage:
    python3 plot_kernel_times.py [data_dir] [--show]

Figures are written next to each CSV as <dataset>/kernel_times.png.
"""

import argparse
import glob
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

X_VARS = ["num_seqs", "num_tiles", "imbalance", "skew"]
NON_SERIES = set(X_VARS) | {"workload", "label", "lb_kernel"}
# Categorical slots in fixed order (validated: CVD + normal-vision separation).
SERIES_STYLE = {  # column -> (label, color)
    "naive": ("Naive", "#257de0"),
    "lpt": ("LPT", "#f47230"),
    "online": ("Online", "#00b894"),
    "online_lpt": ("Online LPT", "#f2a600"),
    "sm_aware": ("SM-Aware", "#ee7fac"),
}
FALLBACK_COLORS = ["#008a17", "#6a4ce2", "#ec4647"]
MODE_THRESHOLD = 0.5  # a parameter "varies" unless one value covers > this fraction
X_LABELS = {"num_seqs": "seqs", "num_tiles": "tiles", "imbalance": "imbalance", "skew": "skew"}

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e4e3df"
LB_COLOR = "#52514e"
LB_COL = "lb_kernel"
NCOLS = 3


def is_varying(col: pd.Series) -> bool:
    values = col.round(3)
    if values.nunique() <= 1:
        return False
    mode_frac = values.value_counts().iloc[0] / len(values)
    return mode_frac <= MODE_THRESHOLD


def series_for(df: pd.DataFrame):
    """(column, label, color) for each kernel-time column, in CSV order."""
    series, extra = [], 0
    for col in df.columns:
        if (col in NON_SERIES or col.endswith(("_sched", "_total", "_min", "_max"))
                or not pd.api.types.is_numeric_dtype(df[col])):
            continue
        if col in SERIES_STYLE:
            series.append((col, *SERIES_STYLE[col]))
        else:
            series.append((col, col.replace("_", " ").title(),
                           FALLBACK_COLORS[extra % len(FALLBACK_COLORS)]))
            extra += 1
    return series


def with_lower_bound(df: pd.DataFrame, csv_path: str) -> pd.DataFrame:
    """Add the lb_kernel column from lower_bound.csv next to csv_path, if present."""
    lb_path = os.path.join(os.path.dirname(csv_path), "lower_bound.csv")
    if not os.path.exists(lb_path) or "workload" not in df.columns:
        return df
    lb = pd.read_csv(lb_path)
    if LB_COL not in lb.columns:
        return df
    return df.merge(lb[["workload", LB_COL]], on="workload", how="left")


def panel_title(row: pd.Series, params) -> str:
    if isinstance(row.get("label"), str) and row["label"]:
        return f"w{int(row['workload'])} · {row['label']}"
    parts = [f"w{int(row['workload'])}"]
    for x in params:
        v = row[x]
        parts.append(f"{X_LABELS[x]} {v:.1f}" if x in ("imbalance", "skew") else
                     f"{int(v)} {X_LABELS[x]}")
    return " · ".join(parts)


def spread(row: pd.Series, col: str):
    """(below, above) the bar's value: the min..max of the repeated kernel runs, or (0, 0).
    A *_total bar is shifted by its (fixed) schedule time, so it uses the kernel's spread."""
    method = col[: -len("_total")] if col.endswith("_total") else col
    lo, hi, mid = row.get(f"{method}_min"), row.get(f"{method}_max"), row.get(method)
    if lo is None or hi is None or mid is None or pd.isna(lo) or pd.isna(hi):
        return 0.0, 0.0
    return max(mid - lo, 0.0), max(hi - mid, 0.0)


def style_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, length=0, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))


def plot_bars(df: pd.DataFrame, dataset: str, series, what: str, out_path: str,
              seg_col=None):
    """One panel per workload, one horizontal bar per series.

    series: (method, label, color); the bar length is df[method_col(method)].
    seg_col(method) -> optional column whose value is drawn as a hatched segment
    at the end of the bar (e.g. schedule time inside total time)."""
    params = [x for x in X_VARS if x in df.columns and is_varying(df[x])]
    df = df.sort_values("workload").reset_index(drop=True)
    n, k = len(df), len(series)
    ncols = min(n, NCOLS)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 0.45 + 0.36 * k * nrows + 0.5 * nrows),
                             dpi=150, squeeze=False, sharey=True)
    y = np.arange(k)
    bar_h = min(0.7, 0.7)

    for idx, (ax, (_, row)) in enumerate(zip(axes.flat, df.iterrows())):
        vals = np.array([row[c] for c, _, _ in series], dtype=float)
        colors = [color for _, _, color in series]
        if seg_col is not None:
            segs = np.array([row.get(seg_col(c), 0.0) for c, _, _ in series], dtype=float)
            segs = np.nan_to_num(segs)
            ax.barh(y, vals - segs, height=bar_h, color=colors, edgecolor="white", linewidth=1)
            ax.barh(y, segs, left=vals - segs, height=bar_h, color=colors, edgecolor="white",
                    linewidth=1, hatch="////", alpha=0.55)
        else:
            ax.barh(y, vals, height=bar_h, color=colors, edgecolor="white", linewidth=1)

        err = np.array([spread(row, c) for c, _, _ in series]).T   # 2 x k
        if err.any():
            ax.errorbar(vals, y, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1, capsize=2.5)

        lb = row.get(LB_COL, np.nan)
        if not np.isnan(lb):
            ax.axvline(lb, color=LB_COLOR, linestyle="--", linewidth=1.2)

        best = np.nanmin(vals)
        xmax = np.nanmax(np.append(vals + err[1], lb if not np.isnan(lb) else 0))
        for yi, v, e in zip(y, vals, err[1]):
            if np.isnan(v):
                continue
            ax.text(v + e + xmax * 0.02, yi, f"{v:.3f}", va="center", fontsize=7.5, color=TEXT,
                    fontweight="bold" if v == best else "normal")
        ax.set_xlim(0, xmax * 1.28)
        ax.set_title(panel_title(row, params), loc="left", fontsize=9, color=TEXT)
        style_axes(ax)
        if idx // ncols == nrows - 1 or idx + ncols >= n:
            ax.set_xlabel(f"{what} (ms)", color=TEXT_MUTED, fontsize=8)

    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([label for _, label, _ in series])
    axes[0, 0].invert_yaxis()
    for ax in axes.flat[n:]:
        ax.set_visible(False)

    handles = []
    if seg_col is not None:
        handles += [Patch(facecolor=TEXT_MUTED, label="Kernel"),
                    Patch(facecolor=TEXT_MUTED, hatch="////", alpha=0.55, edgecolor="white",
                          label="Schedule construction")]
    if LB_COL in df.columns and df[LB_COL].notna().any():
        handles.append(Line2D([], [], color=LB_COLOR, linestyle="--", linewidth=1.2,
                              label="Lower bound"))
    if any(c.endswith("_min") for c in df.columns):
        handles.append(Line2D([], [], color=TEXT, linewidth=1, marker="|", markersize=6,
                              label="Min–max of runs"))
    fig.suptitle(f"{dataset}: {what.lower()} per workload (lower is better; fastest in bold)",
                 x=0.01, ha="left", color=TEXT, fontsize=11)
    if handles:
        fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8,
                   labelcolor=TEXT, ncol=len(handles))
    fig.tight_layout(rect=(0, 0, 1, 0.97 if nrows > 1 else 0.93))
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
        out = os.path.join(os.path.dirname(csv), "kernel_times.png")
        plot_bars(df, dataset, series, "Kernel time", out)
        print(f"{dataset}: wrote {out}")

    if args.show:
        for png in sorted(glob.glob(os.path.join(args.data_dir, "*", "kernel_times.png"))):
            plt.figure(figsize=(10, 6))
            plt.imshow(plt.imread(png))
            plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
