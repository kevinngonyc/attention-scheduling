#!/usr/bin/env python3
"""Bar charts of total (schedule construction + kernel) time per schedule from
data/*/kernel_times.csv.

Same layout as plot_kernel_times.py: one figure per dataset, one panel per
workload, one horizontal bar per <method>_total column. Each bar is split into a
solid kernel segment and a hatched schedule-construction segment (<method>_sched),
so scheduling overhead is visible where it matters (e.g. LPT on short kernels).

Also prints, per dataset and method, the largest share of total time spent
building the schedule, to show where scheduling cost is not amortized.

If lower_bound.py has written <dataset>/lower_bound.csv, its lb_kernel is drawn
as a dashed "Lower bound" line (scheduling time is >= 0, so it bounds totals too).

Usage:
    python3 plot_total_times.py [data_dir] [--show]

Figures are written next to each CSV as <dataset>/total_times.png.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

from plot_kernel_times import FALLBACK_COLORS, SERIES_STYLE, plot_bars, with_lower_bound

SUFFIX = "_total"


def total_series(df: pd.DataFrame):
    """(column, label, color) for each <method>_total column, in CSV order."""
    series, extra = [], 0
    for col in df.columns:
        if not col.endswith(SUFFIX) or not pd.api.types.is_numeric_dtype(df[col]):
            continue
        method = col[: -len(SUFFIX)]
        if method in SERIES_STYLE:
            label, color = SERIES_STYLE[method]
        else:
            label = method.replace("_", " ").title()
            color = FALLBACK_COLORS[extra % len(FALLBACK_COLORS)]
            extra += 1
        series.append((col, label, color))
    return series


def sched_col(total_col: str) -> str:
    return total_col[: -len(SUFFIX)] + "_sched"


def print_overhead(df: pd.DataFrame, series):
    """Largest schedule share of total time per method, when *_sched is present."""
    parts = []
    for col, label, _ in series:
        sched = sched_col(col)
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
        out = os.path.join(os.path.dirname(csv), "total_times.png")
        plot_bars(df, dataset, series, "Total time", out, seg_col=sched_col)
        print(f"{dataset}: wrote {out}")
        print_overhead(df, series)

    if args.show:
        for png in sorted(glob.glob(os.path.join(args.data_dir, "*", "total_times.png"))):
            plt.figure(figsize=(10, 6))
            plt.imshow(plt.imread(png))
            plt.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
