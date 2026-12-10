#!/usr/bin/env python3
"""Gantt chart of per-tile SM traces, one panel per schedule.

Reads every data/<name>/sm_info_w_<w>_<schedule>.csv for a workload (e.g. naive,
lpt, online, online_lpt) and draws one panel per schedule found, one row per SM, with one lane per co-resident block. Tiles from the
longest sequence are highlighted. Also prints a summary per schedule, including
how many SMs ran two long tiles at the same time.

Usage:
    python3 plot_gantt.py data/descending 3     # one workload
    python3 plot_gantt.py data/descending       # every workload with any trace

Writes data/<name>/gantt_w<w>.png.
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

SCHEDULE_ORDER = ["naive", "lpt", "online", "online_lpt"]  # panel order; others go after
SCHEDULE_LABELS = {"naive": "Naive", "lpt": "LPT", "online": "Online",
                   "online_lpt": "Online LPT", "sm_aware": "SM-Aware",
                   "stealing": "Work Stealing"}
TRACE_RE = re.compile(r"sm_info_w_(\d+)_(\w+)\.csv$")
LONG_COLOR = "#eb6834"
OTHER_COLOR = "#2a78d6"
SPLIT_COLOR = "#00b894"
HELPER_COLOR = "#6a4ce2"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"


def find_traces(data_dir: str):
    """{workload: {schedule: path}} for every sm_info trace in data_dir."""
    traces = {}
    for path in glob.glob(os.path.join(data_dir, "sm_info_w_*_*.csv")):
        m = TRACE_RE.search(os.path.basename(path))
        if m:
            traces.setdefault(int(m.group(1)), {})[m.group(2)] = path
    return traces


def schedule_key(sched: str):
    if sched in SCHEDULE_ORDER:
        return (0, SCHEDULE_ORDER.index(sched), sched)
    return (1, 0, sched)


def label(sched: str) -> str:
    return SCHEDULE_LABELS.get(sched, sched.replace("_", " ").title())


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    t0 = df["start_ns"].min()
    df["start_ms"] = (df["start_ns"] - t0) / 1e6
    df["end_ms"] = (df["end_ns"] - t0) / 1e6
    df["kv_len"] = df["kv_end"] - df["kv_start"]
    return df


def assign_lanes(df: pd.DataFrame) -> pd.DataFrame:
    """Per SM, pack tiles into lanes so no two tiles in a lane overlap."""
    df = df.sort_values(["smid", "start_ns", "end_ns"]).copy()
    lanes = []
    for _, group in df.groupby("smid", sort=False):
        lane_ends = []  # last end_ns in each lane
        for start, end in zip(group["start_ns"], group["end_ns"]):
            for lane, last_end in enumerate(lane_ends):
                if last_end <= start:
                    lane_ends[lane] = end
                    break
            else:
                lane = len(lane_ends)
                lane_ends.append(end)
            lanes.append(lane)
    df["lane"] = lanes
    return df


def max_concurrent(intervals) -> int:
    """Largest number of intervals open at the same instant (touching ends don't count)."""
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals],
                    key=lambda x: (x[0], x[1]))
    best = cur = 0
    for _, delta in events:
        cur += delta
        best = max(best, cur)
    return best


def summarize(name: str, df: pd.DataFrame, long_mask: pd.Series):
    long = df[long_mask]
    dur = long["end_ms"] - long["start_ms"]
    per_sm = long.groupby("smid")
    paired = sum(1 for _, g in per_sm if max_concurrent(zip(g["start_ns"], g["end_ns"])) >= 2)
    print(f"  {name:10s} makespan={df['end_ms'].max():7.3f} ms | "
          f"long tiles={len(long)} on {per_sm.ngroups} SMs, "
          f"SMs with 2+ long tiles at once={paired} | "
          f"long tile ms: first start={long['start_ms'].min():.3f} "
          f"last end={long['end_ms'].max():.3f} "
          f"mean dur={dur.mean():.3f} max dur={dur.max():.3f} | "
          f"SMs seen={df['smid'].nunique()} lanes/SM={df['lane'].max() + 1}")


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_workload(data_dir: str, w: int, paths: dict, cols: int = 1, out: str = None):
    schedules = sorted(paths, key=schedule_key)
    traces = {s: assign_lanes(load(paths[s])) for s in schedules}
    max_kv = max(df["kv_len"].max() for df in traces.values())
    smids = sorted(set().union(*(set(df["smid"]) for df in traces.values())))
    row_of = {sm: i for i, sm in enumerate(smids)}  # SM ids may have gaps
    n_lanes = max(df["lane"].max() for df in traces.values()) + 1
    xmax = max(df["end_ms"].max() for df in traces.values())

    print(f"{data_dir} workload {w} (long tile = kv length {max_kv}; "
          f"schedules: {', '.join(schedules)})")
    n = len(schedules)
    rows = -(-n // cols)
    if cols == 1:
        figsize = (11, 2 + 0.17 * len(smids) * n)
    else:
        figsize = (6 * cols, 1 + 0.075 * len(smids) * rows)
    fig, grid = plt.subplots(rows, cols, figsize=figsize, sharex=True, dpi=150, squeeze=False)
    axes = grid.flatten()[:n]
    for ax in grid.flatten()[n:]:
        ax.set_visible(False)
    small = cols > 1
    lane_h = 1.0 / n_lanes
    has_long = has_split = has_helper = False
    for ax, sched in zip(axes, schedules):
        df = traces[sched]
        # stealing traces have one row per participant; participant > 0 is a helper
        if "participant" in df.columns:
            is_helper = df["participant"] > 0
        else:
            is_helper = pd.Series(False, index=df.index)
        # pieces of a split tile share their q_start; unsplit tiles have a unique one
        is_piece = df[~is_helper].duplicated("q_start", keep=False).reindex(df.index, fill_value=False)
        whole = df[~is_piece & ~is_helper]
        long_mask = ~is_piece & ~is_helper & (df["kv_len"] == whole["kv_len"].max()) & ~is_piece.any()
        summarize(sched, df, long_mask | is_piece)
        if is_helper.any():
            h = df[is_helper]
            print(f"  {'':10s} helpers: {len(h)} joins on {h['tile'].nunique()} tiles, "
                  f"first join={h['start_ms'].min():.3f} ms, "
                  f"helper time={(h['end_ms'] - h['start_ms']).sum():.3f} block-ms")
        has_long |= bool(long_mask.any())
        has_split |= bool(is_piece.any())
        has_helper |= bool(is_helper.any())

        y = df["smid"].map(row_of) + df["lane"] * lane_h
        dur = df["end_ms"] - df["start_ms"]
        for sel, color in ((~is_piece & ~long_mask & ~is_helper, OTHER_COLOR),
                           (long_mask, LONG_COLOR),
                           (is_piece, SPLIT_COLOR),
                           (is_helper, HELPER_COLOR)):
            ax.barh(y[sel], dur[sel], left=df["start_ms"][sel],
                    height=lane_h * 0.85, align="edge", color=color,
                    edgecolor="white", linewidth=0.3)

        makespan = df["end_ms"].max()
        ax.axvline(makespan, color=TEXT_MUTED, linestyle="--", linewidth=1)
        ax.set_title(f"{label(sched)}: makespan {makespan:.3f} ms",
                     loc="left", color=TEXT, fontsize=11)
        if small:  # label every 5th SM so the ticks stay readable
            ticks = [i for i in range(len(smids)) if smids[i] % 5 == 0]
            ax.set_yticks([i + 0.5 for i in ticks])
            ax.set_yticklabels([smids[i] for i in ticks], fontsize=8)
        else:
            ax.set_yticks([i + 0.5 for i in range(len(smids))])
            ax.set_yticklabels(smids, fontsize=6)
        ax.set_ylim(len(smids), 0)
        ax.set_ylabel("SM id", color=TEXT_MUTED)
        style_axes(ax)

    for ax in (grid[-1, :] if small else axes[-1:]):
        ax.set_xlabel("Time since first tile start (ms)", color=TEXT_MUTED)
        ax.tick_params(labelbottom=True)
    axes[-1].set_xlim(0, xmax * 1.02)
    handles = ([Patch(color=LONG_COLOR, label="Longest tile")] if has_long else []) + \
              ([Patch(color=SPLIT_COLOR, label="Split piece")] if has_split else []) + \
              ([Patch(color=HELPER_COLOR, label="Helper (stolen chunks)")] if has_helper else []) + \
              [Patch(color=OTHER_COLOR, label="Other tiles")]
    if small:
        fig.legend(handles=handles, frameon=False, labelcolor=TEXT, loc="upper right",
                   fontsize=9, ncol=len(handles), bbox_to_anchor=(1, 1))
    else:
        axes[0].legend(handles=handles,
                       frameon=False, labelcolor=TEXT, loc="upper right", fontsize=8,
                       bbox_to_anchor=(1, 1.12), ncol=len(handles))
    title = f"{os.path.basename(os.path.normpath(data_dir))} workload {w}"
    kt = os.path.join(data_dir, "kernel_times.csv")
    if os.path.exists(kt):
        df_kt = pd.read_csv(kt)
        if "label" in df_kt.columns and w in set(df_kt["workload"]):
            title += f" ({df_kt.set_index('workload').at[w, 'label']})"
    fig.suptitle(f"{title}: tiles per SM",
                 x=0.01, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if small else None)
    out = out or os.path.join(data_dir, f"gantt_w{w}.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", help="e.g. data/descending")
    parser.add_argument("workload", nargs="?", type=int, help="workload index (default: all)")
    parser.add_argument("--cols", type=int, default=1, help="panels per row (default 1)")
    parser.add_argument("-o", "--out", help="output path (only with a single workload)")
    args = parser.parse_args()

    traces = find_traces(args.data_dir)
    if not traces:
        raise SystemExit(f"No sm_info_w_*_*.csv files in {args.data_dir}")
    workloads = [args.workload] if args.workload is not None else sorted(traces)
    for w in workloads:
        if w not in traces:
            print(f"workload {w}: no traces in {args.data_dir}; skipped")
            continue
        plot_workload(args.data_dir, w, traces[w], cols=args.cols,
                      out=args.out if args.workload is not None else None)


if __name__ == "__main__":
    main()
