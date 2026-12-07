#!/usr/bin/env python3
"""Makespan lower bound per workload, and how close each policy gets to it.

Tiles are jobs. Every sm_info trace of a workload (naive, lpt, online, ...) runs
every tile once, so each tile has one measurement per trace. Tiles are matched
across traces by q_start (trace row numbers differ: LPT's trace is in LPT order).

Two co-resident blocks share an SM, so a tile's wall-clock duration overstates
the SM time it uses. Each tile is therefore charged its SM-time share,
integral of 1 / n(t) over its interval (n = tiles running on its SM at time t),
and its fastest share across traces is used. With N SMs and S block slots, and
w_1 >= w_2 >= ... each tile's fastest wall-clock duration across traces:

    work     sum(SM-time share) / N   all work spread perfectly over the SMs
    max      w_1                      a tile cannot be split
    pair_k   (k+1) * w_{kS+1}         pigeonhole: of the kS+1 longest tiles,
                                      some slot runs at least k+1 of them
    lb       max of the above

Using the fastest measurement of each tile keeps lb at or below every measured
makespan. It is an empirical bound: more traces (policies) can only tighten it.

Trace makespans (first tile start -> last tile end) are compared to lb directly.
Kernel times also include launch overhead, so lb_kernel = lb + the smallest
(kernel - makespan) seen across policies for that workload.

Columns per policy p (when it has a trace and/or a kernel time):
    p_makespan       trace makespan (ms)
    p_eff            lb / p_makespan          1.0 = optimal schedule
    p_imbalance_gap  p_makespan - lb          time lost to scheduling imbalance
    p_overhead_gap   p_kernel - p_makespan    launch / scheduling-in-kernel cost
    p_kernel_eff     lb_kernel / p_kernel

N and S default to the SMs seen and (N x most co-resident blocks per SM) across
every trace under data_dir; override with --sms / --slots ("Max Blocks" printed
by the program is S).

Usage:
    python3 lower_bound.py [data_dir] [--sms N] [--slots S]

Writes <dataset>/lower_bound.csv next to each kernel_times.csv.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from plot_gantt import assign_lanes, find_traces, load, schedule_key
from plot_kernel_times import series_for

def infer_machine(data_dir: str):
    """(SMs, block slots) seen across every trace under data_dir."""
    sms, lanes = set(), 1
    for path in glob.glob(os.path.join(data_dir, "*", "sm_info_w_*_*.csv")):
        df = assign_lanes(load(path))
        sms |= set(df["smid"])
        lanes = max(lanes, int(df["lane"].max()) + 1)
    return len(sms), len(sms) * lanes


def sm_time_share(df: pd.DataFrame) -> np.ndarray:
    """Per tile (row order of df): integral of 1 / n(t) over its interval in ms,
    where n(t) is the number of tiles running on its SM at time t."""
    share = np.zeros(len(df))
    for _, g in df.groupby("smid"):
        rows = np.flatnonzero(df["smid"].to_numpy() == g["smid"].iloc[0])
        s, e = g["start_ns"].to_numpy(), g["end_ns"].to_numpy()
        cuts = np.unique(np.concatenate([s, e]))
        for a, b in zip(cuts[:-1], cuts[1:]):
            active = (s <= a) & (e >= b)
            n = active.sum()
            if n:
                share[rows[active]] += (b - a) / n
    return share / 1e6


def bounds_for(traces: dict, num_sms: int, slots: int):
    """(lb, {bound name: value}, {policy: makespan ms}) for one workload."""
    frames = {}
    for p, path in traces.items():
        if p.endswith("stealing"):  # traces owners only; helped tiles look shorter than their work
            continue
        df = load(path).reset_index(drop=True)
        df["share_ms"] = sm_time_share(df)
        df["dur_ms"] = df["end_ms"] - df["start_ms"]
        frames[p] = df
    per_tile = pd.concat(frames.values()).groupby(["q_start", "kv_start"])
    share = per_tile["share_ms"].min()
    w = np.sort(per_tile["dur_ms"].min().to_numpy())[::-1]

    bounds = {"work": share.sum() / num_sms, "max": w[0]}
    k = 1
    while k * slots < len(w):
        bounds[f"pair{k}"] = (k + 1) * w[k * slots]
        k += 1
    makespans = {p: df["end_ms"].max() for p, df in frames.items()}
    return max(bounds.values()), bounds, makespans


def process_dataset(ds_dir: str, num_sms: int, slots: int):
    dataset = os.path.basename(os.path.normpath(ds_dir))
    traces = find_traces(ds_dir)
    if not traces:
        print(f"{dataset}: no sm_info traces; skipped")
        return
    kt_path = os.path.join(ds_dir, "kernel_times.csv")
    kernel = pd.read_csv(kt_path).set_index("workload") if os.path.exists(kt_path) else None
    kernel_policies = {c for c, *_ in series_for(kernel)} if kernel is not None else set()

    rows = []
    for w in sorted(traces):
        lb, bounds, makespans = bounds_for(traces[w], num_sms, slots)
        row = {"workload": w, "lb": lb,
               "binding": max(bounds, key=bounds.get),
               "lb_work": bounds["work"], "lb_max": bounds["max"],
               "lb_pair": max((v for b, v in bounds.items() if b.startswith("pair")),
                              default=np.nan)}

        policies = sorted(set(makespans) | kernel_policies, key=schedule_key)
        overheads = []
        for p in policies:
            ms = makespans.get(p, np.nan)
            has_kt = p in kernel_policies and w in kernel.index
            kt = kernel.at[w, p] if has_kt else np.nan
            row[f"{p}_makespan"] = ms
            row[f"{p}_eff"] = lb / ms if ms > 0 else np.nan
            row[f"{p}_imbalance_gap"] = ms - lb
            row[f"{p}_overhead_gap"] = kt - ms
            row[f"{p}_kernel"] = kt
            if not np.isnan(kt - ms):
                overheads.append(kt - ms)
        row["overhead_ms"] = max(min(overheads), 0.0) if overheads else 0.0
        row["lb_kernel"] = lb + row["overhead_ms"]
        for p in policies:
            kt = row.pop(f"{p}_kernel")
            row[f"{p}_kernel_eff"] = row["lb_kernel"] / kt if kt > 0 else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    out_path = os.path.join(ds_dir, "lower_bound.csv")
    out.to_csv(out_path, index=False, float_format="%.6g")

    eff_cols = [c for c in out.columns if c.endswith("_kernel_eff")]
    show = out[["workload", "lb", "binding"] + eff_cols].copy()
    show.columns = [c.replace("_kernel_eff", "") for c in show.columns]
    print(f"\n{dataset}: kernel-time efficiency (lb_kernel / kernel; 1.0 = optimal)")
    print(show.round(3).to_string(index=False))
    print(f"  wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", default="data")
    parser.add_argument("--sms", type=int, help="SM count (default: inferred from traces)")
    parser.add_argument("--slots", type=int, help="block slots (default: inferred from traces)")
    args = parser.parse_args()

    seen_sms, seen_slots = infer_machine(args.data_dir)
    num_sms, slots = args.sms or seen_sms, args.slots or seen_slots
    if not num_sms:
        raise SystemExit(f"No sm_info traces under {args.data_dir}/")
    print(f"SMs = {num_sms}, slots = {slots}"
          + ("" if args.sms and args.slots else " (inferred from traces)"))

    for ds_dir in sorted(glob.glob(os.path.join(args.data_dir, "*", ""))):
        process_dataset(ds_dir, num_sms, slots)


if __name__ == "__main__":
    main()
