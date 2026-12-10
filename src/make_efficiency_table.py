#!/usr/bin/env python3
"""LaTeX table of kernel efficiency (lb_kernel / kernel time) for every workload and schedule.

Reads <data_dir>/<set>/kernel_times.csv and lower_bound.csv (run lower_bound.py first).
The best schedule in each row is bolded. Writes a booktabs tabular to --out.

Usage:
    python3 make_efficiency_table.py [data_dir] [-o final_writeup/tables/efficiency.tex]
"""

import argparse
import os
import re

import pandas as pd

SETS = [("ascending", "Ascending"), ("descending", "Descending"), ("shuffled", "Shuffled"),
        ("count", "Count"), ("grain", "Grain"), ("lognormal", "Lognormal"),
        ("balanced", "Balanced"), ("offby1", "Off-by-one")]
POLICIES = ["naive", "lpt", "online", "online_lpt", "sm_aware", "stealing"]
HEADERS = ["Naive", "LPT", "Online", "Online LPT", "SM-Aware", "Stealing"]


def short_label(ds, label):
    """Compact description of what each workload varies."""
    if ds in ("ascending", "descending"):
        return re.sub(r"long seq (\d+) tok.*", r"long seq \1 tok", label)
    if ds == "shuffled":
        return re.sub(r"long seq (\d+) tok, order seed (\d+)", r"long seq \1 tok, order \2", label)
    if ds == "count":
        return re.sub(r"(\d+) long seqs = (\d+) tiles.*", r"\1 long seq(s), \2 long tiles", label)
    if ds == "grain":
        return re.sub(r"(\d+) x (\d+) tok = .*", r"\1 $\\times$ \2 tok", label)
    if ds == "lognormal":
        return re.sub(r"sigma ([\d.]+), seed (\d+)", r"$\\sigma$ = \1, seed \2", label)
    if ds == "balanced":
        return re.sub(r"(\d+) seqs of .*", r"\1 seqs", label)
    return label.replace(" x ", r" $\times$ ")


def bold_best(vals):
    """Format to 2 decimals, bolding every value that ties for the best once rounded."""
    shown = [round(v, 2) for v in vals]
    best = max(shown)
    return [(r"\textbf{%.2f}" if v == best else "%.2f") % v for v in shown]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("-o", "--out", default="final_writeup/tables/efficiency.tex")
    args = ap.parse_args()

    lines = [r"\begin{tabular}{ll" + "r" * len(POLICIES) + "}", r"\toprule",
             "Set & Workload & " + " & ".join(HEADERS) + r" \\", r"\midrule"]
    all_rows = []
    for i, (ds, name) in enumerate(SETS):
        k = pd.read_csv(os.path.join(args.data_dir, ds, "kernel_times.csv"))
        lb = pd.read_csv(os.path.join(args.data_dir, ds, "lower_bound.csv"))
        df = k[["workload", "label"]].merge(lb, on="workload")
        if i:
            lines.append(r"\midrule")
        for j, r in df.iterrows():
            vals = [r[f"{p}_kernel_eff"] for p in POLICIES]
            all_rows.append(vals)
            cells = bold_best(vals)
            set_cell = name if j == 0 else ""
            lines.append(f"{set_cell} & {short_label(ds, r['label'])} & " + " & ".join(cells) + r" \\")
    means = pd.DataFrame(all_rows).mean().tolist()
    cells = bold_best(means)
    lines += [r"\midrule", rf"\multicolumn{{2}}{{l}}{{Mean (all {len(all_rows)} workloads)}} & "
              + " & ".join(cells) + r" \\", r"\bottomrule", r"\end{tabular}"]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {args.out} ({len(all_rows)} workloads)")


if __name__ == "__main__":
    main()
