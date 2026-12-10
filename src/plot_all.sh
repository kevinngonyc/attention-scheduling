#!/usr/bin/env bash
# Lower bounds, kernel/total time bar charts, and Gantt charts for every dataset.
# Usage: ./plot_all.sh [data_dir]   (default: data)
set -e
DATA=${1:-data}
HERE=$(cd "$(dirname "$0")" && pwd)
export MPLBACKEND=Agg   # no display needed (e.g. over ssh)

python3 "$HERE/lower_bound.py" "$DATA"   # first: the bar charts draw its lower bound
python3 "$HERE/plot_kernel_times.py" "$DATA"
python3 "$HERE/plot_total_times.py" "$DATA"
python3 "$HERE/plot_trends.py" "$DATA"
for d in "$DATA"/*/; do
    if find "$d" -maxdepth 1 -name 'sm_info_w_*_*.csv' | grep -q .; then
        python3 "$HERE/plot_gantt.py" "$d"
    fi
done
