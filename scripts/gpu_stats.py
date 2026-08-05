"""Aggregate nvidia-smi sampling CSV into summary stats.

Usage: python gpu_stats.py sample.csv [gpu_count]
"""

import csv
import sys


def main():
    path = sys.argv[1]
    gpus = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    utils = [[] for _ in range(gpus)]
    mems = [[] for _ in range(gpus)]
    with open(path) as f:
        for row in csv.DictReader(f):
            pass  # header line handled by DictReader
    # file may be prefixed with a warning line; reparse robustly
    rows = []
    with open(path) as f:
        for line in f:
            if "," in line and "%" in line:
                rows.append(line.strip())
    for line in rows:
        parts = [p.strip() for p in line.split(",")]
        # format: <index>, <util> %, <mem> MiB  (or without index for 2-gpu queries)
        try:
            if len(parts) >= 3 and "%" in parts[1]:
                pairs = [(parts[1], parts[2])]
            elif len(parts) >= 2 and "%" in parts[0]:
                pairs = [(parts[0], parts[1])]
            else:
                pairs = []
            for i, (u, m) in enumerate(pairs[:gpus]):
                utils[i].append(float(u.replace("%", "")))
                mems[i].append(float(m.replace("MiB", "")))
        except (ValueError, IndexError):
            pass
    out = {}
    for i in range(gpus):
        if utils[i]:
            out[f"gpu{i}_util_avg"] = round(sum(utils[i]) / len(utils[i]), 1)
            out[f"gpu{i}_util_max"] = max(utils[i])
            out[f"gpu{i}_mem_avg_mb"] = round(sum(mems[i]) / len(mems[i]))
            out[f"gpu{i}_mem_peak_mb"] = max(mems[i])
    if out:
        n = len(utils[0]) if utils[0] else 0
        out["samples"] = n
    print(__import__("json").dumps(out, indent=2))


if __name__ == "__main__":
    main()
