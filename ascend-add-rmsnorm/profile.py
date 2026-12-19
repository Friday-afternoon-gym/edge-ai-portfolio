"""Validate the launch sequence before interpreting anonymized msprof tasks."""
import csv
import itertools
from pathlib import Path
import statistics
import sys


def summarize(path):
    with open(path, newline="") as f:
        groups = [[float(row["task_time(us)"]) for row in rows]
                  for is_core, rows in itertools.groupby(csv.DictReader(f),
                      key=lambda r: r["kernel_type"] == "KERNEL_AICORE") if is_core]
    expected = [2, 1] * 12 + [100, 50, 50, 100] * 22
    # Some stream syncs do not emit an EVENT_RECORD when the device is
    # already idle. Require every observed boundary to be a legal prefix.
    observed = list(itertools.accumulate(map(len, groups)))
    boundaries = list(itertools.accumulate(expected))
    if (not observed or observed[-1] != boundaries[-1] or
            len(observed)<len(expected)-4 or not set(observed)<=set(boundaries)):
        raise ValueError("Unexpected task grouping. Check profiler version and main.cpp")
    flat = itertools.chain.from_iterable(groups)
    groups = [list(itertools.islice(flat, n)) for n in expected]
    # Discard 12 checks and 4 warmup rounds. Each stream sync ends one group.
    groups = groups[24 + 8:]
    split, fused = [], []
    for group in groups:
        if len(group) == 100:
            split.extend(a+b for a, b in zip(group[::2], group[1::2]))
        else:
            fused.extend(group)
    s, f = statistics.median(split), statistics.median(fused)
    print(f"{len(split)} per mode, split={s:.4f} us fused={f:.4f} us reduction={1-f/s:.2%}")
    return split, fused


if __name__ == "__main__":
    a,b = summarize(sys.argv[1])
    if len(sys.argv) == 3:
        with Path(sys.argv[2]).open("w",newline="") as stream:
            out=csv.writer(stream,lineterminator="\n")
            out.writerow(["split_task_sum_us","fused_task_us"])
            out.writerows((f"{x:.3f}", f"{y:.3f}") for x,y in zip(a,b))
