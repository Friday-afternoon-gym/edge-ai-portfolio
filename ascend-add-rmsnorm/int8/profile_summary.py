"""Summarize split, fused and double-buffered AI Core tasks."""
from pathlib import Path
import csv
import statistics
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("run","path","samples","median_us","p95_us"))
for run in range(1,4):
    for path in ("split","fused","double"):
        n_kernel = 3 if path=="split" else 1
        with (root/f"{path}-{run}.csv").open(newline="") as f:
            times = [float(r["task_time(us)"]) for r in csv.DictReader(f)
                     if r["kernel_type"]=="KERNEL_AICORE"]
        if len(times)!=220*n_kernel:
            raise ValueError(f"Unexpected kernel count {len(times)}: {path}/{run}")
        samples = sorted(sum(times[i:i+n_kernel])
                         for i in range(20*n_kernel,len(times),n_kernel))
        out.writerow((run,path,len(samples),f"{statistics.median(samples):.4f}",
                     f"{samples[189]:.4f}"))
