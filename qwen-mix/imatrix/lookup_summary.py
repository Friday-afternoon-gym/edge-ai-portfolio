"""Summarize matched-budget Prompt Lookup and drafting-disabled runs."""
import csv
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("prompt", "run", "first_different_token", "tokens_off",
              "tokens_lookup", "off_tokens_per_s", "lookup_tokens_per_s",
              "drafted", "accepted"))
speed = re.compile(r"decoded\s+(\d+)\s+tokens in\s+[\d.]+\s+seconds, speed:\s+([\d.]+)\s+t/s")
for prompt in ("repeat", "plain"):
    for run in range(1, 4):
        pair = [root / f"{prompt}-{run}-{n}" for n in (0, 8)]
        ids = [[int(x) for x in path.with_suffix(".ids").read_text().splitlines()] for path in pair]
        logs = [path.with_suffix(".log").read_text() for path in pair]
        stats = [speed.search(log) for log in logs]
        if any(s is None for s in stats):
            raise ValueError(f"Missing decode measurement: {prompt}/{run}")
        n_off, s_off = stats[0].groups()
        n_lookup, s_lookup = stats[1].groups()
        if [len(x) for x in ids] != [int(n_off), int(n_lookup)] or max(map(len, ids)) > 48:
            raise ValueError(f"Invalid token budget: {prompt}/{run}")
        first = next((i for i, (a, b) in enumerate(zip(*ids), 1) if a != b), None)
        if first is None and len(ids[0]) != len(ids[1]):
            first = min(map(len, ids)) + 1
        drafted = int(re.search(r"n_drafted\s*=\s*(\d+)", logs[1])[1])
        accepted = int(re.search(r"n_accept\s*=\s*(\d+)", logs[1])[1])
        out.writerow((prompt, run, first or "", n_off, n_lookup, s_off, s_lookup,
                      drafted, accepted))

