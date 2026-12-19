"""Generate a deterministic, same-byte mixed-precision control for Qwen2.5-0.5B."""
from pathlib import Path
import csv
import random
import sys


def allocate(rows, seed):
    rng = random.Random(seed)
    # Cost in bytes for an extra bit per weight. Q4_0, Q5_0 and Q8_0
    # all use one 16-bit scale per block of 32 weights.
    def cost(name):
        if ".ffn_" in name:
            return 4864 * 896 // 8
        if ".attn_k." in name or ".attn_v." in name:
            return 896 * 128 // 8
        return 896 * 896 // 8

    budget = sum(int(r["extra_bytes"]) for r in rows)
    for attempt in range(1000):
        left = budget
        bits = {r["tensor"]: 4 for r in rows}
        while left:
            eligible = [k for k, b in bits.items()
                        if b != 8 and cost(k) * (1 if b == 4 else 3) <= left]
            if not eligible:
                break
            name = rng.choice(eligible)
            delta = 1 if bits[name] == 4 else 3
            left -= cost(name) * delta
            bits[name] += delta
        if left == 0:
            return bits
    raise ValueError("Could not match byte count")


if __name__ == "__main__":
    with open(sys.argv[1], newline="") as f:
        plan = allocate(list(csv.DictReader(f)), int(sys.argv[2]))
    Path(sys.argv[3]).write_text("".join(
        f"^{name.replace('.', '[.]')}$=q{b}_0\n" for name, b in plan.items()))

