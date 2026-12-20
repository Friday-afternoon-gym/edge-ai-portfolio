"""Summarize measured decode and modeled KV payload, excluding allocator overhead."""
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("flash_attention","kv_type","depth_tokens","decode_tokens",
              "mean_tg_token_s","stddev_tg_token_s","kv_payload_bytes_at_depth"))
for fa, dtype in (("off","f16"),("on","f16"),("on","q8_0"),("on","q4_0")):
    records = json.loads((root / f"kv-{fa}-{dtype}.json").read_text())
    r, = records
    expected = (0, 32, 3, 512, dtype, dtype, int(fa == "on"))
    actual = tuple(r[k] for k in ("n_prompt", "n_gen", "n_threads", "n_depth", "type_k", "type_v", "flash_attn"))
    if expected != actual:
        raise ValueError(f"Unexpected configuration: {actual}")
    bytes_per_block = {"f16":64, "q8_0":34, "q4_0":18}[dtype]
    # K and V, 24 layers, 2 KV heads by 64 elements, depth 512.
    payload = 2*24*(2*64//32)*bytes_per_block*512
    out.writerow((fa, dtype, 512, 32, r["avg_ts"], r["stddev_ts"], payload))

