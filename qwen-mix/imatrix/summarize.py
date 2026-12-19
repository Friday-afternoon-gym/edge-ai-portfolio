"""Report measured model bytes, held-out PPL and ARM throughput."""
import csv
import json
from pathlib import Path
import re
import sys

quant_dir, arm_dir = (Path(p) for p in sys.argv[1:3])
f16 = Path(sys.argv[3])
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(("model","file_bytes","ppl","ppl_standard_error","pp128_token_s",
              "pp128_stddev","tg32_token_s","tg32_stddev"))
for name in ("f16","q4_0","q4_k_m","iq4_nl","edge_mix"):
    model=f16 if name=="f16" else quant_dir/f"{name}.gguf"
    match=re.search(r"Final estimate: PPL = ([\d.]+)\s+\+/-\s+([\d.]+)",
                    (quant_dir/f"ppl-{name}.log").read_text())
    if not match:
        raise ValueError(f"PPL measurement missing: {name}")
    values={}
    if (arm_dir/f"arm-{name}.json").is_file():
        for r in json.loads((arm_dir/f"arm-{name}.json").read_text()):
            key="pp" if r["n_prompt"]==128 else "tg" if r["n_gen"]==32 else None
            if not key or r["n_threads"]!=3:
                raise ValueError(f"Unexpected benchmark configuration: {name}")
            values[key]=(r["avg_ts"],r["stddev_ts"])
    out.writerow((name,model.stat().st_size,*match.groups(),
                  *values.get("pp",("","")), *values.get("tg",("",""))))

