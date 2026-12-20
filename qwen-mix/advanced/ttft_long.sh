#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ];then
  echo "usage: bash ttft_long.sh PROBE_LLAMA_LOOKUP Q4_0_GGUF OUTPUT_DIR" >&2
  exit 2
fi
bin=$(realpath "$1")
model=$(realpath "$2")
mkdir -p "$3"
cd "$3"
python3 - <<'PY'
from pathlib import Path
for n in (512,4096):
    Path(str(n)+".txt").write_text(" cat"*(n-12)+"\nComplete this sequence with one token:")
PY
for d in 512 4096;do
  for mode in f16 k8v4;do
    k=f16
    v=f16
    if [ "$mode" = k8v4 ];then k=q8_0; v=q4_0;fi
    "$bin" -m "$model" -f "$d.txt" -c 4352 -b 4352 -ub 256 -t 3 -ngl 0 \
      -n 1 --temp 0 --seed 42 -fa on -ctk "$k" -ctv "$v" \
      --spec-draft-n-max 0 >"$d-$mode.txt" 2>"$d-$mode.log"
    grep 'TTFT prompt' "$d-$mode.log"
  done
done

