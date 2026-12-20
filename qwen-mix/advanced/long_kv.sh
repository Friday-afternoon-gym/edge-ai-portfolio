#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo 'usage: bash long_kv.sh LLAMA_BENCH GGUF OUTPUT_DIR' >&2
  exit 2
fi
bench=$(realpath "$1")
model=$(realpath "$2")
mkdir -p "$3"
cd "$3"
for d in 512 2048 4096; do
  for c in off:f16:f16 on:f16:f16 on:q8_0:q8_0 on:q4_0:q4_0 on:q8_0:q4_0; do
    IFS=: read -r flash k v <<< "$c"
    tag="$d-$flash-$k-$v"
    /usr/bin/time -f 'peak_rss_kib=%M elapsed_s=%e' -o "$tag.memory" \
      "$bench" -m "$model" -t 3 -ngl 0 -p 0 -n 32 -d "$d" -b 256 -ub 256 -r 1 \
      -fa "$flash" -ctk "$k" -ctv "$v" -o json -v \
      >"$tag.json" 2>"$tag.log"
    printf '%s ' "$tag"
    cat "$tag.memory"
  done
done
