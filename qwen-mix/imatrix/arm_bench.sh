#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: bash arm_bench.sh BIN_DIR F16_GGUF QUANT_DIR OUTPUT_DIR" >&2
  exit 2
fi
bin="$(realpath "$1")"
f16="$(realpath "$2")"
models="$(realpath "$3")"
mkdir -p "$4"
cd "$4"
opts=(-t 3 -ngl 0 -p 128 -n 32 -b 128 -ub 128 -r 3 -o json)
test -x "$bin/llama-bench"
for variant in f16 q4_0 q4_k_m iq4_nl edge_mix; do
  model="$models/$variant.gguf"
  if [ "$variant" = f16 ]; then model="$f16"; fi
  "$bin/llama-bench" -m "$model" -fa off -ctk f16 -ctv f16 "${opts[@]}" \
    > "arm-$variant.json" 2> "arm-$variant.log"
done
# Identical 512-token KV prefill for the subsequent generation test.
model="$models/edge_mix.gguf"
for config in off:f16 on:f16 on:q8_0 on:q4_0; do
  fa="${config%%:*}"
  type="${config#*:}"
  "$bin/llama-bench" -m "$model" -t 3 -ngl 0 -p 0 -n 32 -d 512 \
    -b 128 -ub 128 -r 3 -fa "$fa" -ctk "$type" -ctv "$type" -o json \
    > "kv-$fa-$type.json" 2> "kv-$fa-$type.log"
done

