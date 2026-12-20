#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 4 ]; then
  echo "usage: bash lookup_retest.sh PATCHED_LLAMA_LOOKUP F16_GGUF MIXED_GGUF OUTPUT_DIR" >&2
  exit 2
fi
bin=$(realpath "$1")
f16=$(realpath "$2")
mix=$(realpath "$3")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$4"
cd "$4"
for setting in f16:128 mix:1; do
  IFS=: read -r model ubatch <<< "$setting"
  weights="$mix"
  runs="1"
  if [ "$model" = f16 ];then weights="$f16"; runs="1 2 3";fi
  for prompt in repeat plain; do
    for run in $runs; do
      order="0 8"
      if [ "$run" = 2 ];then order="8 0";fi
      for depth in $order; do
        tag="$model-$prompt-$run-$depth"
        LLAMA_LOOKUP_TOKEN_IDS="$tag.ids" "$bin" -m "$weights" -f "$here/$prompt.txt" \
          -c 512 -t 3 -ngl 0 -n 48 --temp 0 --seed 42 -fa off -ub "$ubatch" \
          --spec-draft-n-max "$depth" >"$tag.txt" 2>"$tag.log"
      done
      if cmp -s "$model-$prompt-$run-0.ids" "$model-$prompt-$run-8.ids";then
        echo "$model/$prompt/$run: exact IDs"
      else
        echo "$model/$prompt/$run: divergent IDs"
      fi
    done
  done
done

