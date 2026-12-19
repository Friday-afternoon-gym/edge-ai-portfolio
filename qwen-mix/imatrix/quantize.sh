#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 5 ]; then
  echo "usage: bash quantize.sh BIN_DIR F16_GGUF CALIBRATION_TEXT EVAL_TEXT OUTPUT_DIR" >&2
  exit 2
fi
bin="$(realpath "$1")"
f16="$(realpath "$2")"
cal="$(realpath "$3")"
eval_text="$(realpath "$4")"
if cmp -s "$cal" "$eval_text"; then echo "Use separate calibration and evaluation sets" >&2; exit 2; fi
mkdir -p "$5"
cd "$5"
for f in llama-imatrix llama-quantize llama-perplexity; do test -x "$bin/$f"; done
for f in "$f16" "$cal" "$eval_text"; do test -s "$f"; done
sha256sum "$f16" "$cal" "$eval_text" > inputs.sha256
"$bin/llama-imatrix" -m "$f16" -f "$cal" -o calibration.imatrix.gguf \
  -t 6 -c 512 -b 512 -ngl 0 --chunks 16 > imatrix.log 2>&1
test -s calibration.imatrix.gguf
"$bin/llama-quantize" "$f16" q4_0.gguf Q4_0 6 > quant-q4_0.log 2>&1
export LLAMA_EDGE_MIXED_FALLBACK=0
"$bin/llama-quantize" --imatrix calibration.imatrix.gguf "$f16" q4_k_m.gguf Q4_K_M 6 > quant-q4_k_m.log 2>&1
"$bin/llama-quantize" --imatrix calibration.imatrix.gguf "$f16" iq4_nl.gguf IQ4_NL 6 > quant-iq4_nl.log 2>&1
LLAMA_EDGE_MIXED_FALLBACK=1 "$bin/llama-quantize" --imatrix calibration.imatrix.gguf "$f16" edge_mix.gguf Q4_K_M 6 > quant-edge_mix.log 2>&1
for name in f16 q4_0 q4_k_m iq4_nl edge_mix; do
  file="$name.gguf"
  if [ "$name" = f16 ]; then file="$f16"; fi
  "$bin/llama-perplexity" -m "$file" -f "$eval_text" \
    -c 512 -b 512 -t 6 --chunks 16 -ngl 0 > "ppl-$name.log" 2>&1
  printf '%s %s ' "$name" "$(stat -c %s "$file")"
  grep 'Final estimate' "ppl-$name.log"
done

