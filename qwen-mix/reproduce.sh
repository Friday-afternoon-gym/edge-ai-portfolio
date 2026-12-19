#!/usr/bin/env bash
# Pass a llama.cpp source checkout, F16 GGUF and extracted wiki.test.raw.
set -euo pipefail
if [[ $# != 3 ]]; then echo "bash reproduce.sh LLAMA_DIR F16_GGUF WIKI_TEST_RAW"; exit 2; fi
src="$(realpath "$1")"
input="$(realpath "$2")"
data="$(realpath "$3")"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$here/work"
cd "$here/work"
cmake -S "$src" -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build --target llama-quantize llama-perplexity llama-bench -j 6
bin="$PWD/build/bin"
g++ -O3 -std=c++17 -I"$src/ggml/include" "$here/plan.cpp" -L"$bin" -Wl,-rpath,"$bin" -lggml-base -o plan
quant="$bin/llama-quantize"
"$quant" --help > options.log 2>&1 || true
grep -q tensor-type-file options.log || { echo 'Need --tensor-type-file support'; exit 1; }
"$quant" "$input" q4.gguf Q4_0 6 > q4.log 2>&1
python3 "$here/check_row.py" "$input" q4.gguf
./plan "$input" 12 mix
"$quant" --tensor-type-file mix.txt "$input" mix.gguf Q4_0 6 > mix.log 2>&1
./plan "$input" 12 verify mix.gguf
cmp mix.txt verify.txt
for seed in 42 43 44; do
  python3 "$here/control.py" mix.csv "$seed" "rand$seed.txt"
  "$quant" --tensor-type-file "rand$seed.txt" "$input" "rand$seed.gguf" Q4_0 6 > "rand$seed.log" 2>&1
  test "$(stat -c %s mix.gguf)" = "$(stat -c %s "rand$seed.gguf")"
done
for model in f16 q4 mix rand42 rand43 rand44; do
  file="$model.gguf"
  if [[ "$model" = f16 ]]; then file="$input"; fi
  stat -c "%s bytes" "$file"
  "$bin/llama-perplexity" -m "$file" -f "$data" -c 512 -b 512 -t 6 --chunks 16 -ngl 0 > "$model.ppl" 2>&1
  grep 'Final estimate' "$model.ppl"
done
