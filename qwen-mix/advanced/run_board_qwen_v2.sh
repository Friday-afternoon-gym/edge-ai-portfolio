#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 6 ]; then
  echo "usage: $0 LLAMA_SOURCE F16_GGUF PLAIN_Q4_GGUF H32_Q4_GGUF KLEIDIAI_SOURCE NEW_WORK_DIRECTORY" >&2
  exit 2
fi
SOURCE_DIR=$(cd "$(dirname "$0")" && pwd)
LLAMA_SRC=$(realpath "$1")
F16_GGUF=$(realpath "$2")
RAW_Q4_GGUF=$(realpath "$3")
ROT_Q4_GGUF=$(realpath "$4")
KLEIDIAI_SRC=$(realpath "$5")
WORK_ROOT=$(realpath -m "$6")
case "$WORK_ROOT/" in "$LLAMA_SRC/"*|"$SOURCE_DIR/"*) echo "Use a separate working directory" >&2; exit 2;; esac
mkdir "$WORK_ROOT"
mkdir "$WORK_ROOT/results"
cd "$WORK_ROOT"

exec 9>"${EDGE_TIMING_LOCK:-$WORK_ROOT/timing.lock}"
echo "WAITING_LOCK" > "$WORK_ROOT/status"
flock 9
trap 'printf "EXIT=%s\n" "$?" > "$WORK_ROOT/status"' EXIT
echo "RUNNING_STEP_1_MICROKERNEL" > "$WORK_ROOT/status"

# 1. Build & run standalone ARM NEON H32 unit test + micro-benchmark immediately
cmake -S "$SOURCE_DIR" -B "$WORK_ROOT/build-micro" -DCMAKE_BUILD_TYPE=Release
cmake --build "$WORK_ROOT/build-micro" --target test_hadamard32_neon -j 3
"$WORK_ROOT/build-micro/test_hadamard32_neon" "$WORK_ROOT/results/neon_h32_kernel.csv" | tee "$WORK_ROOT/results/neon_h32_kernel.log"

# 2. Build patched llama.cpp (libllama.so + llama-bench) with ARM NEON H32 + KleidiAI
echo "RUNNING_STEP_2_BUILD_LLAMA_NEON" > "$WORK_ROOT/status"
if [ ! -f "$WORK_ROOT/llama-build/bin/llama-bench" ]; then
  mkdir -p "$WORK_ROOT/llama-src"
  rsync -a --exclude '/.git' --exclude '/build*' --exclude '*.gguf' "$LLAMA_SRC/" "$WORK_ROOT/llama-src/"
  python3 "$SOURCE_DIR/patches/apply_neon_h32.py" "$WORK_ROOT/llama-src"
  cmake -S "$WORK_ROOT/llama-src" -B "$WORK_ROOT/llama-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_CPU_KLEIDIAI=ON \
    -DGGML_NATIVE=ON \
    -DFETCHCONTENT_SOURCE_DIR_KLEIDIAI="$KLEIDIAI_SRC" \
    -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=ON
  cmake --build "$WORK_ROOT/llama-build" --target llama llama-bench -j 3
fi

# 3. Head-to-head full-model llama-bench (same binary! Raw Q4_0 vs Scalar-H32 vs NEON-H32, 5 repeats)
echo "RUNNING_STEP_3_FULL_MODEL_BENCH" > "$WORK_ROOT/status"
BENCH_BIN="$WORK_ROOT/llama-build/bin/llama-bench"
export LD_LIBRARY_PATH="$WORK_ROOT/llama-build/bin:${LD_LIBRARY_PATH:-}"
unset EDGE_H32_SCALAR

"$BENCH_BIN" -m "$RAW_Q4_GGUF" -t 3 -ngl 0 -b 128 -ub 128 -p 128 -n 32 -r 5 -fa off -ctk f16 -ctv f16 -o json \
  > "$WORK_ROOT/results/bench_raw_q4_0.json"
EDGE_H32_SCALAR=1 "$BENCH_BIN" -m "$ROT_Q4_GGUF" -t 3 -ngl 0 -b 128 -ub 128 -p 128 -n 32 -r 5 -fa off -ctk f16 -ctv f16 -o json \
  > "$WORK_ROOT/results/bench_rot_q4_0_scalar.json"
"$BENCH_BIN" -m "$ROT_Q4_GGUF" -t 3 -ngl 0 -b 128 -ub 128 -p 128 -n 32 -r 5 -fa off -ctk f16 -ctv f16 -o json \
  > "$WORK_ROOT/results/bench_rot_q4_0_neon.json"

python3 - "$WORK_ROOT/results" <<'PY' > "$WORK_ROOT/results/full_model_neon_h32.csv"
import json
import sys
from pathlib import Path
r = Path(sys.argv[1])
print("variant,pp128_tps,pp128_std,tg32_tps,tg32_std")
for tag, fn in [
    ("raw_q4_0_kleidiai", "bench_raw_q4_0.json"),
    ("rot_q4_0_scalar_h32", "bench_rot_q4_0_scalar.json"),
    ("rot_q4_0_neon_h32", "bench_rot_q4_0_neon.json"),
]:
    arr = json.loads((r / fn).read_text())
    pp = next(x for x in arr if x["n_prompt"] > 0)
    tg = next(x for x in arr if x["n_gen"] > 0)
    print(f"{tag},{pp['avg_ts']:.3f},{pp['stddev_ts']:.3f},{tg['avg_ts']:.3f},{tg['stddev_ts']:.3f}")
PY
cat "$WORK_ROOT/results/full_model_neon_h32.csv"

# 4. Build & run EdgeLLMRuntime C++17 Serving & Adaptive Speculative Benchmarks
echo "RUNNING_STEP_4_RUNTIME_SLA_BENCH" > "$WORK_ROOT/status"
cmake -S "$SOURCE_DIR" -B "$WORK_ROOT/build-runtime" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_INC_DIR="$WORK_ROOT/llama-src/include" \
  -DGGML_INC_DIR="$WORK_ROOT/llama-src/ggml/include" \
  -DLLAMA_LIB_DIR="$WORK_ROOT/llama-build/bin"
cmake --build "$WORK_ROOT/build-runtime" --target test_runtime_contract run_v2_qwen_benchmarks -j 3
"$WORK_ROOT/build-runtime/test_runtime_contract" "$F16_GGUF" > "$WORK_ROOT/results/runtime_contract.log" 2>&1

"$WORK_ROOT/build-runtime/run_v2_qwen_benchmarks" "$F16_GGUF" "$ROT_Q4_GGUF" "$WORK_ROOT/results" \
  | tee "$WORK_ROOT/results/runtime_sla.log"

echo "ALL_QWEN_V2_DONE" > "$WORK_ROOT/status"
