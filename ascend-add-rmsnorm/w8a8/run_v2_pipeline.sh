#!/usr/bin/env bash
set -eo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 F16_GGUF NEW_WORK_DIRECTORY" >&2
  exit 2
fi
SOURCE_DIR=$(cd "$(dirname "$0")" && pwd)
F16_GGUF=$(realpath "$1")
WORK_ROOT=$(realpath -m "$2")
CANN_ROOT=${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001}
NP_PYTHON=${NP_PYTHON:-python3}

source "$CANN_ROOT/aarch64-linux/script/set_env.sh"
mkdir "$WORK_ROOT"
mkdir -p "$WORK_ROOT/results" "$WORK_ROOT/build/real_qwen_fixtures"
cd "$WORK_ROOT"

exec 9>"${EDGE_TIMING_LOCK:-$WORK_ROOT/timing.lock}"
echo "WAITING_LOCK" > "$WORK_ROOT/status"
flock 9
trap 'printf "EXIT=%s\n" "$?" > "$WORK_ROOT/status"' EXIT

echo "BUILDING_CMAKE" > "$WORK_ROOT/status"
cmake -S "$SOURCE_DIR" -B "$WORK_ROOT/build" -DCMAKE_BUILD_TYPE=Release -DCANN_ROOT="$CANN_ROOT"
cmake --build "$WORK_ROOT/build" -j 3

echo "EXPORTING_REAL_QWEN_WEIGHTS" > "$WORK_ROOT/status"
"$NP_PYTHON" "$SOURCE_DIR/tools/export_qwen_layer.py" "$F16_GGUF" "$WORK_ROOT/build/real_qwen_fixtures"

echo "RUNNING_SUITES_A_AND_B" > "$WORK_ROOT/status"
export LD_LIBRARY_PATH="$WORK_ROOT/build:${LD_LIBRARY_PATH:-}"
"$WORK_ROOT/build/w8a8_runtime_bench" "$WORK_ROOT/results" "$WORK_ROOT/build/real_qwen_fixtures" \
  | tee "$WORK_ROOT/results/ascend_v2_bench.log"

echo "RUNNING_3_ROUND_MSPROF" > "$WORK_ROOT/status"
for r in 1 2 3; do
  pdir="$WORK_ROOT/results/msprof_ffn_$r"
  mkdir -p "$pdir"
  "$CANN_ROOT/tools/profiler/bin/msprof" \
    --application="$WORK_ROOT/build/w8a8_runtime_bench --msprof-ffn" \
    --output="$pdir" \
    --task-time=on \
    --ai-core=on \
    --aic-metrics=PipeUtilization > "$pdir/msprof.log" 2>&1
done

"$NP_PYTHON" - "$WORK_ROOT/results" <<'PY' > "$WORK_ROOT/results/msprof_ffn_summary.csv"
import csv, glob, statistics, sys
from pathlib import Path

root = Path(sys.argv[1])
print("round,pipeline,stage,median_us,median_cycles")
for r in (1, 2, 3):
    files = sorted(glob.glob(str(root / f"msprof_ffn_{r}" / "**" / "op_summary_*.csv"), recursive=True))
    assert files, f"No op_summary csv found for round {r}"
    all_rows = list(csv.DictReader(open(files[0], encoding="utf-8")))
    rows = [x for x in all_rows if x.get("Task Type") == "AI_CORE"]
    # 120 iters x 3 tasks (FP16: add, norm, fp16_cube) = 360 tasks, followed by 120 iters x 3 tasks (W8A8: fused_a8, int8_cube, dual_scale) = 360 tasks
    assert len(rows) == 720, f"Expected 720 AI_CORE tasks, got {len(rows)}"
    fp16_rows = rows[:360]
    w8a8_rows = rows[360:720]

    def stats_for(chunk, names):
        # skip first 20 warmup iterations (60 tasks)
        steady = chunk[60:]
        n_iters = len(steady) // 3
        totals_us, totals_cyc = [], []
        per_stage_us = [[], [], []]
        per_stage_cyc = [[], [], []]
        for i in range(n_iters):
            u_sum = 0.0
            c_sum = 0.0
            for s in range(3):
                rec = steady[i * 3 + s]
                u = float(rec["Task Duration(us)"])
                c = float(rec.get("total_cycles", 0) or 0)
                per_stage_us[s].append(u)
                per_stage_cyc[s].append(c)
                u_sum += u
                c_sum += c
            totals_us.append(u_sum)
            totals_cyc.append(c_sum)
        out = []
        for s in range(3):
            out.append((names[s], statistics.median(per_stage_us[s]), statistics.median(per_stage_cyc[s])))
        out.append(("TOTAL_3_TASKS", statistics.median(totals_us), statistics.median(totals_cyc)))
        return out

    for st, mu, mc in stats_for(fp16_rows, ["fp16_add", "fp16_rmsnorm", "fp16_cube_gemm"]):
        print(f"{r},npu_fp16_baseline,{st},{mu:.3f},{mc:.0f}")
    for st, mu, mc in stats_for(w8a8_rows, ["fused_add_norm_quant", "int8_cube_gemm", "vector_dual_scale"]):
        print(f"{r},npu_w8a8_fused,{st},{mu:.3f},{mc:.0f}")
PY
cat "$WORK_ROOT/results/msprof_ffn_summary.csv"

echo "ALL_ASCEND_V2_DONE" > "$WORK_ROOT/status"
