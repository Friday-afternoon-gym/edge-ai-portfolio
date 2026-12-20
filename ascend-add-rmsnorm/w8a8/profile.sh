#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
root="${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001}"
source "$root/aarch64-linux/script/set_env.sh"
profiler="$root/tools/profiler/bin/msprof"
mkdir -p profiles
for run in 1 2 3; do
  for mode in fused vector vector_db; do
    out=$(mktemp -d "$PWD/profiles/$mode-$run-XXXXXX")
    "$profiler" --task-time=on --ai-core=on --aic-metrics=PipeUtilization --output="$out" \
      --application="$PWD/build/shape_bench $mode"
  done
  out=$(mktemp -d "$PWD/profiles/w8a8-$run-XXXXXX")
  "$profiler" --task-time=on --ai-core=on --output="$out" \
    --application="$PWD/build/w8a8_e2e_bench $PWD/build/cube_tiling.bin"
done

