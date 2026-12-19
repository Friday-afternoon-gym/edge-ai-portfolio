#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
root="${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001}"
source "$root/aarch64-linux/script/set_env.sh"
test -x build/bench-896
mkdir -p profiles
for i in 1 2 3; do
  for mode in split fused double; do
    out="$(mktemp -d "$PWD/profiles/$mode-$i-XXXXXX")"
    "$root/tools/profiler/bin/msprof" --application="$PWD/build/bench-896 $mode" \
      --task-time=on --ai-core=off --output="$out" >"$out/trace.log" 2>&1
    csv="$(find "$out" -name 'task_time*.csv' -print -quit)"
    test -s "$csv"
    cp "$csv" "profiles/$mode-$i.csv"
  done
done
