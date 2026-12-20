#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: bash build_rotation.sh LLAMA_SOURCE NEW_WORK_DIR [KLEIDIAI_SOURCE]" >&2
  exit 2
fi
source_tree=$(realpath "$1")
work=$(realpath -m "$2")
here=$(cd "$(dirname "$0")" && pwd)
kai=""
if [ "$#" -eq 3 ];then kai=$(realpath "$3");fi
case "$work/" in "$source_tree/"*) echo "Choose a separate work directory" >&2; exit 2;; esac
mkdir "$work"
mkdir "$work/llama"
rsync -a --exclude '/.git' --exclude '/build*' --exclude '*.gguf' "$source_tree/" "$work/llama/"
cd "$work/llama"
python3 - <<'PY'
from pathlib import Path
for name in ("src/llama-graph.h","src/llama-graph.cpp","src/models/qwen2.cpp","examples/lookup/lookup.cpp"):
    p=Path(name)
    old=p.read_bytes()
    normalized=old.replace(b"\r\n",b"\n")
    if normalized!=old:p.write_bytes(normalized)
PY
for patch in "$here/ffn-h32.patch" "$here/../imatrix/lookup-limit.patch";do
  tr -d '\r' <"$patch" | git apply --check -
  tr -d '\r' <"$patch" | git apply -
done
if [ "${EDGE_TTFT_PROBE:-0}" = 1 ];then
  tr -d '\r' <"$here/ttft-probe.patch" | git apply --check -
  tr -d '\r' <"$here/ttft-probe.patch" | git apply -
fi
opts=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON
      -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF)
if [ -n "$kai" ];then opts+=(-DGGML_CPU_KLEIDIAI=ON "-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI=$kai");fi
cmake -S . -B "$work/build" "${opts[@]}"
cmake --build "$work/build" --target llama-bench llama-lookup llama-quantize llama-perplexity -j 3

