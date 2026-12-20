#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "usage: bash build.sh LLAMA_SOURCE NEW_WORK_DIR [KLEIDIAI_SOURCE]" >&2
  exit 2
fi
upstream="$(realpath "$1")"
kai=""
if [ "$#" -eq 3 ]; then kai="$(realpath "$3")"; fi
work="$(realpath -m "$2")"
here="$(cd "$(dirname "$0")" && pwd)"
case "$work/" in "$upstream/"*) echo "Choose a work directory outside upstream" >&2; exit 2;; esac
mkdir "$work"
mkdir "$work/llama-src"
rsync -a --exclude '/.git' --exclude '/build*' --exclude '*.gguf' "$upstream/" "$work/llama-src/"
cd "$work/llama-src"
python3 - <<'PY'
from pathlib import Path
for name in ("src/llama-quant.cpp", "examples/lookup/lookup.cpp"):
    p=Path(name)
    original=p.read_bytes()
    if b"\r\n" in original:
        p.write_bytes(original.replace(b"\r\n",b"\n"))
PY
git apply --check "$here/non256.patch"
git apply "$here/non256.patch"
flags=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON
       -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF)
if [ "$(uname -m)" = aarch64 ]; then
  git apply --check "$here/lookup-limit.patch"
  git apply "$here/lookup-limit.patch"
  flags+=(-DLLAMA_BUILD_EXAMPLES=ON)
  if [ "$#" -eq 3 ]; then
    flags+=(-DGGML_CPU_KLEIDIAI=ON "-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI=${kai}")
  fi
  targets=(llama-bench llama-lookup)
  jobs=3
else
  flags+=(-DGGML_CPU_KLEIDIAI=OFF -DLLAMA_BUILD_EXAMPLES=OFF)
  targets=(llama-quantize llama-perplexity llama-imatrix)
  jobs=5
fi
cmake -S "$work/llama-src" -B "$work/build" "${flags[@]}"
cmake --build "$work/build" --target "${targets[@]}" -j "$jobs"
