#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
ROOT=${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001}
A="$ROOT/aarch64-linux"
source "$A/script/set_env.sh"
export PATH="$A/ccec_compiler/bin:$PATH"
mkdir -p build
if [ "$#" -eq 0 ]; then set -- 896 896p 1024; fi
for variant in "$@"; do
  options=()
  case "$variant" in
    896|1024) h="$variant";;
    896p) h=896; options+=(-DPAD_REDUCTION);;
    *) echo "Allowed variants: 896 896p 1024"; exit 1;;
  esac
  echo "variant=$variant"
  for f in kernel main; do
    ccec -xcce -O2 -std=c++17 -DHIDDEN="$h" "${options[@]}" \
      -I"$A/include" -I"$A/tikcpp" -I"$A/tikcpp/tikcfw" \
      -I"$A/tikcpp/tikcfw/impl" -I"$A/tikcpp/tikcfw/interface" -I"$A/compiler/tikcpp/tikcfw" \
      --cce-aicore-arch=dav-m300 -mllvm -cce-aicore-function-stack-size=16000 \
      -mllvm -cce-aicore-fp-ceiling=2 -mllvm -cce-aicore-record-overflow=false \
      --cce-auto-sync -mllvm -api-deps-filter -fPIC -pthread -c "$f.cpp" -o "build/$f-$variant.o"
  done
  ccec --cce-fatobj-link "build/kernel-$variant.o" "build/main-$variant.o" -o "build/bench-$variant" \
    -L"$A/lib64" -L"$A/runtime/lib64" -L"$ROOT/runtime/lib64" \
    -L/usr/local/Ascend/driver/lib64/common -lm -lstdc++ -lruntime -lascendcl
  "build/bench-$variant"
done
