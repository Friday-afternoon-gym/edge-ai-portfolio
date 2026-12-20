#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root="${CANN_ROOT:-/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001}"
arch="$root/aarch64-linux"
source "$arch/script/set_env.sh"
cd "$here"
mkdir -p build
ccec="$arch/ccec_compiler/bin/ccec"
flags=(-xcce -O2 -std=c++17 -I"$arch/include" -I"$arch/tikcpp" -I"$arch/tikcpp/tikcfw"
       -I"$arch/tikcpp/tikcfw/impl" -I"$arch/tikcpp/tikcfw/interface" -I"$arch/compiler/tikcpp/tikcfw"
       --cce-aicore-arch=dav-m300 -mllvm -cce-aicore-function-stack-size=16000
       -mllvm -cce-aicore-fp-ceiling=2 -mllvm -cce-aicore-record-overflow=false
       --cce-auto-sync -mllvm -api-deps-filter -fPIC -pthread)
links=(-L"$arch/lib64" -L"$arch/runtime/lib64" -L"$root/runtime/lib64"
       -L/usr/local/Ascend/driver/lib64/common -lm -lstdc++ -lruntime -lascendcl)

# Verify five paths with runtime M/H and more than one logical partition size.
"$ccec" "${flags[@]}" -c kernel.cpp -o build/fused.o
"$ccec" "${flags[@]}" -c main.cpp -o build/main.o
"$ccec" --cce-fatobj-link build/fused.o build/main.o -o build/shape_bench "${links[@]}"
./build/shape_bench

# Generate the hardware tiling with the installed SDK instead of shipping it.
g++ -O2 -std=c++17 gen_cube_tiling.cpp -o build/gen_cube_tiling \
  -I"$arch/include" "${links[@]}" -L"$root/lib64" \
  -ltiling_api -lplatform -lregister -lgraph_base -lascendcl -lruntime -lc_sec -ldl -lpthread
./build/gen_cube_tiling build/cube_tiling.bin

# One device translation unit avoids duplicate device-side tiling symbols.
cat cube.cpp kernel.cpp >build/w8a8_all_kernels.cpp
"$ccec" "${flags[@]}" -c build/w8a8_all_kernels.cpp -o build/w8a8_all_kernels.o
"$ccec" "${flags[@]}" -c cube_host.cpp -o build/cube_host.o
"$ccec" --cce-fatobj-link build/w8a8_all_kernels.o build/cube_host.o \
  -o build/w8a8_e2e_bench "${links[@]}"
./build/w8a8_e2e_bench build/cube_tiling.bin

