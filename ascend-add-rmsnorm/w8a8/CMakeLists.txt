cmake_minimum_required(VERSION 3.16)
project(ascend_w8a8_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CANN_ROOT "/usr/local/Ascend/ascend-toolkit/8.0.RC2.alpha001" CACHE PATH "CANN toolkit root")
set(CANN_ARCH "${CANN_ROOT}/aarch64-linux")
set(CCEC "${CANN_ARCH}/ccec_compiler/bin/ccec")

# 1. Host Online TilingCache Shared Library (compiled with standard g++)
add_library(ascend_tiling_cache SHARED src/tiling_cache.cpp)
target_include_directories(ascend_tiling_cache
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CANN_ARCH}/include")
target_compile_options(ascend_tiling_cache PRIVATE -O3 -Wall -Wextra -fPIC)
target_link_directories(ascend_tiling_cache PRIVATE
    "${CANN_ARCH}/lib64"
    "${CANN_ARCH}/runtime/lib64"
    "${CANN_ROOT}/lib64"
    "${CANN_ROOT}/runtime/lib64"
    "/usr/local/Ascend/driver/lib64/common")
target_link_libraries(ascend_tiling_cache PRIVATE
    tiling_api platform register graph_base ascendcl runtime c_sec dl pthread)

# 2. Device Ascend C Kernels + Fatobj Executable linked against libascend_tiling_cache.so
set(CCEC_FLAGS
    -xcce -O2 -std=c++17
    -I${CMAKE_CURRENT_SOURCE_DIR}/include
    -I${CANN_ARCH}/include
    -I${CANN_ARCH}/tikcpp
    -I${CANN_ARCH}/tikcpp/tikcfw
    -I${CANN_ARCH}/tikcpp/tikcfw/impl
    -I${CANN_ARCH}/tikcpp/tikcfw/interface
    -I${CANN_ARCH}/compiler/tikcpp/tikcfw
    --cce-aicore-arch=dav-m300
    -mllvm -cce-aicore-function-stack-size=16000
    -mllvm -cce-aicore-fp-ceiling=2
    -mllvm -cce-aicore-record-overflow=false
    --cce-auto-sync -mllvm -api-deps-filter -fPIC -pthread)

set(KERNELS_OBJ "${CMAKE_CURRENT_BINARY_DIR}/w8a8_kernels.o")
set(BENCH_OBJ   "${CMAKE_CURRENT_BINARY_DIR}/w8a8_runtime_bench.o")
set(BENCH_BIN   "${CMAKE_CURRENT_BINARY_DIR}/w8a8_runtime_bench")

add_custom_command(OUTPUT "${KERNELS_OBJ}"
    COMMAND "${CCEC}" ${CCEC_FLAGS} -c "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w8a8_kernels.cpp" -o "${KERNELS_OBJ}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/w8a8_kernels.cpp"
    VERBATIM)

add_custom_command(OUTPUT "${BENCH_OBJ}"
    COMMAND "${CCEC}" ${CCEC_FLAGS} -c "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/w8a8_runtime_bench.cpp" -o "${BENCH_OBJ}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/w8a8_runtime_bench.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/include/tiling_cache.h"
    VERBATIM)

add_custom_command(OUTPUT "${BENCH_BIN}"
    COMMAND "${CCEC}" --cce-fatobj-link "${KERNELS_OBJ}" "${BENCH_OBJ}" -o "${BENCH_BIN}"
            -L${CMAKE_CURRENT_BINARY_DIR}
            -Wl,-rpath,${CMAKE_CURRENT_BINARY_DIR}
            -L${CANN_ARCH}/lib64 -L${CANN_ARCH}/runtime/lib64 -L${CANN_ROOT}/runtime/lib64
            -L/usr/local/Ascend/driver/lib64/common
            -lascend_tiling_cache -lm -lstdc++ -lruntime -lascendcl -lpthread
    DEPENDS "${KERNELS_OBJ}" "${BENCH_OBJ}" ascend_tiling_cache
    VERBATIM)

add_custom_target(build_w8a8_bench ALL DEPENDS "${BENCH_BIN}")
