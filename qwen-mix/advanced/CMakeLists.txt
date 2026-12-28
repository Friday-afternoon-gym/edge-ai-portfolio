cmake_minimum_required(VERSION 3.16)
project(edge_qwen_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_INC_DIR "" CACHE PATH "Path to llama.cpp include directory")
set(GGML_INC_DIR  "" CACHE PATH "Path to ggml include directory")
set(LLAMA_LIB_DIR "" CACHE PATH "Path to built libllama.so / libggml.so directory")

add_executable(test_hadamard32_neon tests/test_hadamard32_neon.cpp)
target_include_directories(test_hadamard32_neon PRIVATE include)
target_compile_options(test_hadamard32_neon PRIVATE -O3 -Wall -Wextra)
find_package(Threads REQUIRED)
target_link_libraries(test_hadamard32_neon PRIVATE Threads::Threads)

if (LLAMA_INC_DIR AND LLAMA_LIB_DIR)
    add_library(edge_llm_runtime STATIC src/edge_llm_runtime.cpp)
    target_include_directories(edge_llm_runtime PUBLIC include "${LLAMA_INC_DIR}" "${GGML_INC_DIR}")
    target_compile_options(edge_llm_runtime PRIVATE -O3 -Wall -Wextra)

    add_executable(run_v2_qwen_benchmarks benchmarks/run_v2_qwen_benchmarks.cpp)
    target_link_directories(run_v2_qwen_benchmarks PRIVATE "${LLAMA_LIB_DIR}")
    target_link_libraries(run_v2_qwen_benchmarks PRIVATE edge_llm_runtime llama ggml Threads::Threads)
    set_target_properties(run_v2_qwen_benchmarks PROPERTIES
        BUILD_RPATH "${LLAMA_LIB_DIR}"
        INSTALL_RPATH "${LLAMA_LIB_DIR}")

    add_executable(test_runtime_contract tests/test_runtime_contract.cpp)
    target_link_directories(test_runtime_contract PRIVATE "${LLAMA_LIB_DIR}")
    target_link_libraries(test_runtime_contract PRIVATE edge_llm_runtime llama ggml Threads::Threads)
    set_target_properties(test_runtime_contract PROPERTIES BUILD_RPATH "${LLAMA_LIB_DIR}")
endif()
