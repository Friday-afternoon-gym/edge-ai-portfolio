#!/usr/bin/env python3
"""
Injects the ARMv8 NEON in-register 32-point FWHT kernel (with optional EDGE_H32_SCALAR=1 A/B switch)
into a clean llama.cpp source tree and outputs a clean git diff patch.
"""
import sys
from pathlib import Path

llama_root = Path(sys.argv[1])

# 1. src/llama-graph.h
p_hdr = llama_root / "src" / "llama-graph.h"
s = p_hdr.read_text(encoding="utf-8").replace("\r\n", "\n")
if "bool   rotate_down = false) const;" not in s:
    a = s.index("    ggml_tensor * build_ffn(")
    b = s.index("    // build MoE", a)
    block = s[a:b]
    assert block.count("int   il) const;") == 1
    s = s[:a] + block.replace("int   il) const;", "int   il,\n                    bool   rotate_down = false) const;") + s[b:]
    p_hdr.write_text(s, encoding="utf-8")

# 2. src/llama-graph.cpp
p_cpp = llama_root / "src" / "llama-graph.cpp"
s = p_cpp.read_text(encoding="utf-8").replace("\r\n", "\n")
if "edge_hadamard32" in s and "EDGE_H32_SCALAR" not in s:
    raise SystemExit("Use an unmodified llama.cpp source tree for the NEON H32 patch")

neon_kernel = '''#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdlib>

// Block-diagonal orthonormal H32 with ARMv8 NEON 8-register (v0..v7) butterfly kernel.
// Set EDGE_H32_SCALAR=1 to run the scalar baseline inside the same binary for A/B benchmarking.
static void edge_hadamard32(ggml_tensor * dst, const ggml_tensor * src,
                            int ith, int nth, void *) {
    GGML_ASSERT(src->type == GGML_TYPE_F32 && ggml_is_contiguous(src));
    GGML_ASSERT(ggml_is_contiguous(dst) && src->ne[0] % 32 == 0);
    const auto * input = static_cast<const float *>(src->data);
    auto * output = static_cast<float *>(dst->data);
    const int64_t blocks = ggml_nelements(src) / 32;
    constexpr float norm = 0.17677669529663688f;
    static const bool force_scalar = (std::getenv("EDGE_H32_SCALAR") != nullptr && std::getenv("EDGE_H32_SCALAR")[0] == '1');

#if defined(__ARM_NEON) || defined(__aarch64__)
    if (!force_scalar) {
        auto s1_pair = [](float32x4_t & a, float32x4_t & b) {
            const float32x4_t even = vuzp1q_f32(a, b);
            const float32x4_t odd  = vuzp2q_f32(a, b);
            const float32x4_t sum  = vaddq_f32(even, odd);
            const float32x4_t diff = vsubq_f32(even, odd);
            a = vzip1q_f32(sum, diff);
            b = vzip2q_f32(sum, diff);
        };
        auto s2_vec = [](float32x4_t v) {
            const float32x2_t lo = vget_low_f32(v);
            const float32x2_t hi = vget_high_f32(v);
            return vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
        };
        for (int64_t k = ith; k < blocks; k += nth) {
            const float * sp = input + 32 * k;
            float * dp = output + 32 * k;
            float32x4_t v0 = vld1q_f32(sp + 0),  v1 = vld1q_f32(sp + 4);
            float32x4_t v2 = vld1q_f32(sp + 8),  v3 = vld1q_f32(sp + 12);
            float32x4_t v4 = vld1q_f32(sp + 16), v5 = vld1q_f32(sp + 20);
            float32x4_t v6 = vld1q_f32(sp + 24), v7 = vld1q_f32(sp + 28);
            s1_pair(v0, v1); s1_pair(v2, v3); s1_pair(v4, v5); s1_pair(v6, v7);
            v0 = s2_vec(v0); v1 = s2_vec(v1); v2 = s2_vec(v2); v3 = s2_vec(v3);
            v4 = s2_vec(v4); v5 = s2_vec(v5); v6 = s2_vec(v6); v7 = s2_vec(v7);
            auto bfly = [](float32x4_t & a, float32x4_t & b) {
                const float32x4_t u = a, v = b;
                a = vaddq_f32(u, v); b = vsubq_f32(u, v);
            };
            bfly(v0, v1); bfly(v2, v3); bfly(v4, v5); bfly(v6, v7);
            bfly(v0, v2); bfly(v1, v3); bfly(v4, v6); bfly(v5, v7);
            bfly(v0, v4); bfly(v1, v5); bfly(v2, v6); bfly(v3, v7);
            vst1q_f32(dp + 0,  vmulq_n_f32(v0, norm)); vst1q_f32(dp + 4,  vmulq_n_f32(v1, norm));
            vst1q_f32(dp + 8,  vmulq_n_f32(v2, norm)); vst1q_f32(dp + 12, vmulq_n_f32(v3, norm));
            vst1q_f32(dp + 16, vmulq_n_f32(v4, norm)); vst1q_f32(dp + 20, vmulq_n_f32(v5, norm));
            vst1q_f32(dp + 24, vmulq_n_f32(v6, norm)); vst1q_f32(dp + 28, vmulq_n_f32(v7, norm));
        }
        return;
    }
#endif

    for (int64_t k = ith; k < blocks; k += nth) {
        float tile[32];
        for (int i = 0; i < 32; ++i) tile[i] = input[32 * k + i];
        for (int stride = 1; stride < 32; stride *= 2) {
            for (int base = 0; base < 32; base += 2 * stride) {
                for (int j = 0; j < stride; ++j) {
                    const float u = tile[base + j], v = tile[base + j + stride];
                    tile[base + j] = u + v;
                    tile[base + j + stride] = u - v;
                }
            }
        }
        for (int i = 0; i < 32; ++i) output[32 * k + i] = tile[i] * norm;
    }
}

'''

if "edge_hadamard32" not in s:
    a = s.index("ggml_tensor * llm_graph_context::build_ffn(")
    b = s.index("    // NVFP4", a)
    f = s[a:b]
    assert f.count("int   il) const {") == 1
    s = s[:a] + neon_kernel + f.replace("int   il) const {", "int   il,\n                bool   rotate_down) const {") + s[b:]
    a = s.index("ggml_tensor * llm_graph_context::build_ffn(")
    b = s.index("    if (down) {\n        cur = build_lora_mm(down, cur);", a)
    s = s[:b] + s[b:].replace(
        "    if (down) {\n        cur = build_lora_mm(down, cur);",
        '''    if (down) {
        if (rotate_down) {
            GGML_ASSERT(!has_lora(down));
            const int n_h32_tasks = (ggml_nrows(cur) <= 4) ? 1 : GGML_N_TASKS_MAX;
            cur = ggml_map_custom1(ctx0, ggml_cont(ctx0, cur),
                                   edge_hadamard32, n_h32_tasks, nullptr);
            cb(cur, "ffn_down_hadamard32", il);
        }
        cur = build_lora_mm(down, cur);''',
        1,
    )
    p_cpp.write_text(s, encoding="utf-8")

# 3. src/models/qwen2.cpp
p_qwen = llama_root / "src" / "models" / "qwen2.cpp"
s = p_qwen.read_text(encoding="utf-8").replace("\r\n", "\n")
if "edge.ffn_down_hadamard32" not in s:
    a = s.index("        cur = build_ffn(cur,")
    b = s.index('        cb(cur, "ffn_out", il);', a)
    block = s[a:b]
    assert block.count("LLM_FFN_SILU, LLM_FFN_PAR, il);") == 1
    s = (
        s[:a]
        + '''        char marker[8] = {};
        const int marker_len = llama_model_meta_val_str(&model, "edge.ffn_down_hadamard32", marker, sizeof(marker));
        const bool rotate_ffn_down = marker_len >= 0;
        if (rotate_ffn_down) {
            GGML_ASSERT(marker_len == 1 && marker[0] == '1');
        }
'''
        + block.replace("LLM_FFN_SILU, LLM_FFN_PAR, il);", "LLM_FFN_SILU, LLM_FFN_PAR, il, rotate_ffn_down);")
        + s[b:]
    )
    p_qwen.write_text(s, encoding="utf-8")

print("NEON H32 patch applied cleanly to:", llama_root)
