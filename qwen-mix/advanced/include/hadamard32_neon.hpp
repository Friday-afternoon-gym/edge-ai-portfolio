#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edge_llm {

// Portable scalar 32-point orthonormal Sylvester Walsh-Hadamard Transform (baseline reference)
inline void hadamard32_scalar_block(float* dst, const float* src) {
    constexpr float kNorm = 0.17677669529663688f; // 1 / sqrt(32)
    float tile[32];
    for (int i = 0; i < 32; ++i) tile[i] = src[i];
    for (int stride = 1; stride < 32; stride *= 2) {
        for (int base = 0; base < 32; base += 2 * stride) {
            for (int j = 0; j < stride; ++j) {
                const float u = tile[base + j];
                const float v = tile[base + j + stride];
                tile[base + j] = u + v;
                tile[base + j + stride] = u - v;
            }
        }
    }
    for (int i = 0; i < 32; ++i) dst[i] = tile[i] * kNorm;
}

inline void hadamard32_scalar_range(float* dst, const float* src, int64_t total_floats, int ith = 0, int nth = 1) {
    const int64_t blocks = total_floats / 32;
    for (int64_t k = ith; k < blocks; k += nth) {
        hadamard32_scalar_block(dst + 32 * k, src + 32 * k);
    }
}

#if defined(__ARM_NEON) || defined(__aarch64__)
// In-register ARMv8 NEON 32-point orthonormal FWHT.
// Keeps all 32 floats inside eight 128-bit registers (v0..v7) across all 5 butterfly stages
// in exact stride = 1 -> 2 -> 4 -> 8 -> 16 order, eliminating stack spills and matching
// scalar IEEE-754 addition order bit-for-bit.
static inline void neon_butterfly_s1_pair(float32x4_t& a, float32x4_t& b) {
    const float32x4_t even = vuzp1q_f32(a, b);
    const float32x4_t odd  = vuzp2q_f32(a, b);
    const float32x4_t sum  = vaddq_f32(even, odd);
    const float32x4_t diff = vsubq_f32(even, odd);
    a = vzip1q_f32(sum, diff);
    b = vzip2q_f32(sum, diff);
}

static inline float32x4_t neon_butterfly_s2(float32x4_t v) {
    const float32x2_t lo = vget_low_f32(v);
    const float32x2_t hi = vget_high_f32(v);
    return vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
}

#define EDGE_NEON_BUTTERFLY_VEC(A, B)         \
    do {                                      \
        const float32x4_t _u = (A);           \
        const float32x4_t _v = (B);           \
        (A) = vaddq_f32(_u, _v);              \
        (B) = vsubq_f32(_u, _v);              \
    } while (0)

inline void hadamard32_neon_block(float* dst, const float* src) {
    constexpr float kNorm = 0.17677669529663688f;
    float32x4_t v0 = vld1q_f32(src + 0);
    float32x4_t v1 = vld1q_f32(src + 4);
    float32x4_t v2 = vld1q_f32(src + 8);
    float32x4_t v3 = vld1q_f32(src + 12);
    float32x4_t v4 = vld1q_f32(src + 16);
    float32x4_t v5 = vld1q_f32(src + 20);
    float32x4_t v6 = vld1q_f32(src + 24);
    float32x4_t v7 = vld1q_f32(src + 28);

    // Stage 1: stride = 1
    neon_butterfly_s1_pair(v0, v1);
    neon_butterfly_s1_pair(v2, v3);
    neon_butterfly_s1_pair(v4, v5);
    neon_butterfly_s1_pair(v6, v7);

    // Stage 2: stride = 2
    v0 = neon_butterfly_s2(v0);
    v1 = neon_butterfly_s2(v1);
    v2 = neon_butterfly_s2(v2);
    v3 = neon_butterfly_s2(v3);
    v4 = neon_butterfly_s2(v4);
    v5 = neon_butterfly_s2(v5);
    v6 = neon_butterfly_s2(v6);
    v7 = neon_butterfly_s2(v7);

    // Stage 3: stride = 4
    EDGE_NEON_BUTTERFLY_VEC(v0, v1);
    EDGE_NEON_BUTTERFLY_VEC(v2, v3);
    EDGE_NEON_BUTTERFLY_VEC(v4, v5);
    EDGE_NEON_BUTTERFLY_VEC(v6, v7);

    // Stage 4: stride = 8
    EDGE_NEON_BUTTERFLY_VEC(v0, v2);
    EDGE_NEON_BUTTERFLY_VEC(v1, v3);
    EDGE_NEON_BUTTERFLY_VEC(v4, v6);
    EDGE_NEON_BUTTERFLY_VEC(v5, v7);

    // Stage 5: stride = 16
    EDGE_NEON_BUTTERFLY_VEC(v0, v4);
    EDGE_NEON_BUTTERFLY_VEC(v1, v5);
    EDGE_NEON_BUTTERFLY_VEC(v2, v6);
    EDGE_NEON_BUTTERFLY_VEC(v3, v7);

    // Orthonormal scaling (1 / sqrt(32)) and contiguous store
    vst1q_f32(dst + 0,  vmulq_n_f32(v0, kNorm));
    vst1q_f32(dst + 4,  vmulq_n_f32(v1, kNorm));
    vst1q_f32(dst + 8,  vmulq_n_f32(v2, kNorm));
    vst1q_f32(dst + 12, vmulq_n_f32(v3, kNorm));
    vst1q_f32(dst + 16, vmulq_n_f32(v4, kNorm));
    vst1q_f32(dst + 20, vmulq_n_f32(v5, kNorm));
    vst1q_f32(dst + 24, vmulq_n_f32(v6, kNorm));
    vst1q_f32(dst + 28, vmulq_n_f32(v7, kNorm));
}

#undef EDGE_NEON_BUTTERFLY_VEC

inline void hadamard32_fast_range(float* dst, const float* src, int64_t total_floats, int ith = 0, int nth = 1) {
    const int64_t blocks = total_floats / 32;
    for (int64_t k = ith; k < blocks; k += nth) {
        hadamard32_neon_block(dst + 32 * k, src + 32 * k);
    }
}
#else
inline void hadamard32_fast_range(float* dst, const float* src, int64_t total_floats, int ith = 0, int nth = 1) {
    hadamard32_scalar_range(dst, src, total_floats, ith, nth);
}
#endif

} // namespace edge_llm
