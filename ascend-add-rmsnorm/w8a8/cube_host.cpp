#include "acl/acl.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(expr)                                                     \
    do {                                                                \
        auto code = (expr);                                             \
        if (code != 0) {                                                \
            std::fprintf(stderr, "%s returned %d\n", #expr, int(code)); \
            return 1;                                                   \
        }                                                               \
    } while (0)

using Byte = uint8_t;
using Half = aclFloat16;

// From npu-dynamic/kernel.cpp: variant=3 is Pure-Vector FusedAddRMSNormDynamicQuant
// Signature in npu-dynamic/kernel.cpp — we verify exact signature before linking!
void dispatch(int variant, void* stream, uint32_t rows, uint32_t blocks, uint32_t hidden,
              Byte* x, Byte* r, Byte* g, Byte* rs, Byte* ny, Byte* q, Byte* s);
void cube_run(void* stream, uint8_t* a, uint8_t* b, uint8_t* c, uint8_t* tile);
void scale_run(void* stream, uint8_t* accumulator, uint8_t* token, uint8_t* weight, uint8_t* output);

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t size) : bytes(size) {
        size_t aligned = ((size + 63) / 64) * 64;
        if (aclrtMalloc(&ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST) != 0) std::abort();
    }
    ~DeviceBuffer() {
        if (ptr) aclrtFree(ptr);
    }
    Byte* data() const { return static_cast<Byte*>(ptr); }
    int put(const void* src) const { return aclrtMemcpy(ptr, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE); }
    int get(void* dst) const { return aclrtMemcpy(dst, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST); }
};

static int RunW8A8EndToEnd(aclrtStream stream, const char* tiling_file) {
    constexpr int M = 16, K = 896, N = 128;

    FILE* tf = std::fopen(tiling_file, "rb");
    if (!tf) {
        std::fprintf(stderr, "Cannot open %s\n", tiling_file);
        return 4;
    }
    std::fseek(tf, 0, SEEK_END);
    long tsize = std::ftell(tf);
    std::fseek(tf, 0, SEEK_SET);
    std::vector<uint8_t> encoded(static_cast<size_t>(tsize));
    if (std::fread(encoded.data(), 1, encoded.size(), tf) != encoded.size()) {
        std::fclose(tf);
        return 5;
    }
    std::fclose(tf);

    std::vector<Half> x(M * K), residual(M * K), gamma(K), y(M * N);
    std::vector<int8_t> q(M * K), w(K * N);
    std::vector<int32_t> computed(M * N, -1);
    std::vector<float> a_padded(M * 8), a(M), wt(N);

    for (int i = 0; i < M * K; ++i) {
        x[i] = aclFloatToFloat16(float((i * 29 + 11) % 403 - 201) / 127.0f);
        residual[i] = aclFloatToFloat16(float((i * 7 + 13) % 153 - 76) / 157.0f);
    }
    for (int i = 0; i < K; ++i) gamma[i] = aclFloatToFloat16(0.8f + (i % 71) / 175.0f);
    for (int i = 0; i < K * N; ++i) w[i] = int8_t((i * 61 + 9) % 255 - 127);
    for (int i = 0; i < N; ++i) wt[i] = 0.002f + (i % 37) * 0.00006f;

    DeviceBuffer dx(M * K * 2), dr(M * K * 2), dg(K * 2), rs(M * K * 2), ny(M * K * 2);
    DeviceBuffer dq(M * K), ds(M * 8 * sizeof(float));
    DeviceBuffer dw(K * N), weight_scale(N * sizeof(float)), dy(M * N * 2), accumulator(M * N * 4);
    DeviceBuffer tiling_data(encoded.size());

    CHECK(dx.put(x.data()));
    CHECK(dr.put(residual.data()));
    CHECK(dg.put(gamma.data()));
    CHECK(dw.put(w.data()));
    CHECK(weight_scale.put(wt.data()));
    CHECK(tiling_data.put(encoded.data()));
    CHECK(accumulator.put(computed.data()));

    // 1. Pure-Vector FusedAddRMSNormDynamicQuant -> FP16 Residual + INT8 Activations + Per-Token Scale
    dispatch(3, stream, M, 8, K, dx.data(), dr.data(), dg.data(), rs.data(), ny.data(), dq.data(), ds.data());
    // 2. DaVinci AI Core Cube Unit INT8 x INT8 -> INT32 MatMul ([16, 896] x [896, 128])
    cube_run(stream, dq.data(), dw.data(), accumulator.data(), tiling_data.data());
    // 3. DaVinci AI Core Vector Unit Per-Token x Per-Channel Scale Dequant -> FP16 ([16, 128])
    scale_run(stream, accumulator.data(), ds.data(), weight_scale.data(), dy.data());
    CHECK(aclrtSynchronizeStream(stream));

    CHECK(ds.get(a_padded.data()));
    CHECK(dq.get(q.data()));
    CHECK(accumulator.get(computed.data()));
    CHECK(dy.get(y.data()));

    for (int i = 0; i < M; ++i) {
        a[i] = a_padded[i * 8];
        if (!std::isfinite(a[i]) || a[i] <= 0) return 2;
    }

    int bad = 0, integer_diff = 0;
    double max_error = 0, square_error = 0, square_ref = 0;
    double sum_end2end_sq = 0, sum_fp64_ref_sq = 0;

    // Also compute true FP64 end-to-end unquantized RMSNorm(X + R) @ (W * wt) reference!
    std::vector<double> true_norm(M * K);
    for (int row = 0; row < M; ++row) {
        double pwr = 0;
        for (int k = 0; k < K; ++k) {
            float s16 = aclFloat16ToFloat(aclFloatToFloat16(
                aclFloat16ToFloat(x[row * K + k]) + aclFloat16ToFloat(residual[row * K + k])));
            true_norm[row * K + k] = s16;
            pwr += double(s16) * double(s16);
        }
        double inv = 1.0 / std::sqrt(pwr / K + 1.0e-6);
        for (int k = 0; k < K; ++k) {
            true_norm[row * K + k] *= inv * double(aclFloat16ToFloat(gamma[k]));
        }
    }

    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            int32_t acc = 0;
            double fp64_proj = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += int32_t(q[row * K + k]) * int32_t(w[k * N + col]);
                fp64_proj += true_norm[row * K + k] * (double(w[k * N + col]) * double(wt[col]));
            }
            integer_diff += (computed[row * N + col] != acc);
            const float want = float(acc) * a[row] * wt[col];
            const float got  = aclFloat16ToFloat(y[row * N + col]);
            const double err = std::abs(double(got) - double(want));
            if (err > max_error) max_error = err;
            square_error += err * err;
            square_ref += double(want) * double(want);
            sum_end2end_sq += (double(got) - fp64_proj) * (double(got) - fp64_proj);
            sum_fp64_ref_sq += fp64_proj * fp64_proj;
            if (!std::isfinite(got) || err > 0.003 + 0.002 * std::abs(want)) ++bad;
        }
    }

    // Measure amortized W8A8 end-to-end 3-stage pipeline latency (40 rounds x 30 reps)
    std::vector<double> samples;
    for (int r = -4; r < 40; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 30; ++k) {
            dispatch(3, stream, M, 8, K, dx.data(), dr.data(), dg.data(), rs.data(), ny.data(), dq.data(), ds.data());
            cube_run(stream, dq.data(), dw.data(), accumulator.data(), tiling_data.data());
            scale_run(stream, accumulator.data(), ds.data(), weight_scale.data(), dy.data());
        }
        CHECK(aclrtSynchronizeStream(stream));
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 30.0;
        if (r >= 0) samples.push_back(us);
    }
    std::sort(samples.begin(), samples.end());
    double median_us = 0.5 * (samples[19] + samples[20]);
    double p95_us = samples[38];

    std::printf(
        "W8A8_E2E M=%d K=%d N=%d integer_diff=%d fp16_dequant_errors=%d dequant_max_abs=%.8g "
        "dequant_nrmse=%.8g w8a8_vs_fp64_nrmse=%.8g e2e_median_us=%.3f e2e_p95_us=%.3f\n",
        M, K, N, integer_diff, bad, max_error,
        std::sqrt(square_error / square_ref),
        std::sqrt(sum_end2end_sq / sum_fp64_ref_sq),
        median_us, p95_us);

    return (bad || integer_diff) ? 3 : 0;
}

int main(int argc, char** argv) {
    const char* tiling_file = (argc > 1) ? argv[1] : "cube_tiling.bin";
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    const int status = RunW8A8EndToEnd(stream, tiling_file);
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    return status;
}
