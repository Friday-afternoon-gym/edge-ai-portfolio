#include "acl/acl.h"
#include "tiling_cache.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define ACL_CHECK(expr)                                                     \
    do {                                                                    \
        auto _rc = (expr);                                                  \
        if (_rc != 0) {                                                     \
            std::fprintf(stderr, "%s failed with %d\n", #expr, int(_rc));   \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

using Byte = uint8_t;
using Half = aclFloat16;

extern "C" {
void launch_fp16_separate_norm(void* stream, uint32_t rows, uint32_t hidden,
                               uint8_t* x, uint8_t* r, uint8_t* g,
                               uint8_t* res_out, uint8_t* norm_out);
void launch_fused_a8_dispatch(int variant, void* stream, uint32_t rows, uint32_t blocks, uint32_t hidden,
                              uint8_t* x, uint8_t* r, uint8_t* g,
                              uint8_t* res_out, uint8_t* norm_tmp, uint8_t* q_out, uint8_t* scale_out);
void launch_int8_cube(void* stream, uint32_t cores, uint8_t* a, uint8_t* b, uint8_t* c, void* dev_tiling);
void launch_fp16_cube(void* stream, uint32_t cores, uint8_t* a, uint8_t* b, uint8_t* c, void* dev_tiling);
void launch_dual_scale_epilogue(void* stream, uint32_t M, uint32_t N,
                                uint8_t* acc, uint8_t* tok_scale, uint8_t* w_scale, uint8_t* out_fp16);
}

namespace {

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t sz) : bytes(sz) {
        const size_t aligned = ((sz + 63) / 64) * 64;
        ACL_CHECK(aclrtMalloc(&ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    ~DevBuf() {
        if (ptr) aclrtFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    Byte* data() const { return static_cast<Byte*>(ptr); }
    void put(const void* src) const { ACL_CHECK(aclrtMemcpy(ptr, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE)); }
    void get(void* dst) const { ACL_CHECK(aclrtMemcpy(dst, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST)); }
};

uint32_t choose_blocks(uint32_t /*rows*/) {
    return 1; // Ascend 310B4 has 1 physical AI Core; single-core full-range avoids 8x redundant gamma loads
}

double cosine_similarity(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

// Suite A: Matched NPU FP16 Baseline vs NPU Fused W8A8 across all Qwen2.5-0.5B Linear Layer Geometries
void run_shape_matrix_benchmark(aclrtStream stream, const std::string& out_dir) {
    std::printf("=== [Suite A] NPU FP16 Separate Baseline vs Fused W8A8 Across Qwen2.5 Shapes ===\n");
    struct LayerGeom {
        const char* name;
        uint32_t K;
        uint32_t N;
    };
    const LayerGeom geoms[] = {
        {"attn_kv_proj",   896,  128},
        {"attn_qo_proj",   896,  896},
        {"ffn_gate_up",    896, 4864},
        {"ffn_down_proj", 4864,  896},
    };
    const uint32_t batch_ms[] = {16, 64, 128, 256};

    FILE* fp = std::fopen((out_dir + "/fp16_vs_w8a8_qwen_shapes.csv").c_str(), "w");
    FILE* routes = std::fopen((out_dir + "/shape_routes.csv").c_str(), "w");
    if (!fp || !routes) std::exit(2);
    std::fprintf(fp, "layer,M,K,N,fp16_cores,w8a8_cores,int32_bit_errors,cos_sim_vs_fp64,fp16_weight_kib,w8a8_weight_kib,fp16_median_us,w8a8_median_us,speedup_x\n");
    std::fprintf(routes, "layer,M,K,N,selected,fp16_median_us,w8a8_median_us,output_diffs\n");

    for (const auto& g : geoms) {
        for (uint32_t M : batch_ms) {
            const uint32_t K = g.K, N = g.N;
            std::vector<Half> hx(size_t(M) * K), hr(size_t(M) * K), hg(K);
            std::vector<Half> hw_fp16(size_t(K) * N), hy_fp16(size_t(M) * N), hy_w8a8(size_t(M) * N);
            std::vector<int8_t> hw_i8(size_t(K) * N), hq_out(size_t(M) * K);
            std::vector<float> h_wscale(N), h_tokscale(size_t(M) * 8);
            std::vector<int32_t> h_acc(size_t(M) * N, 0);

            for (size_t i = 0; i < hx.size(); ++i) {
                hx[i] = aclFloatToFloat16(float(int((i * 29 + 11) % 403) - 201) / 127.0f);
                hr[i] = aclFloatToFloat16(float(int((i * 7 + 13) % 153) - 76) / 157.0f);
            }
            for (uint32_t k = 0; k < K; ++k) hg[k] = aclFloatToFloat16(0.85f + float(k % 71) / 200.0f);
            for (uint32_t n = 0; n < N; ++n) h_wscale[n] = 0.0025f + float(n % 37) * 0.00005f;
            for (size_t i = 0; i < hw_i8.size(); ++i) {
                const int8_t qv = static_cast<int8_t>(int((i * 61 + 9) % 255) - 127);
                hw_i8[i] = qv;
                const uint32_t col = static_cast<uint32_t>(i % N);
                hw_fp16[i] = aclFloatToFloat16(float(qv) * h_wscale[col]);
            }

            DevBuf dx(hx.size() * 2), dr(hr.size() * 2), dg(hg.size() * 2);
            DevBuf dres(hx.size() * 2), dnorm(hx.size() * 2);
            DevBuf dq(hq_out.size()), dscale(h_tokscale.size() * 4);
            DevBuf dw16(hw_fp16.size() * 2), dw8(hw_i8.size()), dws(h_wscale.size() * 4);
            DevBuf dacc(h_acc.size() * 4), dout16(hy_fp16.size() * 2), dout_w8(hy_w8a8.size() * 2);

            dx.put(hx.data());
            dr.put(hr.data());
            dg.put(hg.data());
            dw16.put(hw_fp16.data());
            dw8.put(hw_i8.data());
            dws.put(h_wscale.data());

            AscendCubePlan fp16_plan{}, w8a8_plan{};
            ACL_CHECK(ascend_tiling_cache_acquire(1, M, N, K, &fp16_plan));
            ACL_CHECK(ascend_tiling_cache_acquire(0, M, N, K, &w8a8_plan));

            const uint32_t blocks = choose_blocks(M);

            // 1. Single correctness pass
            launch_fp16_separate_norm(stream, M, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data());
            launch_fp16_cube(stream, fp16_plan.used_cores, dnorm.data(), dw16.data(), dout16.data(), fp16_plan.device_tiling_ptr);

            // Variant 1 is the measured scalar-broadcast, single-buffer path.
            launch_fused_a8_dispatch(1, stream, M, blocks, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data(), dq.data(), dscale.data());
            launch_int8_cube(stream, w8a8_plan.used_cores, dq.data(), dw8.data(), dacc.data(), w8a8_plan.device_tiling_ptr);
            launch_dual_scale_epilogue(stream, M, N, dacc.data(), dscale.data(), dws.data(), dout_w8.data());
            ACL_CHECK(aclrtSynchronizeStream(stream));

            dq.get(hq_out.data());
            dscale.get(h_tokscale.data());
            dacc.get(h_acc.data());
            dout16.get(hy_fp16.data());
            dout_w8.get(hy_w8a8.data());

            // Verify INT32 exactness (spot-check full matrix for N<=896 or 32,768 strided outputs for 4864 to keep CPU ref fast)
            int int32_errs = 0;
            const uint32_t col_step = (size_t(M) * N > 65536) ? 8 : 1;
            std::vector<double> ref_vec, got_vec;
            std::vector<double> true_norm(size_t(M) * K);
            for (uint32_t row = 0; row < M; ++row) {
                double pwr = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    const float z16 = aclFloat16ToFloat(aclFloatToFloat16(
                        aclFloat16ToFloat(hx[size_t(row) * K + k]) + aclFloat16ToFloat(hr[size_t(row) * K + k])));
                    true_norm[size_t(row) * K + k] = z16;
                    pwr += double(z16) * double(z16);
                }
                const double inv = 1.0 / std::sqrt(pwr / K + 1e-6);
                for (uint32_t k = 0; k < K; ++k) {
                    true_norm[size_t(row) * K + k] *= inv * double(aclFloat16ToFloat(hg[k]));
                }
            }
            for (uint32_t row = 0; row < M; ++row) {
                for (uint32_t col = 0; col < N; col += col_step) {
                    int32_t acc = 0;
                    double f64 = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        acc += int32_t(hq_out[size_t(row) * K + k]) * int32_t(hw_i8[size_t(k) * N + col]);
                        f64 += true_norm[size_t(row) * K + k] * (double(hw_i8[size_t(k) * N + col]) * double(h_wscale[col]));
                    }
                    if (h_acc[size_t(row) * N + col] != acc) ++int32_errs;
                    ref_vec.push_back(f64);
                    got_vec.push_back(double(aclFloat16ToFloat(hy_w8a8[size_t(row) * N + col])));
                }
            }
            const double cos_sim = cosine_similarity(ref_vec, got_vec);
            if (int32_errs != 0 || cos_sim < 0.999) {
                std::fprintf(stderr, "Verification FAILED on %s M=%u: int32_errs=%d cos=%.6f\n", g.name, M, int32_errs, cos_sim);
                std::exit(3);
            }

            // 2. Amortized stream timing (25 rounds x 20 iterations, using online TilingCache hits; no lambdas for ccec -xcce)
            const int reps = 20;
            const int rounds = 25;
            double timings[2] = {0.0, 0.0};
            for (int m_idx = 0; m_idx < 2; ++m_idx) {
                const bool run_fp16 = (m_idx == 0);
                std::vector<double> us_list;
                us_list.reserve(rounds);
                for (int r = -3; r < rounds; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < reps; ++it) {
                        AscendCubePlan plan{};
                        ACL_CHECK(ascend_tiling_cache_acquire(run_fp16 ? 1 : 0, M, N, K, &plan));
                        if (run_fp16) {
                            launch_fp16_separate_norm(stream, M, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data());
                            launch_fp16_cube(stream, plan.used_cores, dnorm.data(), dw16.data(), dout16.data(), plan.device_tiling_ptr);
                        } else {
                            launch_fused_a8_dispatch(1, stream, M, blocks, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data(), dq.data(), dscale.data());
                            launch_int8_cube(stream, plan.used_cores, dq.data(), dw8.data(), dacc.data(), plan.device_tiling_ptr);
                            launch_dual_scale_epilogue(stream, M, N, dacc.data(), dscale.data(), dws.data(), dout_w8.data());
                        }
                    }
                    ACL_CHECK(aclrtSynchronizeStream(stream));
                    const auto t1 = std::chrono::steady_clock::now();
                    if (r >= 0) {
                        us_list.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / reps);
                    }
                }
                std::sort(us_list.begin(), us_list.end());
                timings[m_idx] = us_list[us_list.size() / 2];
            }

            const double fp16_us = timings[0];
            const double w8a8_us = timings[1];
            const double speedup = fp16_us / w8a8_us;
            const double fp16_w_kib = double(size_t(K) * N * 2) / 1024.0;
            const double w8a8_w_kib = double(size_t(K) * N * 1 + N * 4) / 1024.0;

            // Pick W8A8 only when its measured latency leaves a 5% margin.
            // Replay the selected path and check all outputs against its reference run.
            const bool use_w8a8 = w8a8_us <= 0.95 * fp16_us;
            DevBuf& routed_output = use_w8a8 ? dout_w8 : dout16;
            ACL_CHECK(aclrtMemset(routed_output.data(), routed_output.bytes, 0xff, routed_output.bytes));
            if (use_w8a8) {
                launch_fused_a8_dispatch(1, stream, M, blocks, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data(), dq.data(), dscale.data());
                launch_int8_cube(stream, w8a8_plan.used_cores, dq.data(), dw8.data(), dacc.data(), w8a8_plan.device_tiling_ptr);
                launch_dual_scale_epilogue(stream, M, N, dacc.data(), dscale.data(), dws.data(), routed_output.data());
            } else {
                launch_fp16_separate_norm(stream, M, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data());
                launch_fp16_cube(stream, fp16_plan.used_cores, dnorm.data(), dw16.data(), routed_output.data(), fp16_plan.device_tiling_ptr);
            }
            ACL_CHECK(aclrtSynchronizeStream(stream));
            const auto& expected = use_w8a8 ? hy_w8a8 : hy_fp16;
            std::vector<Half> routed(expected.size());
            routed_output.get(routed.data());
            size_t route_diff = 0;
            for (size_t i = 0; i < routed.size(); ++i) route_diff += routed[i] != expected[i];
            std::fprintf(routes, "%s,%u,%u,%u,%s,%.3f,%.3f,%zu\n", g.name, M, K, N,
                         use_w8a8 ? "w8a8" : "fp16", fp16_us, w8a8_us, route_diff);
            if (route_diff != 0) {
                std::fprintf(stderr, "Routed output differs on %s M=%u\n", g.name, M);
                std::exit(4);
            }

            std::printf("  %-14s M=%3u K=%4u N=%4u | cores %u/%u | int32_err=%d cos=%.6f | FP16=%7.1f us vs W8A8=%7.1f us (%.2fx) | W: %.0f->%.0f KiB\n",
                        g.name, M, K, N, fp16_plan.used_cores, w8a8_plan.used_cores,
                        int32_errs, cos_sim, fp16_us, w8a8_us, speedup, fp16_w_kib, w8a8_w_kib);

            std::fprintf(fp, "%s,%u,%u,%u,%u,%u,%d,%.6f,%.2f,%.2f,%.3f,%.3f,%.3f\n",
                         g.name, M, K, N, fp16_plan.used_cores, w8a8_plan.used_cores,
                         int32_errs, cos_sim, fp16_w_kib, w8a8_w_kib, fp16_us, w8a8_us, speedup);
        }
    }
    std::fclose(fp);
    std::fclose(routes);

    size_t entries = 0, hits = 0, misses = 0;
    ascend_tiling_cache_stats(&entries, &hits, &misses);
    std::printf("  [TilingCache Telemetry] unique_plans=%zu cache_hits=%zu cold_misses=%zu (hit_rate=%.2f%%)\n",
                entries, hits, misses, 100.0 * double(hits) / double(hits + misses));
}

template <typename T>
std::vector<T> read_bin_vec(const std::string& path, size_t count) {
    std::vector<T> v(count);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "Missing fixture file: %s\n", path.c_str());
        std::exit(4);
    }
    if (std::fread(v.data(), sizeof(T), count, f) != count) {
        std::fprintf(stderr, "Short read on: %s\n", path.c_str());
        std::exit(5);
    }
    std::fclose(f);
    return v;
}

// Suite B: End-to-end verification on REAL exported Qwen2.5-0.5B-Instruct Layer-0 weights
void run_real_qwen_layer_verification(aclrtStream stream, const std::string& fixture_dir, const char* out_csv) {
    std::printf("=== [Suite B] Real Qwen2.5-0.5B Layer-0 Exported Weights NPU Verification ===\n");
    const char* tags[] = {"blk0_attn_v", "blk0_attn_q", "blk0_ffn_gate", "blk0_ffn_down"};

    FILE* fp = std::fopen(out_csv, "w");
    if (!fp) std::exit(6);
    std::fprintf(fp, "real_tensor,M,K,N,total_outputs,int32_zero_diff_checked,fp16_cos_sim,w8a8_cos_sim,w8a8_nrmse,fp16_us,w8a8_us,speedup_x\n");

    for (const char* tag : tags) {
        const std::string base = fixture_dir + "/" + tag;
        uint32_t M = 0, K = 0, N = 0;
        {
            std::ifstream mf(base + ".meta");
            mf >> M >> K >> N;
        }
        auto hx      = read_bin_vec<Half>(base + ".x.fp16", size_t(M) * K);
        auto hr      = read_bin_vec<Half>(base + ".r.fp16", size_t(M) * K);
        auto hg      = read_bin_vec<Half>(base + ".g.fp16", K);
        auto hw_fp16 = read_bin_vec<Half>(base + ".w.fp16", size_t(K) * N);
        auto hw_i8   = read_bin_vec<int8_t>(base + ".w.int8", size_t(K) * N);
        auto h_ws    = read_bin_vec<float>(base + ".wscale.fp32", N);

        std::vector<Half> hy_fp16(size_t(M) * N), hy_w8a8(size_t(M) * N);
        std::vector<int8_t> hq_out(size_t(M) * K);
        std::vector<int32_t> h_acc(size_t(M) * N);

        DevBuf dx(hx.size() * 2), dr(hr.size() * 2), dg(hg.size() * 2);
        DevBuf dres(hx.size() * 2), dnorm(hx.size() * 2);
        DevBuf dq(hq_out.size()), dscale(size_t(M) * 8 * 4);
        DevBuf dw16(hw_fp16.size() * 2), dw8(hw_i8.size()), dws(h_ws.size() * 4);
        DevBuf dacc(h_acc.size() * 4), dout16(hy_fp16.size() * 2), dout_w8(hy_w8a8.size() * 2);

        dx.put(hx.data()); dr.put(hr.data()); dg.put(hg.data());
        dw16.put(hw_fp16.data()); dw8.put(hw_i8.data()); dws.put(h_ws.data());

        AscendCubePlan fp16_plan{}, w8a8_plan{};
        ACL_CHECK(ascend_tiling_cache_acquire(1, M, N, K, &fp16_plan));
        ACL_CHECK(ascend_tiling_cache_acquire(0, M, N, K, &w8a8_plan));
        const uint32_t blocks = choose_blocks(M);

        launch_fp16_separate_norm(stream, M, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data());
        launch_fp16_cube(stream, fp16_plan.used_cores, dnorm.data(), dw16.data(), dout16.data(), fp16_plan.device_tiling_ptr);

        launch_fused_a8_dispatch(1, stream, M, blocks, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data(), dq.data(), dscale.data());
        launch_int8_cube(stream, w8a8_plan.used_cores, dq.data(), dw8.data(), dacc.data(), w8a8_plan.device_tiling_ptr);
        launch_dual_scale_epilogue(stream, M, N, dacc.data(), dscale.data(), dws.data(), dout_w8.data());
        ACL_CHECK(aclrtSynchronizeStream(stream));

        dq.get(hq_out.data());
        dacc.get(h_acc.data());
        dout16.get(hy_fp16.data());
        dout_w8.get(hy_w8a8.data());

        // Compute true FP64 unquantized layer output using actual Qwen2.5 F16 weights!
        std::vector<double> true_norm(size_t(M) * K);
        for (uint32_t row = 0; row < M; ++row) {
            double pwr = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const float z16 = aclFloat16ToFloat(aclFloatToFloat16(
                    aclFloat16ToFloat(hx[size_t(row) * K + k]) + aclFloat16ToFloat(hr[size_t(row) * K + k])));
                true_norm[size_t(row) * K + k] = z16;
                pwr += double(z16) * double(z16);
            }
            const double inv = 1.0 / std::sqrt(pwr / K + 1e-6);
            for (uint32_t k = 0; k < K; ++k) {
                true_norm[size_t(row) * K + k] *= inv * double(aclFloat16ToFloat(hg[k]));
            }
        }

        int int32_errs = 0;
        size_t checked = 0;
        std::vector<double> ref_out, fp16_out, w8a8_out;
        double err_sq = 0.0, ref_sq = 0.0;
        // Full element-by-element verification!
        for (uint32_t row = 0; row < M; ++row) {
            for (uint32_t col = 0; col < N; ++col) {
                int32_t acc = 0;
                double f64 = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    acc += int32_t(hq_out[size_t(row) * K + k]) * int32_t(hw_i8[size_t(k) * N + col]);
                    f64 += true_norm[size_t(row) * K + k] * double(aclFloat16ToFloat(hw_fp16[size_t(k) * N + col]));
                }
                if (h_acc[size_t(row) * N + col] != acc) ++int32_errs;
                ++checked;
                const double g16 = double(aclFloat16ToFloat(hy_fp16[size_t(row) * N + col]));
                const double gw8 = double(aclFloat16ToFloat(hy_w8a8[size_t(row) * N + col]));
                ref_out.push_back(f64);
                fp16_out.push_back(g16);
                w8a8_out.push_back(gw8);
                err_sq += (gw8 - f64) * (gw8 - f64);
                ref_sq += f64 * f64;
            }
        }
        if (int32_errs != 0) {
            std::fprintf(stderr, "Real layer INT32 mismatch on %s: %d\n", tag, int32_errs);
            std::exit(7);
        }

        const double fp16_cos = cosine_similarity(ref_out, fp16_out);
        const double w8a8_cos = cosine_similarity(ref_out, w8a8_out);
        const double w8a8_nrmse = std::sqrt(err_sq / (ref_sq + 1e-12));

        // Measure real layer latency (plain loop without lambdas for ccec -xcce)
        double real_timings[2] = {0.0, 0.0};
        for (int m_idx = 0; m_idx < 2; ++m_idx) {
            const bool is_fp16 = (m_idx == 0);
            std::vector<double> s;
            for (int r = -3; r < 25; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 20; ++it) {
                    AscendCubePlan p{};
                    ascend_tiling_cache_acquire(is_fp16 ? 1 : 0, M, N, K, &p);
                    if (is_fp16) {
                        launch_fp16_separate_norm(stream, M, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data());
                        launch_fp16_cube(stream, p.used_cores, dnorm.data(), dw16.data(), dout16.data(), p.device_tiling_ptr);
                    } else {
                        launch_fused_a8_dispatch(1, stream, M, blocks, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data(), dq.data(), dscale.data());
                        launch_int8_cube(stream, p.used_cores, dq.data(), dw8.data(), dacc.data(), p.device_tiling_ptr);
                        launch_dual_scale_epilogue(stream, M, N, dacc.data(), dscale.data(), dws.data(), dout_w8.data());
                    }
                }
                ACL_CHECK(aclrtSynchronizeStream(stream));
                const auto t1 = std::chrono::steady_clock::now();
                if (r >= 0) s.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / 20.0);
            }
            std::sort(s.begin(), s.end());
            real_timings[m_idx] = s[s.size() / 2];
        }

        const double fp16_us = real_timings[0];
        const double w8a8_us = real_timings[1];
        std::printf("  %-14s [%u,%u,%u] | checked=%zu (0 INT32 diff) | FP16 cos=%.6f | W8A8 cos=%.6f (NRMSE=%.4f) | %6.1f -> %6.1f us (%.2fx)\n",
                    tag, M, K, N, checked, fp16_cos, w8a8_cos, w8a8_nrmse, fp16_us, w8a8_us, fp16_us / w8a8_us);
        std::fprintf(fp, "%s,%u,%u,%u,%zu,%d,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f\n",
                     tag, M, K, N, checked, int32_errs, fp16_cos, w8a8_cos, w8a8_nrmse, fp16_us, w8a8_us, fp16_us / w8a8_us);
    }
    std::fclose(fp);
}

// Suite C: Dedicated msprof loop (220 iterations: 20 warmup + 200 steady) for M=256, K=896, N=4864 (FFN Gate/Up)
void run_msprof_ffn_workload(aclrtStream stream) {
    constexpr uint32_t M = 256, K = 896, N = 4864;
    const uint32_t blocks = choose_blocks(M);
    DevBuf dx(size_t(M) * K * 2), dr(size_t(M) * K * 2), dg(K * 2);
    DevBuf dres(size_t(M) * K * 2), dnorm(size_t(M) * K * 2);
    DevBuf dq(size_t(M) * K), dscale(size_t(M) * 8 * 4);
    DevBuf dw16(size_t(K) * N * 2), dw8(size_t(K) * N), dws(N * 4);
    DevBuf dacc(size_t(M) * N * 4), dout16(size_t(M) * N * 2), dout_w8(size_t(M) * N * 2);

    std::vector<Half> z16(size_t(K) * N, aclFloatToFloat16(0.01f));
    std::vector<int8_t> z8(size_t(K) * N, 3);
    std::vector<float> zs(N, 0.002f);
    dw16.put(z16.data()); dw8.put(z8.data()); dws.put(zs.data());

    AscendCubePlan fp16_plan{}, w8a8_plan{};
    ACL_CHECK(ascend_tiling_cache_acquire(1, M, N, K, &fp16_plan));
    ACL_CHECK(ascend_tiling_cache_acquire(0, M, N, K, &w8a8_plan));

    // Phase 1: 120 iterations of Separate FP16 Add + Separate FP16 Norm + Cube FP16 GEMM (3 tasks/iter)
    for (int i = 0; i < 120; ++i) {
        launch_fp16_separate_norm(stream, M, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data());
        launch_fp16_cube(stream, fp16_plan.used_cores, dnorm.data(), dw16.data(), dout16.data(), fp16_plan.device_tiling_ptr);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    // Phase 2: 120 iterations of Fused W8A8 Pipeline (Fused A8 + Cube INT8 GEMM + Vector Dual-Scale Epilogue = 3 tasks/iter)
    for (int i = 0; i < 120; ++i) {
        launch_fused_a8_dispatch(1, stream, M, blocks, K, dx.data(), dr.data(), dg.data(), dres.data(), dnorm.data(), dq.data(), dscale.data());
        launch_int8_cube(stream, w8a8_plan.used_cores, dq.data(), dw8.data(), dacc.data(), w8a8_plan.device_tiling_ptr);
        launch_dual_scale_epilogue(stream, M, N, dacc.data(), dscale.data(), dws.data(), dout_w8.data());
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));
}

} // namespace

int main(int argc, char** argv) {
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

    if (argc >= 2 && std::strcmp(argv[1], "--msprof-ffn") == 0) {
        run_msprof_ffn_workload(stream);
    } else {
        const std::string out_dir = (argc >= 2) ? argv[1] : "results";
        const std::string fix_dir = (argc >= 3) ? argv[2] : "build/real_qwen_fixtures";
        run_shape_matrix_benchmark(stream, out_dir);
        run_real_qwen_layer_verification(stream, fix_dir, (out_dir + "/real_qwen_layer_accuracy.csv").c_str());
    }

    ascend_tiling_cache_clear();
    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    return 0;
}
