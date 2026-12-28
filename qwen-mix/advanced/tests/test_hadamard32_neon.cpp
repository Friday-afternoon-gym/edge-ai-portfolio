#include "hadamard32_neon.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using namespace edge_llm;

int main(int argc, char** argv) {
    const char* csv_path = (argc > 1) ? argv[1] : "neon_h32_kernel.csv";
    constexpr int K = 4864; // Qwen2.5-0.5B FFN-down input hidden dimension (152 blocks of 32)

    // 1. Strict numerical & involutory orthonormality unit test
    {
        const int total = 64 * K;
        std::vector<float> x(total), y_scalar(total), y_neon(total), x_recon(total);
        for (int i = 0; i < total; ++i) {
            // Include synthetic SwiGLU-style 50x channel outliers
            const float base = std::sin(i * 0.137f) * 1.5f;
            x[i] = ((i % 32) == 7) ? (base * 45.0f) : base;
        }
        hadamard32_scalar_range(y_scalar.data(), x.data(), total);
        hadamard32_fast_range(y_neon.data(), x.data(), total);
        hadamard32_fast_range(x_recon.data(), y_neon.data(), total); // H32 * H32 = I

        float max_diff_vs_scalar = 0.0f;
        float max_recon_err = 0.0f;
        for (int i = 0; i < total; ++i) {
            max_diff_vs_scalar = std::max(max_diff_vs_scalar, std::fabs(y_scalar[i] - y_neon[i]));
            max_recon_err = std::max(max_recon_err, std::fabs(x_recon[i] - x[i]));
        }
        std::printf("[UNIT TEST] H32 NEON vs Scalar max_abs_diff = %.9g | Orthonormal recon max_err = %.9g\n",
                    max_diff_vs_scalar, max_recon_err);
        if (max_diff_vs_scalar > 1e-5f || max_recon_err > 1e-4f) {
            std::fprintf(stderr, "H32 unit test FAILED!\n");
            return 1;
        }
    }

    // 2. Micro-benchmark across M = {1, 32, 128, 512} (1-thread and 3-thread)
    FILE* fp = std::fopen(csv_path, "w");
    if (!fp) return 2;
    std::fprintf(fp, "tokens_m,width_k,threads,scalar_median_us,neon_median_us,speedup_x,neon_gbps\n");

    const int m_list[] = {1, 32, 128, 512};
    const int t_list[] = {1, 3};

    for (int threads : t_list) {
        for (int m : m_list) {
            const int64_t total = static_cast<int64_t>(m) * K;
            std::vector<float> src(static_cast<size_t>(total), 0.42f);
            std::vector<float> dst(static_cast<size_t>(total), 0.0f);
            for (int64_t i = 0; i < total; ++i) src[static_cast<size_t>(i)] = float((i % 97) - 48) * 0.125f;

            const int reps = (m <= 32) ? 600 : 160;
            const int rounds = 25;

            auto bench_fn = [&](bool use_neon) {
                std::vector<double> samples;
                samples.reserve(rounds);
                for (int r = -3; r < rounds; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    if (threads == 1) {
                        for (int it = 0; it < reps; ++it) {
                            if (use_neon) hadamard32_fast_range(dst.data(), src.data(), total, 0, 1);
                            else hadamard32_scalar_range(dst.data(), src.data(), total, 0, 1);
                        }
                    } else {
                        for (int it = 0; it < reps; ++it) {
                            std::vector<std::thread> pool;
                            pool.reserve(static_cast<size_t>(threads - 1));
                            for (int tid = 1; tid < threads; ++tid) {
                                pool.emplace_back([&, tid]() {
                                    if (use_neon) hadamard32_fast_range(dst.data(), src.data(), total, tid, threads);
                                    else hadamard32_scalar_range(dst.data(), src.data(), total, tid, threads);
                                });
                            }
                            if (use_neon) hadamard32_fast_range(dst.data(), src.data(), total, 0, threads);
                            else hadamard32_scalar_range(dst.data(), src.data(), total, 0, threads);
                            for (auto& th : pool) th.join();
                        }
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    if (r >= 0) {
                        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
                        samples.push_back(us);
                    }
                }
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };

            const double scalar_us = bench_fn(false);
            const double neon_us = bench_fn(true);
            const double speedup = scalar_us / neon_us;
            // Read + write bytes
            const double bytes = static_cast<double>(total) * sizeof(float) * 2.0;
            const double gbps = (bytes / (neon_us * 1e-6)) / 1e9;

            std::printf("M=%3d K=%d T=%d | Scalar=%8.2f us | NEON=%8.2f us | Speedup=%.2fx | %.2f GB/s\n",
                        m, K, threads, scalar_us, neon_us, speedup, gbps);
            std::fprintf(fp, "%d,%d,%d,%.3f,%.3f,%.3f,%.3f\n",
                         m, K, threads, scalar_us, neon_us, speedup, gbps);
        }
    }
    std::fclose(fp);
    return 0;
}
