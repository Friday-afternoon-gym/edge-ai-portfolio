#include "edge_llm_runtime.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace edge_llm;

namespace {

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// 1. Evaluate Adaptive Speculative Decoding vs Disabled vs Fixed Lookup
// Using F16 model (or ubatch-consistent setup) so batch verification is strictly token-identical
int run_speculative_benchmark(const char* f16_model_path, const char* out_csv) {
    std::printf("=== [Bench 1] Adaptive N-gram Speculative Decoding Benchmark ===\n");
    RuntimeConfig cfg;
    cfg.model_path = f16_model_path;
    cfg.n_ctx = 2048;
    cfg.n_batch = 256;
    cfg.n_ubatch = 128;
    cfg.n_threads = 3;
    cfg.flash_attn = false;
    cfg.type_k = GGML_TYPE_F16;
    cfg.type_v = GGML_TYPE_F16;

    EdgeLLMRuntime rt(cfg);

    struct Workload {
        const char* name;
        std::string prompt;
    };

    const std::vector<Workload> workloads = {
        {
            "structured_json_schema",
            "<|im_start|>system\nYou convert device telemetry logs into strict JSON records repeating exact field names and hardware tags.<|im_end|>\n"
            "<|im_start|>user\nConvert the following two records using the exact template:\n"
            "Template: {\"device_node\": \"atlas-200i-dk-a2\", \"compute_backend\": \"ascend-310b4-w8a8\", \"quant_policy\": \"per-token-int8-dynamic\", \"status\": \"VERIFIED_OK\"}\n"
            "Record 1: {\"device_node\": \"atlas-200i-dk-a2\", \"compute_backend\": \"ascend-310b4-w8a8\", \"quant_policy\": \"per-token-int8-dynamic\", \"status\": \"VERIFIED_OK\"}\n"
            "Now output Record 2 and Record 3 verbatim in the exact same JSON format:<|im_end|>\n"
            "<|im_start|>assistant\nRecord 2: "
        },
        {
            "rag_code_extraction",
            "<|im_start|>system\nExtract the exact C++ function signature and loop condition verbatim from the reference snippet.<|im_end|>\n"
            "<|im_start|>user\nReference snippet:\n"
            "```cpp\n"
            "bool BoundedQueue::pop_item(TensorPacket& packet_out) {\n"
            "    std::unique_lock<std::mutex> lock(queue_mutex_);\n"
            "    cv_not_empty_.wait(lock, [&]{ return !ring_buffer_.empty() || shutdown_flag_; });\n"
            "    if (ring_buffer_.empty()) return false;\n"
            "}\n"
            "```\n"
            "Repeat the exact C++ snippet above verbatim without changing any identifier:<|im_end|>\n"
            "<|im_start|>assistant\n```cpp\n"
        },
        {
            "open_domain_free_qa",
            "<|im_start|>system\nYou are a helpful physics and computer architecture tutor. Answer concisely in your own words without repeating phrases from the question.<|im_end|>\n"
            "<|im_start|>user\nIn modern microprocessors, we often talk about instruction pipelines, branch prediction, cache coherence protocols, and virtual memory page tables, "
            "and we also see terms like memory bandwidth, cache lines, translation lookaside buffers, and out-of-order execution in textbooks. "
            "Explain intuitively why a single-threaded pointer-chasing linked list traversal cannot saturate DDR memory bandwidth.<|im_end|>\n"
            "<|im_start|>assistant\n"
        }
    };

    const struct ModeInfo {
        SpecMode mode;
        const char* label;
    } modes[] = {
        {SpecMode::DISABLED, "baseline_no_draft"},
        {SpecMode::FIXED_LOOKUP, "fixed_lookup_d8"},
        {SpecMode::ADAPTIVE_GATED, "adaptive_gated_d8"}
    };

    FILE* fp = std::fopen(out_csv, "w");
    if (!fp) return 2;
    std::setvbuf(fp, nullptr, _IOLBF, 0);
    std::fprintf(fp, "workload,mode,gen_tokens,exact_token_match,median_tps,speedup_vs_base,tpot_p50_ms,tpot_p95_ms,drafted,accepted,accept_rate_pct,forward_steps\n");

    constexpr int GEN_LEN = 48;
    constexpr int REPEATS = 3;

    for (const auto& wl : workloads) {
        std::vector<llama_token> gold_ids;
        double base_tps = 1.0;

        for (const auto& m : modes) {
            std::vector<double> tps_runs, p50_runs, p95_runs;
            GenerationResult last_res;
            bool all_exact = true;

            for (int r = 0; r < REPEATS; ++r) {
                GenerationResult g = rt.generate(wl.prompt, GEN_LEN, false, m.mode, 8);
                if (m.mode == SpecMode::DISABLED && r == 0) {
                    gold_ids = g.tokens;
                } else if (g.tokens != gold_ids) {
                    all_exact = false;
                }
                tps_runs.push_back(g.decode_tps);
                p50_runs.push_back(g.tpot_p50_ms);
                p95_runs.push_back(g.tpot_p95_ms);
                last_res = g;
            }

            const double med_tps = median_of(tps_runs);
            const double med_p50 = median_of(p50_runs);
            const double med_p95 = median_of(p95_runs);
            if (m.mode == SpecMode::DISABLED) base_tps = med_tps;
            const double speedup = med_tps / base_tps;
            const double acc_pct = last_res.drafted_tokens > 0
                ? (100.0 * static_cast<double>(last_res.accepted_tokens) / static_cast<double>(last_res.drafted_tokens))
                : 0.0;

            std::printf("  %-24s | %-18s | match=%d | %6.2f tok/s (%.2fx) | P50=%5.1f ms | accept=%d/%d (%.1f%%) | steps=%d\n",
                        wl.name, m.label, all_exact ? 1 : 0, med_tps, speedup, med_p50,
                        last_res.accepted_tokens, last_res.drafted_tokens, acc_pct, last_res.forward_steps);

            std::fprintf(fp, "%s,%s,%zu,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%.2f,%d\n",
                         wl.name, m.label, last_res.tokens.size(), all_exact ? 1 : 0,
                         med_tps, speedup, med_p50, med_p95,
                         last_res.drafted_tokens, last_res.accepted_tokens, acc_pct, last_res.forward_steps);
        }
    }
    std::fclose(fp);
    return 0;
}

// 2. Evaluate Edge C++ Serving Runtime: Stateless Full-Prefill vs Prefix-KV Slot Reuse (F16 KV vs Asymmetric K8V4)
int run_prefix_serving_benchmark(const char* rot_q4_model_path, const char* out_csv) {
    std::printf("=== [Bench 2] Prefix KV Cache Reuse & K8V4 Serving SLA Benchmark ===\n");

    // Construct a realistic ~600-token shared System Prompt + Tool/Robot SDK specification
    std::string shared_prefix =
        "<|im_start|>system\n"
        "You are an Embodied AI Edge Runtime Assistant deployed on an ARM64 SoC. "
        "Always adhere to the following runtime diagnostic specification and hardware constraints:\n";
    const char* spec_paragraphs[] = {
        "1. Memory Pool Policy: All inference intermediate tensors must be allocated from a pre-warmed static arena during session initialization; dynamic heap allocations inside the 30Hz planning loop are strictly prohibited to bound P99 tail latency.\n",
        "2. KV Cache Management: Shared system instructions and environment tool schemas are pinned in KV sequence slot 0. Incoming user queries only append delta tokens starting at prefix_len and evict trailing positions after response completion.\n",
        "3. Quantization & Operator Dispatch: Linear projections execute 4-bit block-quantized Q4_0 kernels accelerated via ARM KleidiAI SDOT micro-kernels, paired with an in-register ARM NEON 32-point Walsh-Hadamard activation transform prior to FFN-down.\n",
        "4. Watchdog & Timeout Safety: Every inference response carries a monotonic timestamp. If inference latency exceeds the 150ms soft deadline, the motion controller consumes the remaining trajectory chunk and transitions to safe damping hold.\n"
    };
    for (int repeat = 0; repeat < 8; ++repeat) {
        shared_prefix += spec_paragraphs[repeat % 4];
    }
    shared_prefix += "<|im_end|>\n";

    const std::vector<std::string> user_queries = {
        "<|im_start|>user\nSummarize the memory pool policy in one short sentence.<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nHow are incoming user queries handled in KV sequence slot 0?<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nWhich SIMD micro-kernel accelerates the Q4_0 linear projections?<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nWhat happens if inference latency exceeds the soft deadline?<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nWhy are dynamic heap allocations prohibited inside the planning loop?<|im_end|>\n<|im_start|>assistant\n"
    };

    struct ServingCase {
        const char* label;
        bool reuse_prefix;
        ggml_type k_type;
        ggml_type v_type;
    };

    const ServingCase cases[] = {
        {"cold_reprefill_f16kv",        false, GGML_TYPE_F16,  GGML_TYPE_F16},
        {"prefix_kv_reuse_f16kv",        true,  GGML_TYPE_F16,  GGML_TYPE_F16},
        {"prefix_kv_reuse_k8v4",         true,  GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}
    };

    FILE* fp = std::fopen(out_csv, "w");
    if (!fp) return 3;
    std::setvbuf(fp, nullptr, _IOLBF, 0);
    std::fprintf(fp, "config,prefix_tokens,avg_query_tokens,exact_vs_cold_f16kv,ttft_median_ms,ttft_p95_ms,tpot_p50_ms,tpot_p95_ms,tpot_p99_ms,decode_median_tps,curr_rss_mib\n");

    std::vector<std::vector<llama_token>> stateless_outputs;

    for (const auto& sc : cases) {
        RuntimeConfig cfg;
        cfg.model_path = rot_q4_model_path;
        cfg.n_ctx = 4096;
        cfg.n_batch = 512;
        cfg.n_ubatch = 256;
        cfg.n_threads = 3;
        cfg.flash_attn = true;
        cfg.type_k = sc.k_type;
        cfg.type_v = sc.v_type;

        EdgeLLMRuntime rt(cfg);
        int32_t p_toks = 0;
        if (sc.reuse_prefix) {
            p_toks = rt.cache_system_prefix(shared_prefix);
        } else {
            p_toks = static_cast<int32_t>(rt.tokenize(shared_prefix, true).size());
        }

        std::vector<double> ttfts, tpot50s, tpot95s, tpot99s, tps_list;
        double total_q_toks = 0.0;
        size_t rss_kib = 0;
        int exact_matches = 0;

        for (size_t qi = 0; qi < user_queries.size(); ++qi) {
            const auto& q = user_queries[qi];
            // Both paths use identical prefix/suffix prefill batches. The cold
            // path rebuilds the prefix for each request and charges that work.
            double prefix_ms = 0.0;
            if (!sc.reuse_prefix) rt.cache_system_prefix(shared_prefix, &prefix_ms);
            total_q_toks += static_cast<double>(rt.tokenize(q, false).size());
            GenerationResult g = rt.generate(q, 32, true, SpecMode::DISABLED, 0);
            if (!sc.reuse_prefix) {
                stateless_outputs.push_back(g.tokens);
                ++exact_matches;
            } else if (qi < stateless_outputs.size() && g.tokens == stateless_outputs[qi]) {
                ++exact_matches;
            }
            ttfts.push_back(prefix_ms + g.ttft_ms);
            tpot50s.push_back(g.tpot_p50_ms);
            tpot95s.push_back(g.tpot_p95_ms);
            tpot99s.push_back(g.tpot_p99_ms);
            tps_list.push_back(g.decode_tps);
            rss_kib = std::max(rss_kib, g.curr_rss_kib);
        }

        std::vector<double> sorted_ttft = ttfts;
        std::sort(sorted_ttft.begin(), sorted_ttft.end());
        const double med_ttft = median_of(ttfts);
        const double p95_ttft = sorted_ttft.back();
        const double med_tpot50 = median_of(tpot50s);
        const double med_tpot95 = median_of(tpot95s);
        const double med_tpot99 = median_of(tpot99s);
        const double med_tps = median_of(tps_list);
        const double avg_q = total_q_toks / static_cast<double>(user_queries.size());
        const double rss_mib = static_cast<double>(rss_kib) / 1024.0;

        std::printf("  %-28s | prefix=%d q=%.1f | exact=%d/%zu | TTFT med=%7.1f ms (P95=%7.1f ms) | TPOT P50=%5.1f ms P99=%5.1f ms | %5.2f tok/s | RSS=%.1f MiB\n",
                    sc.label, p_toks, avg_q, exact_matches, user_queries.size(), med_ttft, p95_ttft, med_tpot50, med_tpot99, med_tps, rss_mib);
        std::fprintf(fp, "%s,%d,%.1f,%d/%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f\n",
                     sc.label, p_toks, avg_q, exact_matches, user_queries.size(),
                     med_ttft, p95_ttft, med_tpot50, med_tpot95, med_tpot99, med_tps, rss_mib);
    }
    std::fclose(fp);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <f16.gguf> <rot_q4_0.gguf> <output_dir>\n", argv[0]);
        return 1;
    }
    const std::string f16_path = argv[1];
    const std::string rot_q4_path = argv[2];
    const std::string out_dir = argv[3];

    if (int rc = run_prefix_serving_benchmark(rot_q4_path.c_str(), (out_dir + "/prefix_kv_service_sla.csv").c_str()); rc != 0) {
        return rc;
    }
    if (int rc = run_speculative_benchmark(f16_path.c_str(), (out_dir + "/adaptive_speculative_sla.csv").c_str()); rc != 0) {
        return rc;
    }
    return 0;
}
