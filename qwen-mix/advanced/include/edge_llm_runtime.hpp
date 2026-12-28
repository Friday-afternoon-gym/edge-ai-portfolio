#pragma once
#include "llama.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace edge_llm {

enum class SpecMode {
    DISABLED = 0,
    FIXED_LOOKUP = 1,   // Naive fixed draft window (e.g. n_draft = 8 on any 2..4-gram match)
    ADAPTIVE_GATED = 2  // EMA acceptance-rate gated N-gram speculative controller
};

struct RuntimeConfig {
    std::string model_path;
    int32_t n_ctx = 4096;
    int32_t n_batch = 512;
    int32_t n_ubatch = 256;
    int32_t n_threads = 3;
    bool flash_attn = true;
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;
    bool warmup_on_init = true;
};

struct GenerationResult {
    std::vector<llama_token> tokens;
    std::string text;
    double ttft_ms = 0.0;
    double decode_total_ms = 0.0;
    double tpot_mean_ms = 0.0;
    double tpot_p50_ms = 0.0;
    double tpot_p95_ms = 0.0;
    double tpot_p99_ms = 0.0;
    double decode_tps = 0.0;
    int32_t drafted_tokens = 0;
    int32_t accepted_tokens = 0;
    int32_t forward_steps = 0;
    size_t peak_rss_kib = 0;
    size_t curr_rss_kib = 0;
};

// Rolling 2/3/4-gram context lookup table
class NgramLookupIndex {
public:
    void clear();
    void ingest(const std::vector<llama_token>& seq, size_t start_pos = 0);
    // Returns up to max_draft tokens following the longest matching suffix (min_ngram..4)
    int propose(const std::vector<llama_token>& history,
                int max_draft,
                int min_ngram,
                std::vector<llama_token>& out_draft) const;

private:
    static uint64_t hash_tokens(const llama_token* toks, int n);
    // Maps (ngram_len, hash) -> latest end index in corpus_
    std::unordered_map<uint64_t, uint32_t> table_[5]; // indices 2, 3, 4
    std::vector<llama_token> corpus_;
};

class EdgeLLMRuntime {
public:
    explicit EdgeLLMRuntime(const RuntimeConfig& cfg);
    ~EdgeLLMRuntime();

    EdgeLLMRuntime(const EdgeLLMRuntime&) = delete;
    EdgeLLMRuntime& operator=(const EdgeLLMRuntime&) = delete;

    std::vector<llama_token> tokenize(const std::string& text, bool add_special) const;
    std::string detokenize(const std::vector<llama_token>& tokens) const;

    // Pre-computes and pins a shared system/RAG prefix in sequence 0: [0, prefix_len_)
    int32_t cache_system_prefix(const std::string& system_prefix_text, double* prefill_ms = nullptr);
    void clear_all_kv();
    int32_t cached_prefix_tokens() const { return prefix_len_; }

    // Runs greedy generation (either full stateless prompt or suffix query reusing pinned prefix)
    GenerationResult generate(const std::string& query_text,
                              int32_t max_new_tokens,
                              bool reuse_cached_prefix,
                              SpecMode spec_mode = SpecMode::DISABLED,
                              int32_t max_draft_len = 8);

    static size_t read_proc_status_kib(const char* key);

private:
    llama_token greedy_argmax(int32_t batch_out_idx) const;
    bool eval_tokens_chunked(const llama_token* toks, int32_t n_toks, int32_t start_pos, llama_seq_id seq_id);

    RuntimeConfig cfg_;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    int32_t n_vocab_ = 0;
    llama_batch batch_{};
    bool batch_initialized_ = false;

    std::vector<llama_token> prefix_tokens_;
    std::string prefix_text_;
    int32_t prefix_len_ = 0;
};

} // namespace edge_llm
