#include "edge_llm_runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace edge_llm {

namespace {
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double percentile_sorted(const std::vector<double>& sorted_vals, double p) {
    if (sorted_vals.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted_vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}
} // namespace

void NgramLookupIndex::clear() {
    for (int n = 2; n <= 4; ++n) table_[n].clear();
    corpus_.clear();
}

uint64_t NgramLookupIndex::hash_tokens(const llama_token* toks, int n) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i])) + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
    }
    return h;
}

void NgramLookupIndex::ingest(const std::vector<llama_token>& seq, size_t start_pos) {
    if (seq.size() <= start_pos) return;
    const size_t old_size = corpus_.size();
    corpus_.insert(corpus_.end(), seq.begin() + static_cast<ptrdiff_t>(start_pos), seq.end());
    for (int n = 2; n <= 4; ++n) {
        const size_t begin_end_idx = std::max<size_t>(static_cast<size_t>(n), old_size + 1);
        for (size_t end_idx = begin_end_idx; end_idx < corpus_.size(); ++end_idx) {
            // end_idx points to the first continuation token right after the n-gram
            const uint64_t h = hash_tokens(&corpus_[end_idx - n], n);
            table_[n][h] = static_cast<uint32_t>(end_idx);
        }
    }
}

int NgramLookupIndex::propose(const std::vector<llama_token>& history,
                              int max_draft,
                              int min_ngram,
                              std::vector<llama_token>& out_draft) const {
    out_draft.clear();
    if (max_draft <= 0 || corpus_.size() < 4) return 0;
    const int lo_n = std::max(2, std::min(4, min_ngram));
    for (int n = 4; n >= lo_n; --n) {
        if (static_cast<int>(history.size()) < n) continue;
        const llama_token* suffix = &history[history.size() - n];
        const uint64_t h = hash_tokens(suffix, n);
        auto it = table_[n].find(h);
        if (it == table_[n].end()) continue;
        const uint32_t cont_pos = it->second;
        if (cont_pos < static_cast<uint32_t>(n) || cont_pos >= corpus_.size()) continue;
        // Verify exact token match to eliminate hash collisions
        if (std::memcmp(&corpus_[cont_pos - n], suffix, sizeof(llama_token) * n) != 0) {
            continue;
        }
        const int avail = static_cast<int>(corpus_.size() - cont_pos);
        const int take = std::min(max_draft, avail);
        for (int k = 0; k < take; ++k) {
            out_draft.push_back(corpus_[cont_pos + k]);
        }
        return n;
    }
    return 0;
}

EdgeLLMRuntime::EdgeLLMRuntime(const RuntimeConfig& cfg) : cfg_(cfg) {
    if (cfg_.n_ctx <= 0 || cfg_.n_batch <= 0 || cfg_.n_ubatch <= 0 ||
        cfg_.n_ubatch > cfg_.n_batch || cfg_.n_threads <= 0) {
        throw std::invalid_argument("Invalid context, batch or thread configuration");
    }
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mparams);
    if (!model_) {
        throw std::runtime_error("Failed to load GGUF model: " + cfg_.model_path);
    }
    vocab_ = llama_model_get_vocab(model_);
    n_vocab_ = llama_vocab_n_tokens(vocab_);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(cfg_.n_ctx);
    cparams.n_batch = static_cast<uint32_t>(cfg_.n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(cfg_.n_ubatch);
    cparams.n_threads = cfg_.n_threads;
    cparams.n_threads_batch = cfg_.n_threads;
    cparams.type_k = cfg_.type_k;
    cparams.type_v = cfg_.type_v;
    cparams.flash_attn_type = cfg_.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = false;

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        llama_model_free(model_);
        throw std::runtime_error("Failed to initialize llama_context");
    }

    batch_ = llama_batch_init(cfg_.n_batch, 0, 1);
    batch_initialized_ = true;

    if (cfg_.warmup_on_init) {
        // Warm up one decode before measuring request latency.
        llama_token warm_tok = 1;
        eval_tokens_chunked(&warm_tok, 1, 0, 0);
        llama_memory_clear(llama_get_memory(ctx_), false);
    }
}

EdgeLLMRuntime::~EdgeLLMRuntime() {
    if (batch_initialized_) llama_batch_free(batch_);
    if (ctx_) llama_free(ctx_);
    if (model_) llama_model_free(model_);
}

size_t EdgeLLMRuntime::read_proc_status_kib(const char* key) {
    std::ifstream ifs("/proc/self/status");
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(ifs, line)) {
        if (line.compare(0, klen, key) == 0) {
            size_t val = 0;
            if (std::sscanf(line.c_str() + klen, "%zu", &val) == 1) {
                return val;
            }
        }
    }
    return 0;
}

std::vector<llama_token> EdgeLLMRuntime::tokenize(const std::string& text, bool add_special) const {
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> out(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()),
                               out.data(), cap, add_special, true);
    if (n < 0) {
        cap = -n;
        out.resize(static_cast<size_t>(cap));
        n = llama_tokenize(vocab_, text.c_str(), static_cast<int32_t>(text.size()),
                           out.data(), cap, add_special, true);
    }
    if (n < 0) throw std::runtime_error("Tokenization failed");
    out.resize(static_cast<size_t>(n));
    return out;
}

std::string EdgeLLMRuntime::detokenize(const std::vector<llama_token>& tokens) const {
    std::string result;
    char buf[256];
    for (llama_token id : tokens) {
        int32_t n = llama_token_to_piece(vocab_, id, buf, sizeof(buf), 0, false);
        if (n > 0) result.append(buf, static_cast<size_t>(n));
    }
    return result;
}

bool EdgeLLMRuntime::eval_tokens_chunked(const llama_token* toks, int32_t n_toks, int32_t start_pos, llama_seq_id seq_id) {
    int32_t offset = 0;
    while (offset < n_toks) {
        const int32_t chunk = std::min<int32_t>(cfg_.n_batch, n_toks - offset);
        batch_.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch_.token[i] = toks[offset + i];
            batch_.pos[i] = start_pos + offset + i;
            batch_.n_seq_id[i] = 1;
            batch_.seq_id[i][0] = seq_id;
            // Only request logits on the very last token of the full prefill sequence
            batch_.logits[i] = (offset + i == n_toks - 1) ? 1 : 0;
        }
        if (llama_decode(ctx_, batch_) != 0) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

llama_token EdgeLLMRuntime::greedy_argmax(int32_t batch_out_idx) const {
    const float* logits = llama_get_logits_ith(ctx_, batch_out_idx);
    if (!logits) throw std::runtime_error("Null logits returned from llama_get_logits_ith");
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab_; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return static_cast<llama_token>(best_id);
}

void EdgeLLMRuntime::clear_all_kv() {
    llama_memory_clear(llama_get_memory(ctx_), false);
    prefix_tokens_.clear();
    prefix_text_.clear();
    prefix_len_ = 0;
}

int32_t EdgeLLMRuntime::cache_system_prefix(const std::string& system_prefix_text, double* prefill_ms) {
    if (prefill_ms) *prefill_ms = 0.0;
    clear_all_kv();
    auto tokens = tokenize(system_prefix_text, true);
    if (tokens.empty()) {
        return 0;
    }
    if (tokens.size() >= llama_n_ctx_seq(ctx_)) {
        throw std::invalid_argument("System prefix leaves no context for a request");
    }
    const auto t0 = Clock::now();
    if (!eval_tokens_chunked(tokens.data(), static_cast<int32_t>(tokens.size()), 0, 0)) {
        clear_all_kv();
        throw std::runtime_error("Failed to prefill system prefix into KV slot 0");
    }
    if (prefill_ms) *prefill_ms = elapsed_ms(t0, Clock::now());
    prefix_text_ = system_prefix_text;
    prefix_tokens_ = std::move(tokens);
    prefix_len_ = static_cast<int32_t>(prefix_tokens_.size());
    return prefix_len_;
}

GenerationResult EdgeLLMRuntime::generate(const std::string& query_text,
                                          int32_t max_new_tokens,
                                          bool reuse_cached_prefix,
                                          SpecMode spec_mode,
                                          int32_t max_draft_len) {
    GenerationResult res;
    if (max_new_tokens <= 0) return res;

    llama_memory_t mem = llama_get_memory(ctx_);
    std::vector<llama_token> history;
    std::vector<llama_token> query_toks;
    int32_t n_past = 0;

    if (reuse_cached_prefix) {
        if (prefix_len_ == 0) {
            throw std::invalid_argument("No system prefix is cached");
        }
        // Tokenizing two strings separately can change the tokens at the join.
        // Check the actual token prefix before reusing its KV rows.
        history = tokenize(prefix_text_ + query_text, true);
        if (history.size() <= prefix_tokens_.size() ||
            !std::equal(prefix_tokens_.begin(), prefix_tokens_.end(), history.begin())) {
            throw std::invalid_argument("Request does not preserve the cached token boundary");
        }
        // Evict only the previous turn's suffix [prefix_len_, +inf), keeping [0, prefix_len_) pinned!
        if (!llama_memory_seq_rm(mem, 0, prefix_len_, -1)) {
            clear_all_kv();
            throw std::runtime_error("Failed to remove the previous request suffix");
        }
        query_toks.assign(history.begin() + prefix_len_, history.end());
        n_past = prefix_len_;
    } else {
        clear_all_kv();
        query_toks = tokenize(query_text, true);
        history = query_toks;
        n_past = 0;
    }

    if (query_toks.empty()) {
        throw std::runtime_error("Empty query tokens in generate()");
    }
    if (history.size() + static_cast<size_t>(max_new_tokens) > llama_n_ctx_seq(ctx_)) {
        throw std::invalid_argument("Prompt and output budget exceed context capacity");
    }
    max_draft_len = std::clamp(max_draft_len, 0, cfg_.n_batch - 1);

    NgramLookupIndex ngram_idx;
    if (spec_mode != SpecMode::DISABLED) {
        ngram_idx.ingest(history, 0);
    }

    // 1. Prefill -> First Token Sampling (TTFT)
    const auto t_req_start = Clock::now();
    if (!eval_tokens_chunked(query_toks.data(), static_cast<int32_t>(query_toks.size()), n_past, 0)) {
        throw std::runtime_error("Prefill llama_decode failed");
    }
    n_past += static_cast<int32_t>(query_toks.size());

    // In eval_tokens_chunked, only the final token of the prefill sequence requested logits -> index -1
    llama_token cur_tok = greedy_argmax(-1);

    const auto t_first_tok = Clock::now();
    res.ttft_ms = elapsed_ms(t_req_start, t_first_tok);
    res.tokens.push_back(cur_tok);
    history.push_back(cur_tok);
    if (spec_mode != SpecMode::DISABLED) {
        ngram_idx.ingest(history, history.size() - 1);
    }

    if (llama_vocab_is_eog(vocab_, cur_tok) || max_new_tokens == 1) {
        res.text = detokenize(res.tokens);
        res.peak_rss_kib = read_proc_status_kib("VmHWM:");
        res.curr_rss_kib = read_proc_status_kib("VmRSS:");
        return res;
    }

    // 2. Autoregressive / Speculative Decode Loop
    std::vector<double> step_tpot_ms;
    step_tpot_ms.reserve(static_cast<size_t>(max_new_tokens));

    // Adaptive speculative controller state
    double ema_accept_rate = 0.55;
    int zero_accept_streak = 0;
    int cooldown_steps = 0;
    std::vector<llama_token> draft;

    const auto t_dec_start = Clock::now();
    while (static_cast<int32_t>(res.tokens.size()) < max_new_tokens) {
        const auto t_step_start = Clock::now();
        const int32_t remaining = max_new_tokens - static_cast<int32_t>(res.tokens.size());

        int32_t allowed_draft = 0;
        int32_t min_ngram = 2;
        if (spec_mode == SpecMode::FIXED_LOOKUP) {
            allowed_draft = std::min<int32_t>(max_draft_len, remaining - 1);
            min_ngram = 2;
        } else if (spec_mode == SpecMode::ADAPTIVE_GATED) {
            if (cooldown_steps > 0) {
                --cooldown_steps;
                // While cooling down, only allow a tiny 2-token probe on high-confidence 4-gram exact hits
                allowed_draft = std::min<int32_t>(2, remaining - 1);
                min_ngram = 4;
            } else if (ema_accept_rate >= 0.50) {
                allowed_draft = std::min<int32_t>(max_draft_len, remaining - 1);
                min_ngram = 2;
            } else if (ema_accept_rate >= 0.25) {
                allowed_draft = std::min<int32_t>(4, remaining - 1);
                min_ngram = 3;
            } else {
                allowed_draft = 0;
            }
        }

        draft.clear();
        allowed_draft = std::min(allowed_draft, max_draft_len);
        if (allowed_draft > 0) {
            ngram_idx.propose(history, allowed_draft, min_ngram, draft);
        }

        // Pack [cur_tok, draft[0], draft[1], ...] into a single verification micro-batch
        const int32_t verify_len = 1 + static_cast<int32_t>(draft.size());
        batch_.n_tokens = verify_len;
        batch_.token[0] = cur_tok;
        batch_.pos[0] = n_past;
        batch_.n_seq_id[0] = 1;
        batch_.seq_id[0][0] = 0;
        batch_.logits[0] = 1;
        for (int32_t j = 0; j < static_cast<int32_t>(draft.size()); ++j) {
            batch_.token[1 + j] = draft[static_cast<size_t>(j)];
            batch_.pos[1 + j] = n_past + 1 + j;
            batch_.n_seq_id[1 + j] = 1;
            batch_.seq_id[1 + j][0] = 0;
            batch_.logits[1 + j] = 1;
        }

        res.drafted_tokens += static_cast<int32_t>(draft.size());
        ++res.forward_steps;

        if (llama_decode(ctx_, batch_) != 0) {
            throw std::runtime_error("Decode verification step failed");
        }

        // Verify greedy predictions sequentially
        int32_t accepted_this_step = 0;
        int32_t emitted_this_step = 0;
        bool hit_eos = false;
        llama_token next_cur = cur_tok;

        for (int32_t j = 0; j < verify_len; ++j) {
            const llama_token pred = greedy_argmax(j);
            res.tokens.push_back(pred);
            history.push_back(pred);
            ++emitted_this_step;
            next_cur = pred;

            if (llama_vocab_is_eog(vocab_, pred)) {
                hit_eos = true;
                // Advance n_past by the prefix consumed up to position j (inclusive)
                n_past += (j + 1);
                break;
            }
            if (static_cast<int32_t>(res.tokens.size()) >= max_new_tokens) {
                n_past += (j + 1);
                break;
            }
            if (j < static_cast<int32_t>(draft.size()) && pred == draft[static_cast<size_t>(j)]) {
                ++accepted_this_step;
                continue;
            } else {
                // Mismatch at draft[j] (or j == draft.size()): accept pred as bonus token and stop
                n_past += (j + 1);
                break;
            }
        }

        // Roll back any unaccepted trailing draft KV entries beyond n_past
        if (verify_len > emitted_this_step &&
            !llama_memory_seq_rm(mem, 0, n_past, -1)) {
            clear_all_kv();
            throw std::runtime_error("Failed to roll back unaccepted draft tokens");
        }

        res.accepted_tokens += accepted_this_step;
        if (spec_mode != SpecMode::DISABLED) {
            ngram_idx.ingest(history, history.size() - static_cast<size_t>(emitted_this_step));
        }

        // Update Adaptive Controller
        if (spec_mode == SpecMode::ADAPTIVE_GATED && !draft.empty()) {
            const double step_rate = static_cast<double>(accepted_this_step) / static_cast<double>(draft.size());
            ema_accept_rate = 0.65 * ema_accept_rate + 0.35 * step_rate;
            if (accepted_this_step == 0) {
                ++zero_accept_streak;
                if (zero_accept_streak >= 2) {
                    cooldown_steps = 6; // Back off to zero-overhead single-token GEMV for 6 steps
                    zero_accept_streak = 0;
                }
            } else {
                zero_accept_streak = 0;
                cooldown_steps = 0;
            }
        }

        const auto t_step_end = Clock::now();
        const double per_tok_ms = elapsed_ms(t_step_start, t_step_end) / static_cast<double>(emitted_this_step);
        for (int32_t e = 0; e < emitted_this_step; ++e) {
            step_tpot_ms.push_back(per_tok_ms);
        }

        cur_tok = next_cur;
        if (hit_eos) break;
    }

    const auto t_dec_end = Clock::now();
    res.decode_total_ms = elapsed_ms(t_dec_start, t_dec_end);
    const size_t dec_toks = res.tokens.size() > 1 ? (res.tokens.size() - 1) : 0;
    if (dec_toks > 0 && res.decode_total_ms > 0.0) {
        res.decode_tps = (static_cast<double>(dec_toks) * 1000.0) / res.decode_total_ms;
    }
    if (!step_tpot_ms.empty()) {
        const double sum = std::accumulate(step_tpot_ms.begin(), step_tpot_ms.end(), 0.0);
        res.tpot_mean_ms = sum / static_cast<double>(step_tpot_ms.size());
        std::sort(step_tpot_ms.begin(), step_tpot_ms.end());
        res.tpot_p50_ms = percentile_sorted(step_tpot_ms, 0.50);
        res.tpot_p95_ms = percentile_sorted(step_tpot_ms, 0.95);
        res.tpot_p99_ms = percentile_sorted(step_tpot_ms, 0.99);
    }

    res.text = detokenize(res.tokens);
    res.peak_rss_kib = read_proc_status_kib("VmHWM:");
    res.curr_rss_kib = read_proc_status_kib("VmRSS:");
    return res;
}

} // namespace edge_llm
