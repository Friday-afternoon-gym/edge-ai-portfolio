#include "edge_llm_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

using namespace edge_llm;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Fn>
void expect_rejected(Fn run, const char* message) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        RuntimeConfig cfg;
        cfg.model_path = argv[1];
        cfg.n_ctx = 256;
        cfg.n_batch = 16;
        cfg.n_ubatch = 16;
        cfg.flash_attn = false;
        EdgeLLMRuntime runtime(cfg);
        const std::string prefix = "<|im_start|>system\nAnswer briefly.<|im_end|>\n";
        const std::string query = "<|im_start|>user\nWhat is two plus two?<|im_end|>\n<|im_start|>assistant\n";

        const int prefix_size = runtime.cache_system_prefix(prefix);
        require(prefix_size > 0, "Cache should contain prefix tokens");
        const auto baseline = runtime.generate(query, 8, true);
        for (int i = 0; i < 2; ++i) {
            require(runtime.generate(query, 8, true).tokens == baseline.tokens,
                    "Cached and stateless token IDs differ");
        }
        expect_rejected([&] { runtime.generate(query, 2048, true); }, "Accepted excessive context budget");
        runtime.generate(prefix + query, 2, false);
        require(runtime.cached_prefix_tokens() == 0, "Stateless generation left stale cache metadata");
        expect_rejected([&] { runtime.generate(query, 2, true); }, "Accepted stale prefix");

        const std::string fragment = " H";
        const std::string suffix = "ello";
        const auto start = runtime.tokenize(fragment, true);
        const auto whole = runtime.tokenize(fragment + suffix, true);
        require(whole.size() < start.size() || !std::equal(start.begin(), start.end(), whole.begin()),
                "The tokenizer fixture needs a prefix boundary merge");
        runtime.cache_system_prefix(fragment);
        expect_rejected([&] { runtime.generate(suffix, 2, true); }, "Accepted mismatched token boundary");
        std::puts("PASS prefix reuse, context bound, stale prefix and token boundary");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
