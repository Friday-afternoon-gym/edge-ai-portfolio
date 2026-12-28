#include "tiling_cache.h"
#include "acl/acl.h"
#include "tiling/matrix/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

struct PlanKey {
    int is_fp16;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    bool operator==(const PlanKey& o) const {
        return is_fp16 == o.is_fp16 && M == o.M && N == o.N && K == o.K;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        size_t h = static_cast<size_t>(k.is_fp16) * 2654435761ULL;
        h ^= static_cast<size_t>(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedEntry {
    void* device_ptr = nullptr;
    size_t bytes = 0;
    uint32_t used_cores = 1;
};

std::mutex g_mtx;
std::unordered_map<PlanKey, CachedEntry, PlanKeyHash> g_cache;
size_t g_hits = 0;
size_t g_misses = 0;

} // namespace

extern "C" int ascend_tiling_cache_acquire(int is_fp16, uint32_t M, uint32_t N, uint32_t K, AscendCubePlan* out_plan) {
    if (!out_plan) return -1;
    std::lock_guard<std::mutex> lk(g_mtx);

    const PlanKey key{is_fp16 ? 1 : 0, M, N, K};
    auto it = g_cache.find(key);
    if (it != g_cache.end()) {
        ++g_hits;
        out_plan->device_tiling_ptr = it->second.device_ptr;
        out_plan->tiling_bytes = it->second.bytes;
        out_plan->M = M;
        out_plan->N = N;
        out_plan->K = K;
        out_plan->used_cores = it->second.used_cores;
        out_plan->is_fp16 = key.is_fp16;
        out_plan->cache_hit = 1;
        return 0;
    }

    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!platform) {
        std::fprintf(stderr, "[TilingCache] PlatformAscendCManager::GetInstance() returned null\n");
        return -2;
    }

    matmul_tiling::MatmulApiTiling setup(*platform);
    using Pos   = matmul_tiling::TPosition;
    using Fmt   = matmul_tiling::CubeFormat;
    using Dtype = matmul_tiling::DataType;

    if (is_fp16) {
        setup.SetAType(Pos::GM, Fmt::ND, Dtype::DT_FLOAT16);
        setup.SetBType(Pos::GM, Fmt::ND, Dtype::DT_FLOAT16);
        setup.SetCType(Pos::GM, Fmt::ND, Dtype::DT_FLOAT16);
    } else {
        setup.SetAType(Pos::GM, Fmt::ND, Dtype::DT_INT8);
        setup.SetBType(Pos::GM, Fmt::ND, Dtype::DT_INT8);
        setup.SetCType(Pos::GM, Fmt::ND, Dtype::DT_INT32);
    }
    setup.SetShape(static_cast<int64_t>(M), static_cast<int64_t>(N), static_cast<int64_t>(K));
    setup.SetOrgShape(static_cast<int64_t>(M), static_cast<int64_t>(N), static_cast<int64_t>(K));
    setup.SetBias(false);
    setup.SetBufferSpace(-1, -1, -1);

    optiling::TCubeTiling spec;
    const auto status = setup.GetTiling(spec);
    if (status < 0) {
        std::fprintf(stderr, "[TilingCache] GetTiling failed (fp16=%d M=%u N=%u K=%u): %lld\n",
                     is_fp16, M, N, K, static_cast<long long>(status));
        return -3;
    }

    const size_t tbytes = spec.GetDataSize();
    std::vector<uint8_t> host_buf(tbytes, 0);
    spec.SaveToBuffer(host_buf.data(), host_buf.size());

    void* dev_ptr = nullptr;
    const size_t aligned = ((tbytes + 63) / 64) * 64;
    if (aclrtMalloc(&dev_ptr, aligned, ACL_MEM_MALLOC_HUGE_FIRST) != 0 || !dev_ptr) {
        return -4;
    }
    if (aclrtMemcpy(dev_ptr, tbytes, host_buf.data(), tbytes, ACL_MEMCPY_HOST_TO_DEVICE) != 0) {
        aclrtFree(dev_ptr);
        return -5;
    }

    CachedEntry entry;
    entry.device_ptr = dev_ptr;
    entry.bytes = tbytes;
    entry.used_cores = static_cast<uint32_t>(spec.get_usedCoreNum());
    g_cache.emplace(key, entry);
    ++g_misses;

    out_plan->device_tiling_ptr = entry.device_ptr;
    out_plan->tiling_bytes = entry.bytes;
    out_plan->M = M;
    out_plan->N = N;
    out_plan->K = K;
    out_plan->used_cores = entry.used_cores;
    out_plan->is_fp16 = key.is_fp16;
    out_plan->cache_hit = 0;
    return 0;
}

extern "C" void ascend_tiling_cache_stats(size_t* out_entries, size_t* out_hits, size_t* out_misses) {
    std::lock_guard<std::mutex> lk(g_mtx);
    if (out_entries) *out_entries = g_cache.size();
    if (out_hits) *out_hits = g_hits;
    if (out_misses) *out_misses = g_misses;
}

extern "C" void ascend_tiling_cache_clear(void) {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (auto& kv : g_cache) {
        if (kv.second.device_ptr) {
            aclrtFree(kv.second.device_ptr);
        }
    }
    g_cache.clear();
    g_hits = 0;
    g_misses = 0;
}
