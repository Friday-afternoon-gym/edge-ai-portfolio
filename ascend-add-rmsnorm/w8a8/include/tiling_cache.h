#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AscendCubePlan {
    void*    device_tiling_ptr; // Borrowed device buffer, valid until cache clear.
    size_t   tiling_bytes;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t used_cores;
    int      is_fp16;
    int      cache_hit;
} AscendCubePlan;

// Online plans cached for the active device in this process. Keep the same
// device/context for acquire and clear. Synchronize all consumers before clear.
int ascend_tiling_cache_acquire(int is_fp16, uint32_t M, uint32_t N, uint32_t K, AscendCubePlan* out_plan);
void ascend_tiling_cache_stats(size_t* out_entries, size_t* out_hits, size_t* out_misses);
void ascend_tiling_cache_clear(void);

#ifdef __cplusplus
}
#endif
