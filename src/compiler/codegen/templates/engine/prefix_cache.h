#ifndef LLM_INNER_PREFIX_CACHE_H
#define LLM_INNER_PREFIX_CACHE_H

#include "engine_types.h"

void prefix_cache_init(EngineContext *ctx, int maxSlots);
void prefix_cache_free(EngineContext *ctx);
size_t prefix_cache_kv_bytes(const EngineContext *ctx);
int prefix_cache_find_best(const EngineContext *ctx, const uint32_t *promptIds, uint32_t promptLen);
void prefix_cache_restore(EngineContext *ctx, int slotIdx, float *outLastH);
void prefix_cache_save(
    EngineContext *ctx,
    const uint32_t *tokens,
    uint32_t len,
    int activeSlot,
    int activeMSlot,
    const float *lastH,
    int pinned
);
void prefix_cache_prewarm_efforts(EngineContext *ctx);

#endif /* LLM_INNER_PREFIX_CACHE_H */
