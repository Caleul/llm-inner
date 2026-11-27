#include "engine.h"
#include <stdlib.h>
#include <string.h>

void prefix_cache_init(EngineState *st, int maxSlots) {
    memset(&st->prefixCache, 0, sizeof(st->prefixCache));
    if (maxSlots <= 0) return;
    st->prefixCache.slots = (PrefixSnapshot *)calloc((size_t)maxSlots, sizeof(PrefixSnapshot));
    if (st->prefixCache.slots) st->prefixCache.maxSlots = maxSlots;
}

void prefix_cache_free(EngineState *st) {
    if (!st->prefixCache.slots) return;
    for (int i = 0; i < st->prefixCache.maxSlots; i++) {
        if (st->ops && st->ops->release_prefix) st->ops->release_prefix(st, i);
        free(st->prefixCache.slots[i].tokens);
    }
    free(st->prefixCache.slots);
    memset(&st->prefixCache, 0, sizeof(st->prefixCache));
}

int prefix_cache_find_best(const EngineState *st, const uint32_t *promptIds, uint32_t promptLen) {
    const PrefixCache *pc = &st->prefixCache;
    if (!pc->slots || pc->maxSlots <= 0 || promptLen <= 1u) return -1;
    int bestIdx = -1;
    uint32_t bestLen = 0u;
    for (int i = 0; i < pc->maxSlots; i++) {
        const PrefixSnapshot *s = &pc->slots[i];
        if (s->len == 0u || s->len >= promptLen || s->len <= bestLen) continue;
        if (memcmp(promptIds, s->tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
            bestLen = s->len;
            bestIdx = i;
        }
    }
    return bestIdx;
}

size_t prefix_cache_estimate_slot_bytes_ex(uint32_t maxCtx, int deltaHalf, int kvInt8) {
    size_t delta = 0u;
#if HAS_DELTANET
    delta = (size_t)NUM_DELTANET_LAYERS *
            ((size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4u + (size_t)DELTA_QKV * DELTA_CONV * 4u);
    if (deltaHalf) delta /= 2u;
#endif
    size_t kv = (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * maxCtx * ATTN_HD * sizeof(uint16_t) * 2u;
    if (kvInt8) kv /= 2u;
#if HAS_MTP
    size_t mtp = (size_t)ATTN_KVH * maxCtx * ATTN_HD * sizeof(uint16_t) * 2u;
#else
    size_t mtp = 0u;
#endif
    return delta + kv + mtp;
}

size_t prefix_cache_estimate_slot_bytes(uint32_t maxCtx) {
    return prefix_cache_estimate_slot_bytes_ex(maxCtx, 0, 0);
}

void prefix_cache_restore(EngineState *st, int slotIdx, float *outLastH) {
    if (slotIdx < 0 || slotIdx >= st->prefixCache.maxSlots) return;
    PrefixSnapshot *s = &st->prefixCache.slots[slotIdx];
    if (s->len == 0u || s->len > st->cfg.maxCtx) return;
    if (!st->ops->restore_prefix || st->ops->restore_prefix(st, slotIdx, outLastH) != 0) {
        fprintf(stderr, "WARN: prefix restore failed for slot %d\n", slotIdx);
        s->len = 0u;
        return;
    }
    s->lruTick = ++st->prefixCache.tick;
}

static int core_should_resize(uint32_t curCap, uint32_t needed) {
    if (curCap < needed) return 1;
    return curCap > needed + 64u && curCap > needed + (needed >> 2);
}

static int core_pick_slot(EngineState *st, const uint32_t *tokens, uint32_t len, int pinned) {
    PrefixCache *pc = &st->prefixCache;
    for (int i = 0; i < pc->maxSlots; i++) {
        PrefixSnapshot *s = &pc->slots[i];
        if (s->len == len && s->tokens &&
            memcmp(s->tokens, tokens, (size_t)len * sizeof(uint32_t)) == 0) {
            if (pinned) s->pinned = 1;
            s->lruTick = ++pc->tick;
            return -2;
        }
    }
    for (int i = 0; i < pc->maxSlots; i++) {
        if (pc->slots[i].len == 0u) return i;
    }
    int victim = -1;
    uint64_t bestTick = UINT64_MAX;
    for (int i = 0; i < pc->maxSlots; i++) {
        PrefixSnapshot *s = &pc->slots[i];
        if (s->pinned && !pinned) continue;
        if (s->lruTick < bestTick) {
            bestTick = s->lruTick;
            victim = i;
        }
    }
    if (victim < 0) {
        /* Every slot is pinned: evict the least-recently-used one instead of dropping the
         * new snapshot (the pinned flag is a hint, not a hard reservation). */
        for (int i = 0; i < pc->maxSlots; i++) {
            PrefixSnapshot *s = &pc->slots[i];
            if (s->lruTick < bestTick) {
                bestTick = s->lruTick;
                victim = i;
            }
        }
    }
    if (victim >= 0) pc->evictions++;
    return victim;
}

void prefix_cache_save(EngineState *st, const uint32_t *tokens, uint32_t len, int activeSlot,
                       int activeMSlot, const float *lastH, int pinned) {
    PrefixCache *pc = &st->prefixCache;
    if (!pc->slots || pc->maxSlots <= 0 || len == 0u || len > st->cfg.maxCtx || !tokens ||
        !lastH) {
        return;
    }
    int idx = core_pick_slot(st, tokens, len, pinned);
    if (idx < 0) {
        if (idx == -2) pc->skippedFull++;
        return;
    }
    PrefixSnapshot *s = &pc->slots[idx];
    int wasEmpty = (s->len == 0u);
    if (!s->tokens || core_should_resize(s->tokCap, len)) {
        free(s->tokens);
        s->tokens = (uint32_t *)malloc((size_t)len * sizeof(uint32_t));
        s->tokCap = s->tokens ? len : 0u;
        if (!s->tokens) {
            s->len = 0u;
            return;
        }
    }
    if (!st->ops->save_prefix ||
        st->ops->save_prefix(st, idx, len, activeSlot, activeMSlot, lastH, pinned) != 0) {
        fprintf(stderr, "WARN: prefix save failed for slot %d\n", idx);
        s->len = 0u;
        s->pinned = 0;
        return;
    }
    memcpy(s->tokens, tokens, (size_t)len * sizeof(uint32_t));
    s->len = len;
    s->pinned = pinned;
    s->lruTick = ++pc->tick;
    pc->saves++;
    if (wasEmpty) pc->count++;
}
