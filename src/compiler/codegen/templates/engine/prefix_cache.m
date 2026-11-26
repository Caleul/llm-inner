#include "prefix_cache.h"
#include "forward_pass.h"
#include "metal_runtime.h"
#include "utils.h"
#include <dispatch/dispatch.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void prefix_snapshot_release_kv(PrefixSnapshot *snap) {
    free(snap->kCache);
    free(snap->vCache);
    snap->kCache = NULL;
    snap->vCache = NULL;
    snap->kvCapLen = 0u;
}

static void prefix_snapshot_release_mtp(PrefixSnapshot *snap) {
    free(snap->mtpK);
    free(snap->mtpV);
    snap->mtpK = NULL;
    snap->mtpV = NULL;
    snap->mtpKvCapLen = 0u;
    snap->mtpLen = 0u;
}

static void prefix_snapshot_free(PrefixSnapshot *snap) {
    if (!snap) return;
    free(snap->tokens);
    free(snap->deltaM);
    free(snap->deltaC);
    prefix_snapshot_release_kv(snap);
    prefix_snapshot_release_mtp(snap);
    memset(snap, 0, sizeof(*snap));
}

void prefix_cache_init(EngineContext *ctx, int maxSlots) {
    memset(&ctx->prefixCache, 0, sizeof(ctx->prefixCache));
    if (maxSlots <= 0) return;
    ctx->prefixCache.slots = (PrefixSnapshot *)calloc((size_t)maxSlots, sizeof(PrefixSnapshot));
    if (ctx->prefixCache.slots) {
        ctx->prefixCache.maxSlots = maxSlots;
    }
}

void prefix_cache_free(EngineContext *ctx) {
    if (!ctx->prefixCache.slots) return;
    for (int i = 0; i < ctx->prefixCache.maxSlots; i++) {
        prefix_snapshot_free(&ctx->prefixCache.slots[i]);
    }
    free(ctx->prefixCache.slots);
    memset(&ctx->prefixCache, 0, sizeof(ctx->prefixCache));
}

size_t prefix_cache_kv_bytes(const EngineContext *ctx) {
    if (!ctx->prefixCache.slots || ctx->prefixCache.maxSlots <= 0) return 0u;
    size_t total = 0u;
    for (int i = 0; i < ctx->prefixCache.maxSlots; i++) {
        const PrefixSnapshot *s = &ctx->prefixCache.slots[i];
        if (NUM_FULL_ATTN_LAYERS > 0 && s->kvCapLen > 0u) {
            total += (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * (size_t)s->kvCapLen * ATTN_HD * sizeof(__fp16) * 2u;
        }
#if HAS_MTP
        if (s->mtpKvCapLen > 0u) {
            total += (size_t)ATTN_KVH * (size_t)s->mtpKvCapLen * ATTN_HD * sizeof(__fp16) * 2u;
        }
#endif
    }
    return total;
}

int prefix_cache_find_best(const EngineContext *ctx, const uint32_t *promptIds, uint32_t promptLen) {
    if (!ctx->prefixCache.slots || ctx->prefixCache.maxSlots <= 0 || promptLen <= 1u) return -1;
    int bestIdx = -1;
    uint32_t bestLen = 0u;
    for (int i = 0; i < ctx->prefixCache.maxSlots; i++) {
        const PrefixSnapshot *s = &ctx->prefixCache.slots[i];
        if (s->len == 0u || s->len >= promptLen || s->len <= bestLen) continue;
        if (memcmp(promptIds, s->tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
            bestLen = s->len;
            bestIdx = i;
        }
    }
    return bestIdx;
}

void prefix_cache_restore(EngineContext *ctx, int slotIdx, float *outLastH) {
    if (slotIdx < 0 || slotIdx >= ctx->prefixCache.maxSlots) return;
    PrefixSnapshot *s = &ctx->prefixCache.slots[slotIdx];
    uint32_t len = s->len;
    uint32_t maxCtx = ctx->cfg.maxCtx;
    if (len == 0u || len > maxCtx) return;

    s->lruTick = ++ctx->prefixCache.tick;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    size_t nDelta = 0u;
#if HAS_DELTANET
    size_t mBytes = ctx->deltaMSlotBytes;
    size_t cBytes = ctx->deltaCSlotBytes;
    const uint8_t *srcMBase = s->deltaM;
    const uint8_t *srcCBase = s->deltaC;
    if (srcMBase && srcCBase) {
        nDelta = (size_t)NUM_DELTANET_LAYERS;
    }
#endif

    size_t nAttn = 0u;
    uint32_t kvCapLen = s->kvCapLen;
    size_t copyBytes = (size_t)len * ATTN_HD * sizeof(__fp16);
    const __fp16 *srcKBase = s->kCache;
    const __fp16 *srcVBase = s->vCache;
    if (NUM_FULL_ATTN_LAYERS > 0 && srcKBase && srcVBase && kvCapLen >= len) {
        nAttn = (size_t)NUM_FULL_ATTN_LAYERS;
    }

    size_t nMtp = 0u;
#if HAS_MTP
    uint32_t mOff = ctx->mtp.ropeOffset;
    uint32_t mLen = (ctx->cfg.mode > 0 && mOff < maxCtx) ? s->mtpLen : 0u;
    if (mLen > 0u && mLen > maxCtx - mOff) mLen = maxCtx - mOff;
    uint32_t mtpKvCapLen = s->mtpKvCapLen;
    size_t mCopyBytes = (size_t)mLen * ATTN_HD * sizeof(__fp16);
    const __fp16 *srcMtpK = s->mtpK;
    const __fp16 *srcMtpV = s->mtpV;
    if (mLen > 0u && srcMtpK && srcMtpV && mtpKvCapLen >= mLen) {
        nMtp = 1u;
    }
#endif

    size_t totalTasks = nDelta + nAttn + nMtp;
    if (totalTasks > 0u) {
        dispatch_apply(totalTasks, q, ^(size_t taskIdx) {
#if HAS_DELTANET
            if (taskIdx < nDelta) {
                size_t di = taskIdx;
                memcpy([ctx->bufDeltaM[di] contents], srcMBase + di * mBytes, mBytes);
                memcpy([ctx->bufDeltaC[di] contents], srcCBase + di * cBytes, cBytes);
                return;
            }
#endif
            size_t rem = taskIdx - nDelta;
            if (rem < nAttn) {
                size_t ai = rem;
                __fp16 *dstK = (__fp16 *)[ctx->bufKCache[ai] contents];
                __fp16 *dstV = (__fp16 *)[ctx->bufVCache[ai] contents];
                for (int kh = 0; kh < ATTN_KVH; kh++) {
                    size_t gpuOff = (size_t)kh * maxCtx * ATTN_HD;
                    size_t snapOff = ((ai * (size_t)ATTN_KVH) + (size_t)kh) * (size_t)kvCapLen * ATTN_HD;
                    memcpy(dstK + gpuOff, srcKBase + snapOff, copyBytes);
                    memcpy(dstV + gpuOff, srcVBase + snapOff, copyBytes);
                }
                return;
            }
#if HAS_MTP
            if (nMtp > 0u) {
                __fp16 *dstMK = (__fp16 *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
                __fp16 *dstMV = (__fp16 *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
                for (int kh = 0; kh < ATTN_KVH; kh++) {
                    size_t gpuOff = ((size_t)kh * maxCtx + (size_t)mOff) * ATTN_HD;
                    size_t snapOff = (size_t)kh * (size_t)mtpKvCapLen * ATTN_HD;
                    memcpy(dstMK + gpuOff, srcMtpK + snapOff, mCopyBytes);
                    memcpy(dstMV + gpuOff, srcMtpV + snapOff, mCopyBytes);
                }
            }
#endif
        });
    }

    if (outLastH) {
        memcpy(outLastH, s->lastH, HIDDEN * sizeof(float));
    }
}

static int prefix_cache_pick_target(EngineContext *ctx, const uint32_t *tokens, uint32_t len, int pinned) {
    /* Reuse existing exact match if already stored */
    for (int i = 0; i < ctx->prefixCache.maxSlots; i++) {
        PrefixSnapshot *s = &ctx->prefixCache.slots[i];
        if (s->len == len && s->tokens && memcmp(s->tokens, tokens, (size_t)len * sizeof(uint32_t)) == 0) {
            if (pinned) s->pinned = 1;
            s->lruTick = ++ctx->prefixCache.tick;
            return -2; /* already cached */
        }
    }
    /* Prefer empty slot */
    for (int i = 0; i < ctx->prefixCache.maxSlots; i++) {
        if (ctx->prefixCache.slots[i].len == 0u) return i;
    }
    /* Evict oldest unpinned LRU slot */
    int victim = -1;
    uint64_t bestTick = UINT64_MAX;
    for (int i = 0; i < ctx->prefixCache.maxSlots; i++) {
        PrefixSnapshot *s = &ctx->prefixCache.slots[i];
        if (s->pinned && !pinned) continue;
        if (s->lruTick < bestTick) {
            bestTick = s->lruTick;
            victim = i;
        }
    }
    return victim;
}

static int should_resize_cap(uint32_t curCap, uint32_t needed) {
    if (curCap < needed) return 1;
    /* Reclaim idle RAM when an evicted slot had significantly larger capacity */
    if (curCap > needed + 64u && curCap > needed + (needed >> 2)) return 1;
    return 0;
}

static int prefix_snapshot_prepare_buffers(
    EngineContext *ctx,
    PrefixSnapshot *s,
    uint32_t len,
    uint32_t mLen
) {
#if HAS_DELTANET
    if (!s->deltaM) {
        s->deltaM = (uint8_t *)malloc((size_t)NUM_DELTANET_LAYERS * ctx->deltaMSlotBytes);
        if (!s->deltaM) return -1;
    }
    if (!s->deltaC) {
        s->deltaC = (uint8_t *)malloc((size_t)NUM_DELTANET_LAYERS * ctx->deltaCSlotBytes);
        if (!s->deltaC) return -1;
    }
#endif

    if (!s->tokens || should_resize_cap(s->tokCap, len)) {
        free(s->tokens);
        s->tokens = (uint32_t *)malloc((size_t)len * sizeof(uint32_t));
        if (!s->tokens) {
            s->tokCap = 0u;
            return -1;
        }
        s->tokCap = len;
    }

    if (NUM_FULL_ATTN_LAYERS > 0) {
        if (!s->kCache || !s->vCache || should_resize_cap(s->kvCapLen, len)) {
            prefix_snapshot_release_kv(s);
            size_t kvBytes = (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * (size_t)len * ATTN_HD * sizeof(__fp16);
            s->kCache = (__fp16 *)malloc(kvBytes);
            s->vCache = (__fp16 *)malloc(kvBytes);
            if (!s->kCache || !s->vCache) {
                prefix_snapshot_release_kv(s);
                return -1;
            }
            s->kvCapLen = len;
        }
    }

#if HAS_MTP
    if (mLen == 0u) {
        prefix_snapshot_release_mtp(s);
    } else if (!s->mtpK || !s->mtpV || should_resize_cap(s->mtpKvCapLen, mLen)) {
        prefix_snapshot_release_mtp(s);
        size_t mkvBytes = (size_t)ATTN_KVH * (size_t)mLen * ATTN_HD * sizeof(__fp16);
        s->mtpK = (__fp16 *)malloc(mkvBytes);
        s->mtpV = (__fp16 *)malloc(mkvBytes);
        if (!s->mtpK || !s->mtpV) {
            prefix_snapshot_release_mtp(s);
            return -1;
        }
        s->mtpKvCapLen = mLen;
    }
#else
    (void)mLen;
#endif
    return 0;
}

void prefix_cache_save(
    EngineContext *ctx,
    const uint32_t *tokens,
    uint32_t len,
    int activeSlot,
    int activeMSlot,
    const float *lastH,
    int pinned
) {
    uint32_t maxCtx = ctx->cfg.maxCtx;
    if (!ctx->prefixCache.slots || ctx->prefixCache.maxSlots <= 0 ||
        len == 0u || len > maxCtx || !tokens || !lastH) {
        return;
    }
    int idx = prefix_cache_pick_target(ctx, tokens, len, pinned);
    if (idx < 0) return;

    uint32_t mLen = 0u;
#if HAS_MTP
    uint32_t mOff = ctx->mtp.ropeOffset;
    if (ctx->cfg.mode > 0 && len > 1u && mOff < maxCtx) {
        mLen = len - 1u;
        if (mLen > maxCtx - mOff) mLen = maxCtx - mOff;
    }
#endif

    PrefixSnapshot *s = &ctx->prefixCache.slots[idx];
    int wasEmpty = (s->len == 0u);
    if (prefix_snapshot_prepare_buffers(ctx, s, len, mLen) != 0) {
        s->len = 0u;
        s->mtpLen = 0u;
        s->pinned = 0;
        if (!wasEmpty && ctx->prefixCache.count > 0) ctx->prefixCache.count--;
        return;
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    size_t nDelta = 0u;
#if HAS_DELTANET
    size_t mBytes = ctx->deltaMSlotBytes;
    size_t cBytes = ctx->deltaCSlotBytes;
    uint8_t *dstMBase = s->deltaM;
    uint8_t *dstCBase = s->deltaC;
    size_t srcMOff = (size_t)activeMSlot * mBytes;
    size_t srcCOff = (size_t)activeSlot * cBytes;
    nDelta = (size_t)NUM_DELTANET_LAYERS;
#else
    (void)activeSlot;
    (void)activeMSlot;
#endif

    size_t nAttn = (NUM_FULL_ATTN_LAYERS > 0) ? (size_t)NUM_FULL_ATTN_LAYERS : 0u;
    uint32_t kvCapLen = s->kvCapLen;
    size_t copyBytes = (size_t)len * ATTN_HD * sizeof(__fp16);
    __fp16 *dstKBase = s->kCache;
    __fp16 *dstVBase = s->vCache;

    size_t nMtp = 0u;
#if HAS_MTP
    uint32_t mtpKvCapLen = s->mtpKvCapLen;
    size_t mCopyBytes = (size_t)mLen * ATTN_HD * sizeof(__fp16);
    __fp16 *dstMtpK = s->mtpK;
    __fp16 *dstMtpV = s->mtpV;
    if (mLen > 0u && dstMtpK && dstMtpV) {
        nMtp = 1u;
    }
#endif

    size_t totalTasks = nDelta + nAttn + nMtp;
    if (totalTasks > 0u) {
        dispatch_apply(totalTasks, q, ^(size_t taskIdx) {
#if HAS_DELTANET
            if (taskIdx < nDelta) {
                size_t di = taskIdx;
                const uint8_t *srcM = (const uint8_t *)[ctx->bufDeltaM[di] contents] + srcMOff;
                const uint8_t *srcC = (const uint8_t *)[ctx->bufDeltaC[di] contents] + srcCOff;
                memcpy(dstMBase + di * mBytes, srcM, mBytes);
                memcpy(dstCBase + di * cBytes, srcC, cBytes);
                return;
            }
#endif
            size_t rem = taskIdx - nDelta;
            if (rem < nAttn) {
                size_t ai = rem;
                const __fp16 *srcK = (const __fp16 *)[ctx->bufKCache[ai] contents];
                const __fp16 *srcV = (const __fp16 *)[ctx->bufVCache[ai] contents];
                for (int kh = 0; kh < ATTN_KVH; kh++) {
                    size_t gpuOff = (size_t)kh * maxCtx * ATTN_HD;
                    size_t snapOff = ((ai * (size_t)ATTN_KVH) + (size_t)kh) * (size_t)kvCapLen * ATTN_HD;
                    memcpy(dstKBase + snapOff, srcK + gpuOff, copyBytes);
                    memcpy(dstVBase + snapOff, srcV + gpuOff, copyBytes);
                }
                return;
            }
#if HAS_MTP
            if (nMtp > 0u) {
                const __fp16 *srcMK = (const __fp16 *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
                const __fp16 *srcMV = (const __fp16 *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
                for (int kh = 0; kh < ATTN_KVH; kh++) {
                    size_t gpuOff = ((size_t)kh * maxCtx + (size_t)mOff) * ATTN_HD;
                    size_t snapOff = (size_t)kh * (size_t)mtpKvCapLen * ATTN_HD;
                    memcpy(dstMtpK + snapOff, srcMK + gpuOff, mCopyBytes);
                    memcpy(dstMtpV + snapOff, srcMV + gpuOff, mCopyBytes);
                }
            }
#endif
        });
    }

    memcpy(s->tokens, tokens, (size_t)len * sizeof(uint32_t));
    memcpy(s->lastH, lastH, HIDDEN * sizeof(float));
    s->len = len;
    s->mtpLen = mLen;
    s->pinned = pinned;
    s->lruTick = ++ctx->prefixCache.tick;
    if (wasEmpty) ctx->prefixCache.count++;
}

void prefix_cache_prewarm_efforts(EngineContext *ctx) {
    if (!ctx->bpe.loaded || !ctx->prefixCache.slots || ctx->prefixCache.maxSlots <= 0) return;
    if (ctx->cfg.prewarmEffort == PREWARM_OFF) return;
    if (ctx->cfg.prewarmEffort == PREWARM_LAZY) {
        ctx->prefixCache.prewarmedEfforts = 0;
        ctx->prefixCache.prewarmedPrefixes = 0;
        fprintf(stderr, "  PrefixCache: lazy mode enabled (on-demand chat-prefix caching | slots=%d | fixed=%u | RSS=%.2f GB)\n",
                ctx->prefixCache.maxSlots, ctx->chatPrefixes.count, get_rss_gb());
        fflush(stderr);
        return;
    }

    double t0 = now_ms();
    int baked = 0;
    int limit = ctx->prefixCache.maxSlots;
    if (ctx->chatPrefixes.loaded) {
        for (uint32_t i = 0; i < ctx->chatPrefixes.count && baked < limit; i++) {
            const ChatPrefixEntry *entry = &ctx->chatPrefixes.entries[i];
            if (!(entry->flags & CHAT_PREFIX_FLAG_PREWARM)) continue;
            if (entry->len < 16u || entry->len >= ctx->cfg.maxCtx) continue;
            int activeSlot = 0, activeMSlot = 0;
            float lastH[HIDDEN];
            engine_prefill_prefix(ctx, entry->ids, entry->len, &activeSlot, &activeMSlot, lastH);
            prefix_cache_save(ctx, entry->ids, entry->len, activeSlot, activeMSlot, lastH, 1);
            baked++;
        }
    }
    if (baked == 0) {
        int toBake = 3;
        if (toBake > limit) toBake = limit;
        for (int e = 0; e < toBake; e++) {
            uint32_t len = ctx->effortVecLen[e];
            if (len < 2u) continue;
            int activeSlot = 0, activeMSlot = 0;
            float lastH[HIDDEN];
            engine_prefill_prefix(ctx, ctx->effortVec[e], len, &activeSlot, &activeMSlot, lastH);
            prefix_cache_save(ctx, ctx->effortVec[e], len, activeSlot, activeMSlot, lastH, 1);
            baked++;
        }
    }
    ctx->prefixCache.prewarmedEfforts = baked;
    ctx->prefixCache.prewarmedPrefixes = baked;
    /* Clear live state after prewarming so first real request hits cleanly */
    ctx->liveLen = 0u;
    fprintf(stderr, "  PrefixCache: prewarmed %d fixed chat prefixes in %.1f ms | slots=%d | fixed=%u | kv=%.2f MB | RSS=%.2f GB\n",
            baked, now_ms() - t0, ctx->prefixCache.maxSlots, ctx->chatPrefixes.count,
            (double)prefix_cache_kv_bytes(ctx) / (1024.0 * 1024.0), get_rss_gb());
    fflush(stderr);
}
