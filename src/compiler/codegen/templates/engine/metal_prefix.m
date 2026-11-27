#include "metal_prefix.h"
#include "engine_metal_types.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int prefix_store_resize(uint32_t curCap, uint32_t needed) {
    if (curCap < needed) return 1;
    return curCap > needed + 64u && curCap > needed + (needed >> 2);
}

static void prefix_release_kv(MetalPrefixStore *s) {
    free(s->kCache);
    free(s->vCache);
    free(s->kScale);
    free(s->vScale);
    s->kCache = NULL;
    s->vCache = NULL;
    s->kScale = NULL;
    s->vScale = NULL;
    s->kvCapLen = 0u;
}

static void prefix_release_mtp(MetalPrefixStore *s) {
    free(s->mtpK);
    free(s->mtpV);
    s->mtpK = NULL;
    s->mtpV = NULL;
    s->mtpKvCapLen = 0u;
}

static int prefix_prepare(EngineContext *ctx, MetalPrefixStore *s, uint32_t len, uint32_t mLen) {
#if HAS_DELTANET
    int half = ctx->cfg.prefixSnapshotHalf ? 1 : 0;
    if (s->deltaHalf != half) {
        free(s->deltaM);
        free(s->deltaC);
        s->deltaM = NULL;
        s->deltaC = NULL;
        s->deltaHalf = half;
    }
    size_t mBytes = ctx->deltaMSlotBytes >> (half ? 1u : 0u);
    size_t cBytes = ctx->deltaCSlotBytes >> (half ? 1u : 0u);
    if (!s->deltaM) {
        s->deltaM = (uint8_t *)malloc((size_t)NUM_DELTANET_LAYERS * mBytes);
        if (!s->deltaM) return -1;
    }
    if (!s->deltaC) {
        s->deltaC = (uint8_t *)malloc((size_t)NUM_DELTANET_LAYERS * cBytes);
        if (!s->deltaC) return -1;
    }
#endif
    if (NUM_FULL_ATTN_LAYERS > 0) {
        int kv8 = ctx->cfg.prefixSnapshotKvInt8 ? 1 : 0;
        if (s->kvInt8 != kv8) {
            prefix_release_kv(s);
            s->kvInt8 = kv8;
        }
        if (!s->kCache || !s->vCache || prefix_store_resize(s->kvCapLen, len)) {
            prefix_release_kv(s);
            s->kvInt8 = kv8;
            size_t elem = kv8 ? 1u : sizeof(__fp16);
            size_t bytes = (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * len * ATTN_HD * elem;
            s->kCache = (__fp16 *)malloc(bytes);
            s->vCache = (__fp16 *)malloc(bytes);
            if (!s->kCache || !s->vCache) {
                prefix_release_kv(s);
                return -1;
            }
            s->kvCapLen = len;
        }
        if (kv8 && !s->kScale) {
            size_t n = (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH;
            s->kScale = (float *)malloc(n * sizeof(float));
            s->vScale = (float *)malloc(n * sizeof(float));
            if (!s->kScale || !s->vScale) {
                prefix_release_kv(s);
                return -1;
            }
        }
    }
#if HAS_MTP
    if (mLen == 0u) {
        prefix_release_mtp(s);
    } else if (!s->mtpK || !s->mtpV || prefix_store_resize(s->mtpKvCapLen, mLen)) {
        prefix_release_mtp(s);
        size_t bytes = (size_t)ATTN_KVH * mLen * ATTN_HD * sizeof(__fp16);
        s->mtpK = (__fp16 *)malloc(bytes);
        s->mtpV = (__fp16 *)malloc(bytes);
        if (!s->mtpK || !s->mtpV) {
            prefix_release_mtp(s);
            return -1;
        }
        s->mtpKvCapLen = mLen;
    }
#else
    (void)mLen;
#endif
    return 0;
}

int metal_prefix_save(EngineState *st, int slot, uint32_t len, int activeSlot, int activeMSlot,
                      const float *lastH, int pinned) {
    if (!st || !st->backend || slot < 0 || slot >= METAL_PREFIX_MAX_SLOTS) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    uint32_t maxCtx = ctx->cfg.maxCtx;
    if (len == 0u || len > maxCtx || !lastH) return -1;
    uint32_t mLen = 0u;
#if HAS_MTP
    uint32_t mOff = ctx->mtp.ropeOffset;
    if (ctx->cfg.mode > 0 && len > 1u && mOff < maxCtx) {
        mLen = len - 1u;
        if (mLen > maxCtx - mOff) mLen = maxCtx - mOff;
    }
#endif
    MetalPrefixStore *s = &ctx->prefixStores[slot];
    if (prefix_prepare(ctx, s, len, mLen) != 0) return -1;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t nDelta = 0u;
#if HAS_DELTANET
    int half = s->deltaHalf;
    size_t mBytes = ctx->deltaMSlotBytes >> (half ? 1u : 0u);
    size_t cBytes = ctx->deltaCSlotBytes >> (half ? 1u : 0u);
    uint8_t *dstMBase = s->deltaM;
    uint8_t *dstCBase = s->deltaC;
    size_t srcMOff = (size_t)activeMSlot * ctx->deltaMSlotBytes;
    size_t srcCOff = (size_t)activeSlot * ctx->deltaCSlotBytes;
    nDelta = (size_t)NUM_DELTANET_LAYERS;
#else
    (void)activeSlot;
    (void)activeMSlot;
#endif
    size_t nAttn = (NUM_FULL_ATTN_LAYERS > 0) ? (size_t)NUM_FULL_ATTN_LAYERS : 0u;
    uint32_t kvCapLen = s->kvCapLen;
    size_t kvElems = (size_t)len * ATTN_HD;
    size_t copyBytes = kvElems * sizeof(__fp16);
    int kv8 = s->kvInt8;
    uint8_t *dstKBase = (uint8_t *)s->kCache;
    uint8_t *dstVBase = (uint8_t *)s->vCache;
    float *kScale = s->kScale;
    float *vScale = s->vScale;
    size_t nMtp = 0u;
#if HAS_MTP
    size_t mCopyBytes = (size_t)mLen * ATTN_HD * sizeof(__fp16);
    __fp16 *dstMtpK = s->mtpK;
    __fp16 *dstMtpV = s->mtpV;
    if (mLen > 0u && dstMtpK && dstMtpV) nMtp = 1u;
#endif
    size_t totalTasks = nDelta + nAttn + nMtp;
    if (totalTasks > 0u) {
        dispatch_apply(totalTasks, q, ^(size_t taskIdx) {
#if HAS_DELTANET
            if (taskIdx < nDelta) {
                size_t di = taskIdx;
                const uint8_t *srcM = (const uint8_t *)[ctx->bufDeltaM[di] contents] + srcMOff;
                const uint8_t *srcC = (const uint8_t *)[ctx->bufDeltaC[di] contents] + srcCOff;
                if (half) {
                    __fp16 *dm = (__fp16 *)(dstMBase + di * mBytes);
                    __fp16 *dc = (__fp16 *)(dstCBase + di * cBytes);
                    const float *fm = (const float *)srcM;
                    const float *fc = (const float *)srcC;
                    size_t nm = mBytes / sizeof(__fp16);
                    size_t nc = cBytes / sizeof(__fp16);
                    for (size_t k = 0; k < nm; k++) dm[k] = (__fp16)fm[k];
                    for (size_t k = 0; k < nc; k++) dc[k] = (__fp16)fc[k];
                } else {
                    memcpy(dstMBase + di * mBytes, srcM, mBytes);
                    memcpy(dstCBase + di * cBytes, srcC, cBytes);
                }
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
                    size_t snapOff = ((ai * (size_t)ATTN_KVH) + (size_t)kh) * kvCapLen * ATTN_HD;
                    if (kv8) {
                        const __fp16 *sk = srcK + gpuOff;
                        const __fp16 *sv = srcV + gpuOff;
                        float mk = 0.0f, mv = 0.0f;
                        for (size_t k = 0; k < kvElems; k++) {
                            float a = fabsf((float)sk[k]);
                            float b = fabsf((float)sv[k]);
                            if (a > mk) mk = a;
                            if (b > mv) mv = b;
                        }
                        float scalK = (mk > 0.0f) ? (mk / 127.0f) : 0.0f;
                        float scalV = (mv > 0.0f) ? (mv / 127.0f) : 0.0f;
                        float invK = (scalK > 0.0f) ? (1.0f / scalK) : 0.0f;
                        float invV = (scalV > 0.0f) ? (1.0f / scalV) : 0.0f;
                        int8_t *dk = (int8_t *)(dstKBase + snapOff);
                        int8_t *dv = (int8_t *)(dstVBase + snapOff);
                        for (size_t k = 0; k < kvElems; k++) {
                            float qk = (float)sk[k] * invK;
                            float qv = (float)sv[k] * invV;
                            int ik = (int)lrintf(qk);
                            int iv = (int)lrintf(qv);
                            if (ik > 127) ik = 127;
                            if (ik < -127) ik = -127;
                            if (iv > 127) iv = 127;
                            if (iv < -127) iv = -127;
                            dk[k] = (int8_t)ik;
                            dv[k] = (int8_t)iv;
                        }
                        kScale[(ai * (size_t)ATTN_KVH) + (size_t)kh] = scalK;
                        vScale[(ai * (size_t)ATTN_KVH) + (size_t)kh] = scalV;
                    } else {
                        memcpy(dstKBase + snapOff * sizeof(__fp16), srcK + gpuOff, copyBytes);
                        memcpy(dstVBase + snapOff * sizeof(__fp16), srcV + gpuOff, copyBytes);
                    }
                }
                return;
            }
#if HAS_MTP
            if (nMtp > 0u) {
                const __fp16 *srcMK = (const __fp16 *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
                const __fp16 *srcMV = (const __fp16 *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
                for (int kh = 0; kh < ATTN_KVH; kh++) {
                    size_t gpuOff = ((size_t)kh * maxCtx + mOff) * ATTN_HD;
                    size_t snapOff = (size_t)kh * s->mtpKvCapLen * ATTN_HD;
                    memcpy(dstMtpK + snapOff, srcMK + gpuOff, mCopyBytes);
                    memcpy(dstMtpV + snapOff, srcMV + gpuOff, mCopyBytes);
                }
            }
#endif
        });
    }
    memcpy(s->lastH, lastH, HIDDEN * sizeof(float));
    s->mtpLen = mLen;
    s->len = len;
    (void)pinned;
    return 0;
}

int metal_prefix_restore(EngineState *st, int slot, float *outLastH) {
    if (!st || !st->backend || slot < 0 || slot >= METAL_PREFIX_MAX_SLOTS) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    MetalPrefixStore *s = &ctx->prefixStores[slot];
    uint32_t maxCtx = ctx->cfg.maxCtx;
    uint32_t len = s->len;
    if (len == 0u || len > maxCtx) return -1;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t nDelta = 0u;
#if HAS_DELTANET
    int half = s->deltaHalf;
    size_t mBytes = ctx->deltaMSlotBytes >> (half ? 1u : 0u);
    size_t cBytes = ctx->deltaCSlotBytes >> (half ? 1u : 0u);
    const uint8_t *srcMBase = s->deltaM;
    const uint8_t *srcCBase = s->deltaC;
    if (srcMBase && srcCBase) nDelta = (size_t)NUM_DELTANET_LAYERS;
#endif
    size_t nAttn = 0u;
    size_t kvElems = (size_t)len * ATTN_HD;
    size_t copyBytes = kvElems * sizeof(__fp16);
    int kv8 = s->kvInt8;
    if (NUM_FULL_ATTN_LAYERS > 0 && s->kCache && s->vCache && s->kvCapLen >= len) {
        nAttn = (size_t)NUM_FULL_ATTN_LAYERS;
    }
    uint8_t *srcKBase = (uint8_t *)s->kCache;
    uint8_t *srcVBase = (uint8_t *)s->vCache;
    const float *kScale = s->kScale;
    const float *vScale = s->vScale;
    size_t nMtp = 0u;
#if HAS_MTP
    uint32_t mOff = ctx->mtp.ropeOffset;
    uint32_t mLen = (ctx->cfg.mode > 0 && mOff < maxCtx) ? s->mtpLen : 0u;
    if (mLen > 0u && mLen > maxCtx - mOff) mLen = maxCtx - mOff;
    size_t mCopyBytes = (size_t)mLen * ATTN_HD * sizeof(__fp16);
    if (mLen > 0u && s->mtpK && s->mtpV && s->mtpKvCapLen >= mLen) nMtp = 1u;
#endif
    size_t totalTasks = nDelta + nAttn + nMtp;
    if (totalTasks > 0u) {
        dispatch_apply(totalTasks, q, ^(size_t taskIdx) {
#if HAS_DELTANET
            if (taskIdx < nDelta) {
                size_t di = taskIdx;
                float *dstM = (float *)[ctx->bufDeltaM[di] contents];
                float *dstC = (float *)[ctx->bufDeltaC[di] contents];
                if (half) {
                    const __fp16 *sm = (const __fp16 *)(srcMBase + di * mBytes);
                    const __fp16 *sc = (const __fp16 *)(srcCBase + di * cBytes);
                    size_t nm = mBytes / sizeof(__fp16);
                    size_t nc = cBytes / sizeof(__fp16);
                    for (size_t k = 0; k < nm; k++) dstM[k] = (float)sm[k];
                    for (size_t k = 0; k < nc; k++) dstC[k] = (float)sc[k];
                } else {
                    memcpy(dstM, srcMBase + di * mBytes, mBytes);
                    memcpy(dstC, srcCBase + di * cBytes, cBytes);
                }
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
                    size_t snapOff = ((ai * (size_t)ATTN_KVH) + (size_t)kh) * s->kvCapLen * ATTN_HD;
                    if (kv8) {
                        const int8_t *sk = (const int8_t *)(srcKBase + snapOff);
                        const int8_t *sv = (const int8_t *)(srcVBase + snapOff);
                        float scalK = kScale ? kScale[(ai * (size_t)ATTN_KVH) + (size_t)kh] : 0.0f;
                        float scalV = vScale ? vScale[(ai * (size_t)ATTN_KVH) + (size_t)kh] : 0.0f;
                        __fp16 *dk = dstK + gpuOff;
                        __fp16 *dv = dstV + gpuOff;
                        for (size_t k = 0; k < kvElems; k++) {
                            dk[k] = (__fp16)((float)sk[k] * scalK);
                            dv[k] = (__fp16)((float)sv[k] * scalV);
                        }
                    } else {
                        memcpy(dstK + gpuOff, srcKBase + snapOff * sizeof(__fp16), copyBytes);
                        memcpy(dstV + gpuOff, srcVBase + snapOff * sizeof(__fp16), copyBytes);
                    }
                }
                return;
            }
#if HAS_MTP
            if (nMtp > 0u) {
                __fp16 *dstMK = (__fp16 *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
                __fp16 *dstMV = (__fp16 *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
                for (int kh = 0; kh < ATTN_KVH; kh++) {
                    size_t gpuOff = ((size_t)kh * maxCtx + mOff) * ATTN_HD;
                    size_t snapOff = (size_t)kh * s->mtpKvCapLen * ATTN_HD;
                    memcpy(dstMK + gpuOff, s->mtpK + snapOff, mCopyBytes);
                    memcpy(dstMV + gpuOff, s->mtpV + snapOff, mCopyBytes);
                }
            }
#endif
        });
    }
    if (outLastH) memcpy(outLastH, s->lastH, HIDDEN * sizeof(float));
    return 0;
}

void metal_prefix_release(EngineState *st, int slot) {
    if (!st || !st->backend || slot < 0 || slot >= METAL_PREFIX_MAX_SLOTS) return;
    EngineContext *ctx = (EngineContext *)st->backend;
    MetalPrefixStore *s = &ctx->prefixStores[slot];
    free(s->deltaM);
    free(s->deltaC);
    free(s->kCache);
    free(s->vCache);
    free(s->kScale);
    free(s->vScale);
    free(s->mtpK);
    free(s->mtpV);
    memset(s, 0, sizeof(*s));
}

size_t metal_prefix_bytes(EngineState *st) {
    if (!st || !st->backend) return 0u;
    EngineContext *ctx = (EngineContext *)st->backend;
    size_t total = 0u;
    for (int i = 0; i < METAL_PREFIX_MAX_SLOTS; i++) {
        MetalPrefixStore *s = &ctx->prefixStores[i];
        if (s->kvCapLen > 0u) {
            size_t elem = s->kvInt8 ? 1u : sizeof(__fp16);
            total += (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * s->kvCapLen * ATTN_HD * elem * 2u;
            if (s->kvInt8) {
                total += (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * sizeof(float) * 2u;
            }
        }
        if (s->mtpKvCapLen > 0u) {
            total += (size_t)ATTN_KVH * s->mtpKvCapLen * ATTN_HD * sizeof(__fp16) * 2u;
        }
        if (s->deltaM) {
            size_t mB = ctx->deltaMSlotBytes >> (s->deltaHalf ? 1u : 0u);
            size_t cB = ctx->deltaCSlotBytes >> (s->deltaHalf ? 1u : 0u);
            total += (size_t)NUM_DELTANET_LAYERS * (mB + cB);
        }
    }
    return total;
}
