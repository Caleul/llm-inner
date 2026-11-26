#include "forward_pass.h"
#include "layer_dispatch.h"
#include "layer_ops.h"
#include "metal_runtime.h"
#include "mtp_engine.h"
#include "prefix_cache.h"
#include "profiler.h"
#include "sampler.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static void ensure_warm_buffers(EngineContext *ctx, uint32_t needLen) {
    if (needLen <= ctx->warmCap && ctx->bWarmH && ctx->bWarmTok) return;
    uint32_t newCap = ((needLen + 63u) / 64u) * 64u;
    if (newCap < 256u) newCap = 256u;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    ctx->bWarmH = [ctx->dev newBufferWithLength:(size_t)newCap * HIDDEN * 4 options:opts];
    ctx->bWarmTok = [ctx->dev newBufferWithLength:(size_t)newCap * 4 options:opts];
    ctx->warmCap = newCap;
}

static int is_stop_token(uint32_t tid, const uint32_t *stops, int nStops) {
    for (int i = 0; i < nStops; i++) {
        if (stops[i] == tid) return 1;
    }
    return 0;
}

static void compact_alt_kv_caches(
    EngineContext *ctx,
    uint32_t curPos,
    const uint32_t *path,
    int acc
) {
    uint32_t maxCtx = ctx->cfg.maxCtx;
    for (int ai = 0; ai < NUM_FULL_ATTN_LAYERS; ai++) {
        __fp16 *kc = (__fp16 *)[ctx->bufKCache[ai] contents];
        __fp16 *vc = (__fp16 *)[ctx->bufVCache[ai] contents];
        for (int kh = 0; kh < ATTN_KVH; kh++) {
            size_t base = (size_t)kh * maxCtx * ATTN_HD;
            for (int k = 1; k <= acc; k++) {
                size_t srcSlot = base + (size_t)(curPos + path[k]) * ATTN_HD;
                size_t dstSlot = base + (size_t)(curPos + (uint32_t)k) * ATTN_HD;
                memcpy(kc + dstSlot, kc + srcSlot, ATTN_HD * sizeof(__fp16));
                memcpy(vc + dstSlot, vc + srcSlot, ATTN_HD * sizeof(__fp16));
            }
        }
    }
#if HAS_MTP
    __fp16 *km = (__fp16 *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
    __fp16 *vm = (__fp16 *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
    __fp16 *ka = (__fp16 *)[ctx->bufKCache[MTP_KV_ALT_IDX] contents];
    __fp16 *va = (__fp16 *)[ctx->bufVCache[MTP_KV_ALT_IDX] contents];
    for (int kh = 0; kh < ATTN_KVH; kh++) {
        size_t base = (size_t)kh * maxCtx * ATTN_HD;
        for (int k = 0; k < acc; k++) {
            uint32_t sl = curPos + (uint32_t)k + ctx->mtp.ropeOffset;
            memcpy(km + base + (size_t)sl * ATTN_HD, ka + base + (size_t)sl * ATTN_HD, ATTN_HD * sizeof(__fp16));
            memcpy(vm + base + (size_t)sl * ATTN_HD, va + base + (size_t)sl * ATTN_HD, ATTN_HD * sizeof(__fp16));
        }
    }
#endif
}

void engine_warmup_gpu(EngineContext *ctx) {
    engine_reset_state(ctx);
    uint32_t wTok = 0u, wSlot = 1u, wOut = 0u;
    int useExact = use_exact_lm_for_req(ctx, 0);
    run_main_tree(ctx, &wTok, 1u, 0u, 0, 0, &wSlot, NULL, NULL, NULL, &wOut, 1, useExact, NULL);
    ctx->liveLen = 0u;
}

void engine_prefill_prefix(
    EngineContext *ctx,
    const uint32_t *tokens,
    uint32_t len,
    int *outActiveSlot,
    int *outActiveMSlot,
    float *outLastH
) {
    if (len == 0u) return;
    engine_reset_state(ctx);
    ensure_warm_buffers(ctx, len);
    memcpy([ctx->bWarmTok contents], tokens, (size_t)len * sizeof(uint32_t));

    int activeSlot = 0, activeMSlot = 0;
    run_prefill_segment(ctx, 0u, len, 0u, &activeSlot, &activeMSlot, 0, 1, NULL);
#if HAS_MTP
    if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT && ctx->mtp.buf && len > 1u) {
        warmup_mtp_kv_range(ctx, 0u, len - 1u, 0u, 1u);
    }
#endif
    if (outActiveSlot) *outActiveSlot = activeSlot;
    if (outActiveMSlot) *outActiveMSlot = activeMSlot;
    if (outLastH) {
        const float *warmH = (const float *)[ctx->bWarmH contents];
        memcpy(outLastH, warmH + (size_t)(len - 1u) * HIDDEN, HIDDEN * 4);
    }
}

static uint32_t detect_chat_prefix_len(const EngineContext *ctx, const uint32_t *promptIds, uint32_t promptLen) {
    if (!ctx->bpe.loaded) return 0u;
    const ChatPrefixEntry *entry = NULL;
    uint32_t plen = chat_prefix_longest_match(&ctx->chatPrefixes, promptIds, promptLen, &entry);
    if (plen >= 16u && plen < promptLen) return plen;
    for (int e = 0; e < 3; e++) {
        uint32_t elen = ctx->effortVecLen[e];
        if (elen >= 16u && elen < promptLen &&
            memcmp(promptIds, ctx->effortVec[e], (size_t)elen * sizeof(uint32_t)) == 0) {
            return elen;
        }
    }
    return 0u;
}

#if HAS_MTP
static float mtp_margin_to_prob(float margin, float temp) {
    float eff = margin / ((temp > 1.0f) ? temp : 1.0f);
    float z = 0.85f * eff - 0.85f;
    if (z > 12.0f) return 0.95f;
    if (z < -12.0f) return 0.0f;
    return 0.95f / (1.0f + expf(-z));
}

/* Chooses d* in [0..probeD] maximizing J(d) = E[tok|d] - R* * E[T_ver(d+1) + P_com*T_com]
 * and returns mSaveTarget = mode of P(acc = k) to maximize Commit48L skips (0-ULP). */
static int adaptive_select_depth(
    const Top2Host *mT2, int probeD, float sampleTemp, double rateTokPerMs,
    uint32_t *outSaveTarget
) {
    static const double kVerMs[5] = { 0.0, 58.82, 64.00, 64.44, 64.89 };
    const double kComMs = 1.52;
    double p[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < probeD && k < 3; k++) {
        p[k] = (double)mtp_margin_to_prob(mT2[k].val1 - mT2[k].val2, sampleTemp);
    }

    int bestD = 0;
    double bestJ = -1e18;
    uint32_t bestTarget = 0u;
    double prod = 1.0, eTok = 1.0;

    for (int d = 0; d <= probeD && d <= 3; d++) {
        if (d > 0) { prod *= p[d - 1]; eTok += prod; }
        uint32_t modeK = 0u;
        double bestPk = -1.0, pref = 1.0;
        for (int k = 0; k <= d; k++) {
            double pk = (k < d) ? (pref * (1.0 - p[k])) : pref;
            if (pk > bestPk) { bestPk = pk; modeK = (uint32_t)k; }
            if (k < d) pref *= p[k];
        }
        double pCom = (d == 0) ? 0.0 : (1.0 - bestPk);
        double costMs = kVerMs[d + 1] + pCom * kComMs;
        double J = eTok - rateTokPerMs * costMs;
        if (J > bestJ) { bestJ = J; bestD = d; bestTarget = modeK; }
    }
    if (outSaveTarget) *outSaveTarget = bestTarget;
    return bestD;
}
#endif

GenerateResult engine_generate(EngineContext *ctx, const GenerateRequest *req) {
    GenerateResult res;
    memset(&res, 0, sizeof(res));
    res.finishReason = "length";
    res.cacheMode = "none";

    uint32_t maxCtx = ctx->cfg.maxCtx;
    uint32_t *hist = ctx->histBuf;
    int activeSlot = 0, activeMSlot = 0, hLen = 0;
    uint64_t rngState = req->rngState;
    int useExactLm = use_exact_lm_for_req(ctx, req->doSample);

    double tPref0 = now_ms();
    float prevLastH[HIDDEN];
    uint32_t matchLen = 0u;

    int liveHit = (ctx->cfg.prefixCacheSlots > 0 &&
                   ctx->liveLen > 0u && ctx->liveLen < req->promptLen &&
                   memcmp(req->promptIds, ctx->liveTokens, (size_t)ctx->liveLen * sizeof(uint32_t)) == 0);
    int snapIdx = prefix_cache_find_best(ctx, req->promptIds, req->promptLen);
    uint32_t snapLen = (snapIdx >= 0) ? ctx->prefixCache.slots[snapIdx].len : 0u;

    if (liveHit && ctx->liveLen >= snapLen) {
        matchLen = ctx->liveLen;
        activeSlot = ctx->liveSlot;
        activeMSlot = ctx->liveMSlot;
        memcpy(prevLastH, ctx->liveLastH, HIDDEN * sizeof(float));
        res.cacheMode = "live";
    } else if (snapIdx >= 0) {
        matchLen = snapLen;
        prefix_cache_restore(ctx, snapIdx, prevLastH);
        activeSlot = 0;
        activeMSlot = 0;
        res.cacheMode = "snapshot";
    } else {
        engine_reset_state(ctx);
        matchLen = 0u;
        activeSlot = 0;
        activeMSlot = 0;
        res.cacheMode = "none";
    }
    res.cachedPrefixTokens = matchLen;

    for (uint32_t i = 0; i < req->promptLen && (uint32_t)hLen < maxCtx; i++) {
        hist[hLen++] = req->promptIds[i];
    }
    pld_reset(&ctx->pldIdx);
    pld_push_range(&ctx->pldIdx, hist, 0, hLen);

    uint32_t newLen = req->promptLen - matchLen;
    uint32_t hCount = (matchLen > 0u) ? (newLen + 1u) : req->promptLen;
    ensure_warm_buffers(ctx, hCount);
    float *warmH = (float *)[ctx->bWarmH contents];
    uint32_t *warmTok = (uint32_t *)[ctx->bWarmTok contents];
    if (matchLen > 0u) {
        memcpy(warmH, prevLastH, HIDDEN * sizeof(float));
    }
    memcpy(warmTok, req->promptIds + matchLen, (size_t)newLen * sizeof(uint32_t));

    /* Optional mid-prefill snapshot boundary (system+tools block or lazy effort prefix) */
    uint32_t splitSaveLen = 0u;
    int splitPinned = 0;
    if (ctx->prefixCache.maxSlots > 0) {
        if (req->cachePrefixLen >= 16u && req->cachePrefixLen > matchLen &&
            req->cachePrefixLen < req->promptLen && (req->promptLen - req->cachePrefixLen) >= 9u) {
            splitSaveLen = req->cachePrefixLen;
            splitPinned = 0;
        } else if (matchLen == 0u && ctx->cfg.prewarmEffort == PREWARM_LAZY) {
            uint32_t eLen = detect_chat_prefix_len(ctx, req->promptIds, req->promptLen);
            if (eLen >= 16u && (req->promptLen - eLen) >= 9u) {
                splitSaveLen = eLen;
                splitPinned = 1;
            }
        }
    }

    uint32_t lastPred = 0u;
    uint32_t segStart = matchLen;
    uint32_t mtpWarmedUpTo = (matchLen > 0u) ? (matchLen - 1u) : 0u;

    if (splitSaveLen > 0u) {
        run_prefill_segment(ctx, segStart, splitSaveLen, matchLen, &activeSlot, &activeMSlot,
                            0, useExactLm, NULL);
#if HAS_MTP
        if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT && ctx->mtp.buf && splitSaveLen > 1u) {
            if (matchLen > 0u) {
                warmup_mtp_kv_range(ctx, matchLen - 1u, splitSaveLen - matchLen, 0u, 0u);
            } else {
                warmup_mtp_kv_range(ctx, 0u, splitSaveLen - 1u, 0u, 1u);
            }
            mtpWarmedUpTo = splitSaveLen - 1u;
        }
#endif
        uint32_t splitHIdx = (matchLen > 0u) ? (splitSaveLen - matchLen) : (splitSaveLen - 1u);
        prefix_cache_save(ctx, req->promptIds, splitSaveLen, activeSlot, activeMSlot,
                          warmH + (size_t)splitHIdx * HIDDEN, splitPinned);
        segStart = splitSaveLen;
    }

    uint32_t rawPred = 0u;
    run_prefill_segment(ctx, segStart, req->promptLen, matchLen, &activeSlot, &activeMSlot,
                        1, useExactLm, &rawPred);
    lastPred = (req->doSample && useExactLm)
        ? sample_from_logits((const float *)[ctx->bExactSc contents], VOCAB,
                             req->temperature, req->topP, req->topK, &rngState, ctx->sampleCandBuf)
        : rawPred;

    float lastH64[HIDDEN];
    memcpy(lastH64, warmH + (size_t)(hCount - 1u) * HIDDEN, HIDDEN * 4);

    /* Measure TTFT & emit 1st token IMMEDIATELY before MTP warmup / prefix snapshot save! */
    res.prefillMs = now_ms() - tPref0;

    int stopped = 0;
    if (is_stop_token(lastPred, req->stopTokens, req->numStopTokens)) {
        stopped = 1;
        res.finishReason = "stop";
    } else {
        if (req->outTokens) req->outTokens[res.numGenerated] = lastPred;
        if (req->onToken) req->onToken(lastPred, req->onTokenUser);
        res.numGenerated++;
        if ((uint32_t)hLen < maxCtx) {
            hist[hLen++] = lastPred;
            pld_push_range(&ctx->pldIdx, hist, hLen - 1, hLen);
        }
    }

#if HAS_MTP
    if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT && ctx->mtp.buf && req->promptLen > 1u) {
        if (splitSaveLen > 0u) {
            uint32_t remCount = req->promptLen - splitSaveLen;
            uint32_t hOff = (matchLen > 0u) ? (splitSaveLen - matchLen) : (splitSaveLen - 1u);
            uint32_t tOff = (matchLen > 0u) ? (splitSaveLen - matchLen) : splitSaveLen;
            warmup_mtp_kv_range(ctx, mtpWarmedUpTo, remCount, hOff, tOff);
        } else if (matchLen > 0u) {
            warmup_mtp_kv_range(ctx, matchLen - 1u, newLen, 0u, 0u);
        } else {
            warmup_mtp_kv_range(ctx, 0u, req->promptLen - 1u, 0u, 1u);
        }
    }
#endif

    /* Update live state & optionally snapshot end-of-prefill into dynamic LRU */
    if (req->promptLen <= maxCtx) {
        memcpy(ctx->liveTokens, req->promptIds, (size_t)req->promptLen * sizeof(uint32_t));
        ctx->liveLen = req->promptLen;
        ctx->liveSlot = activeSlot;
        ctx->liveMSlot = activeMSlot;
        memcpy(ctx->liveLastH, lastH64, HIDDEN * sizeof(float));
    } else {
        ctx->liveLen = 0u;
    }

    if (ctx->prefixCache.maxSlots > 0 && req->promptLen >= 16u && newLen >= 8u) {
        prefix_cache_save(ctx, req->promptIds, req->promptLen, activeSlot, activeMSlot, lastH64, 0);
    }

    if (ctx->hasDraftClient && ctx->cfg.mode == MODE_DRAFT && !stopped && req->promptLen > 0u) {
        ctx->draftClient.prefillFn(ctx->draftClient.draftHandle, req->promptIds, req->promptLen);
    }

    uint32_t curTok = lastPred;
    uint32_t curPos = req->promptLen;
    double tDec0 = now_ms();
    PendingDeltaCommit pendingCommit;
    memset(&pendingCommit, 0, sizeof(pendingCommit));
    int autoMtpD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 0;
    double adaptRateEma = 0.0255;
#if HAS_MTP
    uint32_t mtpKvCatchupStart = 0u;
    uint32_t mtpKvCatchupCount = 0u;
#endif

    while (!stopped && res.numGenerated < req->maxTokens && curPos + 8u < maxCtx) {
        @autoreleasepool {
            int rem = req->maxTokens - res.numGenerated - 1;
            int ctxRem = (int)(maxCtx - 8u - curPos) - 1;
            if (ctxRem < rem) rem = ctxRem;
            if (rem < 0) rem = 0;

            uint32_t inBatch[8];
            int32_t  parent[8];
            uint32_t depth[8];
            uint32_t ancMask[8];
            uint32_t B = 1u;
            int usedNg = 0, usedDraft = 0, isTree = 0, draftD = 0;

            double tStep0 = now_ms();
            inBatch[0] = curTok;
            parent[0] = -1;
            depth[0] = 0u;
            ancMask[0] = 1u;

            uint32_t wSlots[8];
            int wi = 0;
            for (int s = 0; s < RING_SLOTS && wi < 8; s++) {
                if (s != activeSlot) wSlots[wi++] = (uint32_t)s;
            }
            uint32_t outT[8] = {0};
            uint32_t savedTarget = 0xFFFFFFFFu;
            int fusedRan = 0;

            int maxAllowedD = (MAX_B > 1) ? (MAX_B - 1) : 0;
            if (maxAllowedD > rem) maxAllowedD = rem;

            if (ctx->cfg.useNgram && (ctx->cfg.mode > 0 || !HAS_MTP) && maxAllowedD > 0) {
                int maxNg = ctx->cfg.pldMaxD;
                if (maxNg <= 0 || maxNg > maxAllowedD) maxNg = maxAllowedD;
                uint32_t ngDraft[8];
                int matchN = 0;
                int ngCnt = pld_lookup(&ctx->pldIdx, hist, hLen, ngDraft, maxNg,
                                       ctx->cfg.pldMinN, HAS_MTP ? 1 : 0, &matchN);
                if (ngCnt > 0) {
                    usedNg = 1;
                    res.ngProp += ngCnt;
                    for (int k = 0; k < ngCnt; k++) {
                        inBatch[1 + k] = ngDraft[k];
                        parent[1 + k]  = k;
                        depth[1 + k]   = (uint32_t)(1 + k);
                        ancMask[1 + k] = (1u << (2 + k)) - 1u;
                    }
                    B = (uint32_t)(1 + ngCnt);
                    savedTarget = (uint32_t)ngCnt;
                }
            }

            if (!usedNg && ctx->cfg.mode == MODE_DRAFT && ctx->hasDraftClient && maxAllowedD > 0) {
                int d = (ctx->cfg.draftDepth > 0) ? ctx->cfg.draftDepth : 3;
                if (d > maxAllowedD) d = maxAllowedD;
                double tm0 = now_ms();
                uint32_t dToks[8];
                int got = ctx->draftClient.proposeFn(
                    ctx->draftClient.draftHandle, curTok, curPos, (uint32_t)d, dToks);
                res.mtpMs += (now_ms() - tm0);
                if (got > 0) {
                    if (got > maxAllowedD) got = maxAllowedD;
                    usedDraft = 1;
                    draftD = got;
                    for (int k = 0; k < got; k++) {
                        inBatch[1 + k] = dToks[k];
                        parent[1 + k]  = k;
                        depth[1 + k]   = (uint32_t)(1 + k);
                        ancMask[1 + k] = (1u << (2 + k)) - 1u;
                    }
                    B = (uint32_t)(1 + got);
                    savedTarget = (uint32_t)got;
                    res.draftProp += got;
                }
            }

#if HAS_MTP
            if (!usedNg && !usedDraft && ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT && ctx->mtp.buf && maxAllowedD > 0) {
                if (mtpKvCatchupCount > 0u) {
                    warmup_mtp_kv_range(ctx, mtpKvCatchupStart, mtpKvCatchupCount, 0u, 0u);
                    mtpKvCatchupCount = 0u;
                }
                double tm0 = now_ms();
                memcpy([ctx->bMtpH contents], lastH64, HIDDEN * 4);
                uint32_t *mToks = (uint32_t *)[ctx->bMtpTok contents];
                Top2Host *mT2   = (Top2Host *)[ctx->bMtpT2 contents];
                mToks[0] = curTok;
                int mode = ctx->cfg.mode;

                if (mode == 1 || mode == 2 || mode == 6) {
                    int d = (mode == 1) ? 3 : ((mode == 2) ? 4 : autoMtpD);
                    if (d > maxAllowedD) d = maxAllowedD;
                    draftD = d;
                    for (int k = 0; k < d; k++) {
                        parent[1 + k]  = k;
                        depth[1 + k]   = (uint32_t)(1 + k);
                        ancMask[1 + k] = (1u << (2 + k)) - 1u;
                    }
                    B = (uint32_t)(1 + d);
                    savedTarget = (uint32_t)d;
                    res.draftProp += d;

                    if (ctx->dumpPairFile == NULL) {
                        /* C1: 1-CB Fused Commit48L + MTP(d) + Verify(B) (zero mid-step CPU sync!) */
                        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (pendingCommit.active) {
                            encode_commit_delta_path(ctx, enc, pendingCommit.mAct, pendingCommit.mScr,
                                                     pendingCommit.path, pendingCommit.pathLen);
                            pendingCommit.active = 0;
                        }
                        for (int k = 0; k < d; k++) {
                            encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, curPos - 1u + (uint32_t)k, curPos, 1,
                                            (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
                        }
                        encode_main_tree_layers_target(ctx, enc, ctx->bMtpTok, 0u, B, curPos,
                                                       activeSlot, activeMSlot, wSlots, parent, depth, ancMask,
                                                       1, useExactLm, savedTarget);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        for (int k = 0; k < d; k++) inBatch[1 + k] = mToks[1 + k];
                        const uint32_t *bestRes = (const uint32_t *)[ctx->bBestTok contents];
                        for (uint32_t b = 0; b < B; b++) outT[b] = bestRes[b];
                        double totMs = now_ms() - tm0;
                        res.verMs += totMs;
                        res.verSteps++;
                        fusedRan = 1;
                    } else {
                        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (pendingCommit.active) {
                            encode_commit_delta_path(ctx, enc, pendingCommit.mAct, pendingCommit.mScr,
                                                     pendingCommit.path, pendingCommit.pathLen);
                            pendingCommit.active = 0;
                        }
                        for (int k = 0; k < d; k++) {
                            encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, curPos - 1u + (uint32_t)k, curPos, 1,
                                            (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        for (int k = 0; k < d; k++) inBatch[1 + k] = mToks[1 + k];
                        res.mtpMs += (now_ms() - tm0);
                    }
                } else if (mode == 3) {
                    /* Lever B: 1-CB Post-MTP3 Dinkelbach depth selection (B in {1, 2, 3, 4}) + predicted mSaveTarget */
                    int probeD = (ctx->cfg.adaptMaxD < maxAllowedD) ? ctx->cfg.adaptMaxD : maxAllowedD;
                    if (probeD > 3) probeD = 3;
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (pendingCommit.active) {
                        encode_commit_delta_path(ctx, enc, pendingCommit.mAct, pendingCommit.mScr,
                                                 pendingCommit.path, pendingCommit.pathLen);
                        pendingCommit.active = 0;
                    }
                    for (int k = 0; k < probeD; k++) {
                        encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, curPos - 1u + (uint32_t)k, curPos, 1,
                                        (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    int d = adaptive_select_depth(mT2, probeD, req->doSample ? req->temperature : 0.0f,
                                                  adaptRateEma, &savedTarget);
                    if (d > maxAllowedD) d = maxAllowedD;
                    for (int k = 0; k < d; k++) {
                        inBatch[1 + k] = mToks[1 + k];
                        parent[1 + k]  = k;
                        depth[1 + k]   = (uint32_t)(1 + k);
                        ancMask[1 + k] = (1u << (2 + k)) - 1u;
                    }
                    draftD = d;
                    B = (uint32_t)(1 + d);
                    res.draftProp += d;
                    res.mtpMs += (now_ms() - tm0);
                } else if (mode == 4 && maxAllowedD >= 5) {
                    isTree = 1;
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (pendingCommit.active) {
                        encode_commit_delta_path(ctx, enc, pendingCommit.mAct, pendingCommit.mScr,
                                                 pendingCommit.path, pendingCommit.pathLen);
                        pendingCommit.active = 0;
                    }
                    encode_mtp_pass(ctx, enc, 0, 1, 0, curPos - 1u, curPos, 1, 4, 8, 0, 0, 0);
                    encode_mtp_pass(ctx, enc, 4, 2, 1, curPos, curPos, 1, 12, (size_t)-1,
                                    sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
                    encode_mtp_pass(ctx, enc, 12, 1, 0, curPos + 1u, curPos, 1, 20, (size_t)-1,
                                    3 * sizeof(Top2Host), 0, 0);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    inBatch[1] = mToks[1]; parent[1] = 0; depth[1] = 1; ancMask[1] = 0x03u;
                    inBatch[2] = mToks[3]; parent[2] = 1; depth[2] = 2; ancMask[2] = 0x07u;
                    inBatch[3] = mToks[5]; parent[3] = 2; depth[3] = 3; ancMask[3] = 0x0Fu;
                    inBatch[4] = mToks[2]; parent[4] = 0; depth[4] = 1; ancMask[4] = 0x11u;
                    inBatch[5] = mToks[4]; parent[5] = 4; depth[5] = 2; ancMask[5] = 0x31u;
                    B = 6u;
                    res.draftProp += 5;
                    res.mtpMs += (now_ms() - tm0);
                } else if (mode == 5 && maxAllowedD >= 7) {
                    isTree = 1;
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (pendingCommit.active) {
                        encode_commit_delta_path(ctx, enc, pendingCommit.mAct, pendingCommit.mScr,
                                                 pendingCommit.path, pendingCommit.pathLen);
                        pendingCommit.active = 0;
                    }
                    encode_mtp_pass(ctx, enc, 0,  1, 0, curPos - 1u, curPos, 1, 4, 8, 0, 0, 0);
                    encode_mtp_pass(ctx, enc, 4,  2, 1, curPos,      curPos, 1, 12, (size_t)-1,
                                    sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
                    encode_mtp_pass(ctx, enc, 12, 2, 0, curPos + 1u, curPos, 1, 20, (size_t)-1,
                                    3 * sizeof(Top2Host), 24, 4 * sizeof(Top2Host));
                    encode_mtp_pass(ctx, enc, 20, 1, 0, curPos + 2u, curPos, 1, 28, (size_t)-1,
                                    5 * sizeof(Top2Host), 0, 0);
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    inBatch[1] = mToks[1]; parent[1] = 0; depth[1] = 1; ancMask[1] = 0x03u;
                    inBatch[2] = mToks[3]; parent[2] = 1; depth[2] = 2; ancMask[2] = 0x07u;
                    inBatch[3] = mToks[5]; parent[3] = 2; depth[3] = 3; ancMask[3] = 0x0Fu;
                    inBatch[4] = mToks[7]; parent[4] = 3; depth[4] = 4; ancMask[4] = 0x1Fu;
                    inBatch[5] = mToks[2]; parent[5] = 0; depth[5] = 1; ancMask[5] = 0x21u;
                    inBatch[6] = mToks[4]; parent[6] = 5; depth[6] = 2; ancMask[6] = 0x61u;
                    inBatch[7] = mToks[6]; parent[7] = 6; depth[7] = 3; ancMask[7] = 0xE1u;
                    B = 8u;
                    res.draftProp += 7;
                    res.mtpMs += (now_ms() - tm0);
                } else {
                    int d = (maxAllowedD > 3) ? 3 : maxAllowedD;
                    draftD = d;
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (pendingCommit.active) {
                        encode_commit_delta_path(ctx, enc, pendingCommit.mAct, pendingCommit.mScr,
                                                 pendingCommit.path, pendingCommit.pathLen);
                        pendingCommit.active = 0;
                    }
                    for (int k = 0; k < d; k++) {
                        encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, curPos - 1u + (uint32_t)k, curPos, 1,
                                        (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    for (int k = 0; k < d; k++) {
                        inBatch[1 + k] = mToks[1 + k];
                        parent[1 + k]  = k;
                        depth[1 + k]   = (uint32_t)(1 + k);
                        ancMask[1 + k] = (1u << (2 + k)) - 1u;
                    }
                    B = (uint32_t)(1 + d);
                    savedTarget = (uint32_t)d;
                    res.draftProp += d;
                    res.mtpMs += (now_ms() - tm0);
                }
            }
#endif

            if (!fusedRan) {
                double tv0 = now_ms();
                run_main_tree_target(ctx, inBatch, B, curPos, activeSlot, activeMSlot,
                                     wSlots, parent, depth, ancMask, outT, 1, useExactLm,
                                     &pendingCommit, savedTarget);
                res.verMs += (now_ms() - tv0);
                res.verSteps++;
            }

            uint32_t path[8];
            int pathLen = 1;
            path[0] = 0u;
            uint32_t curNode = 0u;
            uint32_t bonusTok = 0u;
            const float *exactLogits = (const float *)[ctx->bExactSc contents];
            while (1) {
                uint32_t pred = (req->doSample && useExactLm)
                    ? sample_from_logits(exactLogits + (size_t)curNode * VOCAB, VOCAB,
                                         req->temperature, req->topP, req->topK, &rngState, ctx->sampleCandBuf)
                    : outT[curNode];
                int nextN = -1;
                for (uint32_t c = curNode + 1u; c < B; c++) {
                    if (parent[c] == (int32_t)curNode && inBatch[c] == pred) {
                        nextN = (int)c;
                        break;
                    }
                }
                if (nextN < 0) {
                    bonusTok = pred;
                    break;
                }
                path[pathLen++] = (uint32_t)nextN;
                curNode = (uint32_t)nextN;
            }

            int acc = pathLen - 1;
            int emitAcc = acc;
            for (int k = 1; k <= acc; k++) {
                if (res.numGenerated + (k - 1) >= req->maxTokens) {
                    emitAcc = k - 1;
                    break;
                }
                if (is_stop_token(inBatch[path[k]], req->stopTokens, req->numStopTokens)) {
                    emitAcc = k;
                    break;
                }
            }
            if (emitAcc < acc) {
                acc = emitAcc;
                pathLen = 1 + acc;
                curNode = path[acc];
            }

            int tookAlt = (isTree && acc > 0 && path[1] != 1u);
            if (tookAlt) {
                res.altWins++;
                compact_alt_kv_caches(ctx, curPos, path, acc);
            }
            if (usedNg) {
                res.ngAcc += acc;
            } else {
                res.draftAcc += acc;
                if (ctx->cfg.mode == 6 && draftD > 0) {
                    int maxAutoD = (MAX_B > 1) ? ((MAX_B - 1 < 5) ? (MAX_B - 1) : 5) : 0;
                    if (acc == draftD && autoMtpD < maxAutoD) autoMtpD++;
                    else if (acc <= 1 && autoMtpD > 2) autoMtpD--;
                }
            }

            activeSlot = (int)wSlots[curNode];
            int hasBr = 0;
            for (uint32_t bi = 1; bi < B; bi++) {
                if (parent[bi] != (int32_t)(bi - 1u)) hasBr = 1;
            }
            uint32_t effSavedTarget = (ctx->cfg.useDeltaWy && !hasBr && savedTarget < B) ? savedTarget : ((B == 1u || hasBr) ? 0u : (B - 1u));
            int skipCommit = (B == 1u) || (!hasBr && (uint32_t)acc == effSavedTarget) || (hasBr && pathLen == 1);
            if (skipCommit) {
                activeMSlot = 1 - activeMSlot;
            } else {
                /* Defer DeltaNet M commit to fuse into next MTP draft (or next verify) CB! */
                pendingCommit.active = 1;
                pendingCommit.mAct = activeMSlot;
                pendingCommit.mScr = 1 - activeMSlot;
                pendingCommit.pathLen = pathLen;
                for (int pi = 0; pi < pathLen; pi++) pendingCommit.path[pi] = path[pi];
                activeMSlot = 1 - activeMSlot;
                res.commitSteps++;
            }
            res.bHist[(B <= 8u) ? (B - 1u) : 7u]++;

            int prevHLen = hLen;
            for (int k = 1; k <= acc && res.numGenerated < req->maxTokens && !stopped; k++) {
                uint32_t t = inBatch[path[k]];
                if (is_stop_token(t, req->stopTokens, req->numStopTokens)) {
                    stopped = 1;
                    res.finishReason = "stop";
                    break;
                }
                if (req->outTokens) req->outTokens[res.numGenerated] = t;
                if (req->onToken) req->onToken(t, req->onTokenUser);
                res.numGenerated++;
                if ((uint32_t)hLen < maxCtx) hist[hLen++] = t;
            }
            if (!stopped && res.numGenerated < req->maxTokens) {
                if (is_stop_token(bonusTok, req->stopTokens, req->numStopTokens)) {
                    stopped = 1;
                    res.finishReason = "stop";
                } else {
                    if (req->outTokens) req->outTokens[res.numGenerated] = bonusTok;
                    if (req->onToken) req->onToken(bonusTok, req->onTokenUser);
                    res.numGenerated++;
                    if ((uint32_t)hLen < maxCtx) hist[hLen++] = bonusTok;
                }
            }
            if (hLen > prevHLen) {
                pld_push_range(&ctx->pldIdx, hist, prevHLen, hLen);
            }
            if (ctx->hasDraftClient && ctx->cfg.mode == MODE_DRAFT) {
                if (usedDraft) {
                    ctx->draftClient.commitFn(ctx->draftClient.draftHandle, acc, curPos + (uint32_t)(1 + acc));
                } else if (!stopped && res.numGenerated < req->maxTokens) {
                    uint32_t feedToks[8];
                    for (int k = 0; k <= acc && k < 8; k++) feedToks[k] = inBatch[path[k]];
                    double tm0 = now_ms();
                    ctx->draftClient.feedFn(ctx->draftClient.draftHandle, feedToks, (uint32_t)(1 + acc), curPos);
                    res.mtpMs += (now_ms() - tm0);
                }
            }
#if HAS_MTP
            if (usedNg && ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT && ctx->mtp.buf && curPos >= 1u) {
                uint32_t addCnt = (uint32_t)(1 + acc);
                if (mtpKvCatchupCount == 0u) mtpKvCatchupStart = curPos - 1u;
                ensure_warm_buffers(ctx, mtpKvCatchupCount + addCnt);
                float *wH = (float *)[ctx->bWarmH contents];
                uint32_t *wT = (uint32_t *)[ctx->bWarmTok contents];
                const float *bHPtr = (const float *)[ctx->bH contents];
                memcpy(wH + (size_t)mtpKvCatchupCount * HIDDEN, lastH64, HIDDEN * 4);
                wT[mtpKvCatchupCount] = inBatch[0];
                for (int j = 1; j <= acc; j++) {
                    memcpy(wH + (size_t)(mtpKvCatchupCount + (uint32_t)j) * HIDDEN,
                           bHPtr + (size_t)path[j - 1] * HIDDEN, HIDDEN * 4);
                    wT[mtpKvCatchupCount + (uint32_t)j] = inBatch[path[j]];
                }
                mtpKvCatchupCount += addCnt;
            }
#endif
            double stepMs = now_ms() - tStep0;
            if (stepMs > 1.0) {
                adaptRateEma = 0.90 * adaptRateEma + 0.10 * ((double)(1 + acc) / stepMs);
            }
            memcpy(lastH64, (const float *)[ctx->bH contents] + (size_t)curNode * HIDDEN, HIDDEN * 4);

            if (curPos + (uint32_t)(1 + acc) <= maxCtx) {
                for (int k = 0; k <= acc; k++) {
                    ctx->liveTokens[curPos + (uint32_t)k] = inBatch[path[k]];
                }
                ctx->liveLen = curPos + (uint32_t)(1 + acc);
                ctx->liveSlot = activeSlot;
                ctx->liveMSlot = activeMSlot;
                memcpy(ctx->liveLastH, lastH64, HIDDEN * sizeof(float));
            } else {
                ctx->liveLen = 0u;
            }

            curTok = bonusTok;
            curPos += (uint32_t)(1 + acc);
        }
    }

    flush_pending_delta_commit(ctx, &pendingCommit);
    res.decodeMs = now_ms() - tDec0;
    res.rngState = rngState;
    return res;
}
