#include "forward_pass.h"
#include "layer_dispatch.h"
#include "layer_ops.h"
#include "metal_runtime.h"
#include "mtp_engine.h"
#include "trace.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Catch-up staging only: at most MAX_B tokens accumulate between steps. The prompt-sized
 * hidden staging used by the old post-prefill warmup was removed in F6-T06. */
static void ensure_warm_buffers(EngineContext *ctx, uint32_t needLen) {
    if (needLen <= ctx->warmCap && ctx->bWarmH) return;
    uint32_t newCap = ((needLen + 63u) / 64u) * 64u;
    if (newCap < 64u) newCap = 64u;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    ctx->bWarmH = [ctx->dev newBufferWithLength:(size_t)newCap * HIDDEN * 4 options:opts];
    ctx->warmCap = newCap;
}

static void compact_alt_kv_caches(EngineContext *ctx, uint32_t curPos, const uint32_t *path,
                                  int acc) {
    uint32_t maxCtx = ctx->cfg.maxCtx;
#if MODEL_KV_INT8
    const size_t kvElem = 1u;
#else
    const size_t kvElem = sizeof(__fp16);
#endif
    for (int ai = 0; ai < NUM_FULL_ATTN_LAYERS; ai++) {
#if MODEL_KV_INT8
        char *kc = (char *)[ctx->bufKCache[ai] contents];
        char *vc = (char *)[ctx->bufVCache[ai] contents];
        float *ks = (float *)[ctx->bufKScale[ai] contents];
        float *vs = (float *)[ctx->bufVScale[ai] contents];
#else
        __fp16 *kc = (__fp16 *)[ctx->bufKCache[ai] contents];
        __fp16 *vc = (__fp16 *)[ctx->bufVCache[ai] contents];
#endif
        for (int kh = 0; kh < ATTN_KVH; kh++) {
            size_t base = (size_t)kh * maxCtx * ATTN_HD;
            for (int k = 1; k <= acc; k++) {
                uint32_t srcPos = curPos + path[k];
                uint32_t dstPos = curPos + (uint32_t)k;
                size_t srcSlot = base + (size_t)srcPos * ATTN_HD;
                size_t dstSlot = base + (size_t)dstPos * ATTN_HD;
                memcpy(kc + dstSlot, kc + srcSlot, ATTN_HD * kvElem);
                memcpy(vc + dstSlot, vc + srcSlot, ATTN_HD * kvElem);
#if MODEL_KV_INT8
                ks[(size_t)kh * maxCtx + dstPos] = ks[(size_t)kh * maxCtx + srcPos];
                vs[(size_t)kh * maxCtx + dstPos] = vs[(size_t)kh * maxCtx + srcPos];
#endif
            }
        }
    }
#if HAS_MTP
#if MODEL_KV_INT8
    char *km = (char *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
    char *vm = (char *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
    char *ka = (char *)[ctx->bufKCache[MTP_KV_ALT_IDX] contents];
    char *va = (char *)[ctx->bufVCache[MTP_KV_ALT_IDX] contents];
    float *kms = (float *)[ctx->bufKScale[MTP_KV_MAIN_IDX] contents];
    float *vms = (float *)[ctx->bufVScale[MTP_KV_MAIN_IDX] contents];
    float *kas = (float *)[ctx->bufKScale[MTP_KV_ALT_IDX] contents];
    float *vas = (float *)[ctx->bufVScale[MTP_KV_ALT_IDX] contents];
#else
    __fp16 *km = (__fp16 *)[ctx->bufKCache[MTP_KV_MAIN_IDX] contents];
    __fp16 *vm = (__fp16 *)[ctx->bufVCache[MTP_KV_MAIN_IDX] contents];
    __fp16 *ka = (__fp16 *)[ctx->bufKCache[MTP_KV_ALT_IDX] contents];
    __fp16 *va = (__fp16 *)[ctx->bufVCache[MTP_KV_ALT_IDX] contents];
#endif
    for (int kh = 0; kh < ATTN_KVH; kh++) {
        size_t base = (size_t)kh * maxCtx * ATTN_HD;
        for (int k = 0; k < acc; k++) {
            uint32_t sl = curPos + (uint32_t)k + ctx->mtp.ropeOffset;
            memcpy(km + base + (size_t)sl * ATTN_HD, ka + base + (size_t)sl * ATTN_HD,
                   ATTN_HD * kvElem);
            memcpy(vm + base + (size_t)sl * ATTN_HD, va + base + (size_t)sl * ATTN_HD,
                   ATTN_HD * kvElem);
#if MODEL_KV_INT8
            kms[(size_t)kh * maxCtx + sl] = kas[(size_t)kh * maxCtx + sl];
            vms[(size_t)kh * maxCtx + sl] = vas[(size_t)kh * maxCtx + sl];
#endif
        }
    }
#endif
}

static void flush_mtp_catchup(EngineContext *ctx) {
#if HAS_MTP
    if (ctx->mtpKvCatchupCount > 0u && ctx->mtp.buf) {
        warmup_mtp_kv_range(ctx, ctx->mtpKvCatchupStart, ctx->mtpKvCatchupCount, 0u, 0u);
    }
    ctx->mtpKvCatchupCount = 0u;
#endif
}

int metal_prefill(EngineState *st, const PrefillRequest *req, PrefillResult *out) {
    if (!st || !st->backend || !req || !out) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (req->endPos <= req->startPos) return -1;
    uint32_t matchLen = req->matchLen;
    int activeSlot = req->activeSlot, activeMSlot = req->activeMSlot;
    uint32_t pred = 0u;
    uint32_t lastB = 0u;
    run_prefill_segment(ctx, req->tokens, req->startPos, req->endPos, matchLen,
                        req->prevLastH, &activeSlot, &activeMSlot, req->doLmHeadAtEnd,
                        req->useExactLm, &lastB, &pred);
    memset(out, 0, sizeof(*out));
    out->activeSlot = activeSlot;
    out->activeMSlot = activeMSlot;
    out->hasPred = req->doLmHeadAtEnd ? 1 : 0;
    out->predTok = pred;
    if (lastB == 0u) lastB = 1u;
    const float *hBuf = (const float *)[ctx->bH contents];
    memcpy(out->lastH, hBuf + (size_t)(lastB - 1u) * HIDDEN, HIDDEN * sizeof(float));
    if (req->useExactLm && req->doLmHeadAtEnd) {
        out->logitsValid = 1;
        out->logits = (const float *)[ctx->bExactSc contents];
    }
    return 0;
}

static void fill_tree_result(EngineContext *ctx, TreeResult *out) {
    const uint32_t *best = (const uint32_t *)[ctx->bBestTok contents];
    for (uint32_t b = 0; b < out->B && b < MAX_B; b++) out->outT[b] = best[b];
    out->hidden = (const float *)[ctx->bH contents];
    out->logits = (const float *)[ctx->bExactSc contents];
}

int metal_forward_tree(EngineState *st, const TreeRequest *req, TreeResult *out) {
    if (!st || !st->backend || !req || !out) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    memset(out, 0, sizeof(*out));
    uint32_t B = req->B;
    int32_t parent[MAX_B];
    uint32_t depth[MAX_B], ancMask[MAX_B];
    uint32_t inBatch[MAX_B];
    for (int i = 0; i < MAX_B; i++) {
        parent[i] = -1;
        depth[i] = 0;
        ancMask[i] = 1u;
        inBatch[i] = 0;
    }
    if (req->source == TREE_SOURCE_MTP_LINEAR) {
#if HAS_MTP
        uint32_t d = req->mtpDepth;
        if (d == 0u || d >= MAX_B) return -1;
        B = 1u + d;
        flush_mtp_catchup(ctx);
        inBatch[0] = req->curTok;
        uint32_t *mToks = (uint32_t *)[ctx->bMtpTok contents];
        mToks[0] = req->curTok;
        if (req->lastH) memcpy([ctx->bMtpH contents], req->lastH, HIDDEN * 4);
        for (uint32_t k = 0; k < d; k++) {
            parent[1 + k] = (int32_t)k;
            depth[1 + k] = 1u + k;
            ancMask[1 + k] = (1u << (2u + k)) - 1u;
        }
        if (ctx->dumpPairFile == NULL) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (ctx->pending.active) {
                encode_commit_delta_path(ctx, enc, ctx->pending.mAct, ctx->pending.mScr,
                                         ctx->pending.path, ctx->pending.pathLen);
                ctx->pending.active = 0;
            }
            for (uint32_t k = 0; k < d; k++) {
                encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0,
                                req->curPos - 1u + (uint32_t)k, req->curPos, 1,
                                (size_t)(k + 1u) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0,
                                0);
            }
            encode_main_tree_layers_target(ctx, enc, ctx->bMtpTok, 0u, B, req->curPos,
                                           req->activeSlot, req->activeMSlot, req->workSlots,
                                           parent, depth, ancMask, 1, req->useExactLm,
                                           req->mSaveTarget);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint32_t *mToks = (const uint32_t *)[ctx->bMtpTok contents];
            for (uint32_t k = 0; k < d; k++) inBatch[1 + k] = mToks[1 + k];
        } else {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (ctx->pending.active) {
                encode_commit_delta_path(ctx, enc, ctx->pending.mAct, ctx->pending.mScr,
                                         ctx->pending.path, ctx->pending.pathLen);
                ctx->pending.active = 0;
            }
            for (uint32_t k = 0; k < d; k++) {
                encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0,
                                req->curPos - 1u + (uint32_t)k, req->curPos, 1,
                                (size_t)(k + 1u) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0,
                                0);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const uint32_t *mToks = (const uint32_t *)[ctx->bMtpTok contents];
            for (uint32_t k = 0; k < d; k++) inBatch[1 + k] = mToks[1 + k];
            run_main_tree_target(ctx, inBatch, B, req->curPos, req->activeSlot, req->activeMSlot,
                                 req->workSlots, parent, depth, ancMask, out->outT, 1,
                                 req->useExactLm, &ctx->pending, req->mSaveTarget);
        }
#else
        return -1;
#endif
    } else {
        if (!req->inBatch || !req->parent || !req->depth || !req->ancMask) return -1;
        if (B == 0u || B > MAX_B) return -1;
        memcpy(inBatch, req->inBatch, (size_t)B * sizeof(uint32_t));
        memcpy(parent, req->parent, (size_t)B * sizeof(int32_t));
        memcpy(depth, req->depth, (size_t)B * sizeof(uint32_t));
        memcpy(ancMask, req->ancMask, (size_t)B * sizeof(uint32_t));
        run_main_tree_target(ctx, inBatch, B, req->curPos, req->activeSlot, req->activeMSlot,
                             req->workSlots, parent, depth, ancMask, out->outT, req->doLmHead,
                             req->useExactLm, &ctx->pending, req->mSaveTarget);
    }
    out->B = B;
    if (req->source != TREE_SOURCE_MTP_LINEAR) {
        memcpy(out->inBatch, inBatch, (size_t)B * sizeof(uint32_t));
        memcpy(out->parent, parent, (size_t)B * sizeof(int32_t));
        memcpy(out->depth, depth, (size_t)B * sizeof(uint32_t));
        memcpy(out->ancMask, ancMask, (size_t)B * sizeof(uint32_t));
        if (req->doLmHead) fill_tree_result(ctx, out);
    } else {
        memcpy(out->inBatch, inBatch, (size_t)B * sizeof(uint32_t));
        memcpy(out->parent, parent, (size_t)B * sizeof(int32_t));
        memcpy(out->depth, depth, (size_t)B * sizeof(uint32_t));
        memcpy(out->ancMask, ancMask, (size_t)B * sizeof(uint32_t));
#if HAS_MTP
        fill_tree_result(ctx, out);
#endif
    }
    if (req->useExactLm && req->doLmHead) out->logitsValid = 1;
    else out->logits = NULL;
    return 0;
}

int metal_mtp_draft(EngineState *st, const MtpDraftRequest *req, MtpDraftResult *out) {
    if (!st || !st->backend || !req || !out) return -1;
#if HAS_MTP
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->mtp.buf || !req->lastH) return -1;
    flush_mtp_catchup(ctx);
    memset(out, 0, sizeof(*out));
    memcpy([ctx->bMtpH contents], req->lastH, HIDDEN * 4);
    uint32_t *mToks = (uint32_t *)[ctx->bMtpTok contents];
    Top2Host *mT2 = (Top2Host *)[ctx->bMtpT2 contents];
    mToks[0] = req->curTok;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (ctx->pending.active) {
        encode_commit_delta_path(ctx, enc, ctx->pending.mAct, ctx->pending.mScr,
                                 ctx->pending.path, ctx->pending.pathLen);
        ctx->pending.active = 0;
    }
    if (req->depth == 5u) {
        encode_mtp_pass(ctx, enc, 0, 1, 0, req->curPos - 1u, req->curPos, 1, 4, 8, 0, 0, 0);
        encode_mtp_pass(ctx, enc, 4, 2, 1, req->curPos, req->curPos, 1, 12, (size_t)-1,
                        sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
        encode_mtp_pass(ctx, enc, 12, 1, 0, req->curPos + 1u, req->curPos, 1, 20, (size_t)-1,
                        3 * sizeof(Top2Host), 0, 0);
    } else if (req->depth == 7u) {
        encode_mtp_pass(ctx, enc, 0, 1, 0, req->curPos - 1u, req->curPos, 1, 4, 8, 0, 0, 0);
        encode_mtp_pass(ctx, enc, 4, 2, 1, req->curPos, req->curPos, 1, 12, (size_t)-1,
                        sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
        encode_mtp_pass(ctx, enc, 12, 2, 0, req->curPos + 1u, req->curPos, 1, 20, (size_t)-1,
                        3 * sizeof(Top2Host), 24, 4 * sizeof(Top2Host));
        encode_mtp_pass(ctx, enc, 20, 1, 0, req->curPos + 2u, req->curPos, 1, 28, (size_t)-1,
                        5 * sizeof(Top2Host), 0, 0);
    } else {
        for (uint32_t k = 0; k < req->depth; k++) {
            encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, req->curPos - 1u + k, req->curPos, 1,
                            (size_t)(k + 1u) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
        }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (req->depth == 5u) {
        out->tokens[0] = mToks[1];
        out->tokens[1] = mToks[2];
        out->tokens[2] = mToks[3];
        out->tokens[3] = mToks[4];
        out->tokens[4] = mToks[5];
        out->count = 5u;
    } else if (req->depth == 7u) {
        for (int i = 0; i < 7; i++) out->tokens[i] = mToks[1 + i];
        out->count = 7u;
    } else {
        for (uint32_t k = 0; k < req->depth && k < MAX_B; k++) out->tokens[k] = mToks[1 + k];
        out->count = req->depth;
        out->hasTop2 = 1;
        for (int k = 0; k < 3; k++) out->top2[k] = mT2[k];
    }
    (void)mT2;
    return 0;
#else
    (void)req;
    (void)out;
    fprintf(stderr, "ERROR: MTP draft is not available for this model\n");
    return -1;
#endif
}

int metal_commit_delta(EngineState *st, const CommitRequest *req) {
    if (!st || !st->backend || !req) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (req->altWon && req->pathLen > 1) {
        compact_alt_kv_caches(ctx, req->curPos, req->path, req->pathLen - 1);
    }
    if (req->record) {
        ctx->pending.active = 1;
        ctx->pending.mAct = req->mAct;
        ctx->pending.mScr = req->mScr;
        ctx->pending.pathLen = req->pathLen;
        for (int i = 0; i < req->pathLen && i < MAX_B; i++) ctx->pending.path[i] = req->path[i];
    }
    if (req->flush) flush_pending_delta_commit(ctx, &ctx->pending);
    return 0;
}

int metal_warmup_mtp(EngineState *st, const MtpWarmupRequest *req) {
    if (!st || !st->backend || !req) return -1;
#if HAS_MTP
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->mtp.buf) return 0;
    if (req->count > ctx->warmCap || req->warmTokStartIdx + req->count > ctx->prefillCap + 1u) {
        fprintf(stderr,
                "WARN: metal_warmup_mtp ignored (count=%u exceeds staging buffers; prefill now "
                "warms MTP inline)\n",
                req->count);
        return 0;
    }
    warmup_mtp_kv_range(ctx, req->startPos, req->count, req->warmHStartIdx,
                        req->warmTokStartIdx);
    return 0;
#else
    (void)req;
    return 0;
#endif
}

int metal_mtp_catchup(EngineState *st, const MtpCatchupRequest *req) {
    if (!st || !st->backend || !req) return -1;
#if HAS_MTP
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->mtp.buf) return 0;
    uint32_t addCnt = (uint32_t)(1 + req->acc);
    if (ctx->mtpKvCatchupCount == 0u) ctx->mtpKvCatchupStart = req->startPos;
    ensure_warm_buffers(ctx, ctx->mtpKvCatchupCount + addCnt);
    float *wH = (float *)[ctx->bWarmH contents];
    uint32_t *wT = (uint32_t *)[ctx->bWarmTok contents];
    const float *bHPtr = (const float *)[ctx->bH contents];
    memcpy(wH + (size_t)ctx->mtpKvCatchupCount * HIDDEN, req->lastH, HIDDEN * 4);
    wT[ctx->mtpKvCatchupCount] = req->inBatch[0];
    for (int j = 1; j <= req->acc; j++) {
        memcpy(wH + (size_t)(ctx->mtpKvCatchupCount + (uint32_t)j) * HIDDEN,
               bHPtr + (size_t)req->path[j - 1] * HIDDEN, HIDDEN * 4);
        wT[ctx->mtpKvCatchupCount + (uint32_t)j] = req->inBatch[req->path[j]];
    }
    ctx->mtpKvCatchupCount += addCnt;
    return 0;
#else
    (void)req;
    return 0;
#endif
}
