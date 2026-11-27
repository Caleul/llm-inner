#include "layer_dispatch.h"
#include "layer_ops.h"
#include "utils.h"
#include <string.h>

void encode_commit_delta_path(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    int mAct,
    int mScr,
    const uint32_t *path,
    int pathLen
) {
#if HAS_DELTANET
    CommitMetaHost cm;
    memset(&cm, 0, sizeof(cm));
    cm.mActiveSlot = (uint32_t)mAct;
    cm.mScratchSlot = (uint32_t)mScr;
    cm.pathLen = (uint32_t)pathLen;
    cm.useM4 = (uint32_t)ctx->cfg.useMitchell;
    for (int i = 0; i < pathLen; i++) cm.path[i] = path[i];

    int useWy = (ctx->cfg.useDeltaWy && pathLen >= 1 && pathLen <= 8) ? 1 : 0;
    [enc setComputePipelineState:(useWy ? ctx->pipe.pDCommitWy : ctx->pipe.pDCommit)];
    for (int l = 0; l < NUM_LAYERS; l++) {
        const LayerPack *L = &ctx->layers[l];
        if (L->kind != 0) continue;
#if ENABLE_CROSS_LAYER_COLLAPSE
        if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
        int di = ctx->deltaIdOf[l];
        [enc setBuffer:ctx->bufRepK offset:(size_t)di * ctx->repKStride atIndex:0];
        [enc setBuffer:ctx->bufRepV offset:(size_t)di * ctx->repVStride atIndex:1];
        [enc setBuffer:ctx->bufRepA offset:(size_t)di * ctx->repABStride atIndex:2];
        [enc setBuffer:ctx->bufRepB offset:(size_t)di * ctx->repABStride atIndex:3];
        if (useWy) {
            [enc setBuffer:ctx->bufAotExpALog[di] offset:0 atIndex:4];
        } else {
            [enc setBuffer:L->buf offset:L->aLogOff atIndex:4];
        }
        [enc setBuffer:L->buf offset:L->dtBiasOff atIndex:5];
        [enc setBuffer:ctx->bufDeltaM[di] offset:0 atIndex:6];
        [enc setBytes:&cm length:sizeof(cm) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    }
#else
    (void)ctx; (void)enc; (void)mAct; (void)mScr; (void)path; (void)pathLen;
#endif
}

void flush_pending_delta_commit(EngineContext *ctx, PendingDeltaCommit *pending) {
    if (!pending || !pending->active) return;
#if HAS_DELTANET
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_commit_delta_path(ctx, enc, pending->mAct, pending->mScr, pending->path, pending->pathLen);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
#else
    (void)ctx;
#endif
    pending->active = 0;
}

#if HAS_DELTANET
void encode_deltanet_ab(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const LayerPack *L,
    uint32_t B,
    uint32_t st
) {
    EnginePipelines *P = &ctx->pipe;
    struct { uint32_t rows, cols, B, stride; } sp = { DELTA_VH, HIDDEN, B, st };
    if (ctx->cfg.useDeltaWy && (HIDDEN & 3u) == 0u) {
        [enc setComputePipelineState:P->pSmallAbFused];
        [enc setBuffer:L->buf offset:L->wAOff atIndex:0];
        [enc setBuffer:L->buf offset:L->wBOff atIndex:1];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
        [enc setBuffer:ctx->bA offset:0 atIndex:3];
        [enc setBuffer:ctx->bB offset:0 atIndex:4];
        [enc setBytes:&sp length:sizeof(sp) atIndex:5];
        uint32_t zTiles = (B + 15u) / 16u;
        [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, 2, zTiles) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:P->pSmallMv];
    [enc setBuffer:L->buf offset:L->wAOff atIndex:0];
    [enc setBuffer:ctx->bXnXT offset:0 atIndex:1];
    [enc setBuffer:ctx->bA offset:0 atIndex:2];
    [enc setBytes:&sp length:sizeof(sp) atIndex:3];
    uint32_t smBg = (B + 7u) / 8u;
    [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, smBg, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setBuffer:L->buf offset:L->wBOff atIndex:0];
    [enc setBuffer:ctx->bB offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, smBg, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void encode_deltanet_rec(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const LayerPack *L,
    int di,
    const TreeMetaHost *tm
) {
    EnginePipelines *P = &ctx->pipe;
    if (tm->isPrefill != 0u && !ctx->cfg.useDeltaWy && tm->B >= 16u) {
        [enc setComputePipelineState:P->pDPrefChunk];
        [enc setBuffer:ctx->bQn offset:0 atIndex:0];
        [enc setBuffer:ctx->bKn offset:0 atIndex:1];
        [enc setBuffer:ctx->bMixed offset:0 atIndex:2];
        [enc setBuffer:ctx->bA offset:0 atIndex:3];
        [enc setBuffer:ctx->bB offset:0 atIndex:4];
        [enc setBuffer:L->buf offset:L->aLogOff atIndex:5];
        [enc setBuffer:L->buf offset:L->dtBiasOff atIndex:6];
        [enc setBuffer:ctx->bufDeltaM[di] offset:0 atIndex:7];
        [enc setBuffer:ctx->bQkv offset:0 atIndex:8];
        [enc setBytes:tm length:sizeof(*tm) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:P->pDPrefNorm];
        [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
        [enc setBuffer:ctx->bZ offset:0 atIndex:1];
        [enc setBuffer:L->buf offset:L->headNormOff atIndex:2];
        [enc setBuffer:ctx->bMixXT offset:0 atIndex:3];
        [enc setBytes:tm length:sizeof(*tm) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, (tm->B + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    int useWy = ctx->cfg.useDeltaWy ? 1 : 0;
    id<MTLComputePipelineState> recPipe =
        useWy ? ((tm->B <= 8u) ? P->pDWyB8 : P->pDWyB16) : P->pDRec;
    [enc setComputePipelineState:recPipe];
    [enc setBuffer:ctx->bQn offset:0 atIndex:0];
    [enc setBuffer:ctx->bKn offset:0 atIndex:1];
    [enc setBuffer:ctx->bMixed offset:0 atIndex:2];
    [enc setBuffer:ctx->bZ offset:0 atIndex:3];
    [enc setBuffer:ctx->bA offset:0 atIndex:4];
    [enc setBuffer:ctx->bB offset:0 atIndex:5];
    if (useWy) {
        [enc setBuffer:ctx->bufAotExpALog[di] offset:0 atIndex:6];
    } else {
        [enc setBuffer:L->buf offset:L->aLogOff atIndex:6];
    }
    [enc setBuffer:L->buf offset:L->dtBiasOff atIndex:7];
    [enc setBuffer:L->buf offset:L->headNormOff atIndex:8];
    [enc setBuffer:ctx->bufDeltaM[di] offset:0 atIndex:9];
    [enc setBuffer:ctx->bMixXT offset:0 atIndex:10];
    [enc setBytes:tm length:sizeof(*tm) atIndex:11];
    [enc setBuffer:ctx->bufRepK offset:(size_t)di * ctx->repKStride atIndex:12];
    [enc setBuffer:ctx->bufRepV offset:(size_t)di * ctx->repVStride atIndex:13];
    [enc setBuffer:ctx->bufRepA offset:(size_t)di * ctx->repABStride atIndex:14];
    [enc setBuffer:ctx->bufRepB offset:(size_t)di * ctx->repABStride atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(DELTA_VH, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}
#endif

void encode_attn_flash(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const LayerPack *L,
    int ai,
    const AttnTreeHost *ap
) {
    EnginePipelines *P = &ctx->pipe;
    if (ap->linearCausal != 0u && ap->B >= 16u) {
        [enc setComputePipelineState:P->pFlashPref];
        [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
        [enc setBuffer:L->buf offset:L->qNormOff atIndex:1];
        [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:2];
        [enc setBuffer:ctx->bufKCache[ai] offset:0 atIndex:3];
        [enc setBuffer:ctx->bufVCache[ai] offset:0 atIndex:4];
        [enc setBuffer:ctx->bMixXT offset:0 atIndex:5];
        [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:7];
#if MODEL_KV_INT8
        [enc setBuffer:ctx->bufKScale[ai] offset:0 atIndex:8];
        [enc setBuffer:ctx->bufVScale[ai] offset:0 atIndex:9];
#endif
        [enc setBytes:ap length:sizeof(*ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ATTN_QH, (ap->B + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    int useAot = (ctx->cfg.useAotZeroUlp && ctx->bufAotQNorm[ai] != nil) ? 1 : 0;
    if (ap->linearCausal == 0u && ctx->cfg.flashGqa2 && (ATTN_GRP % 2u) == 0u && (ATTN_QH % 2u) == 0u) {
        /* F5-T03: two query heads per TG sharing one KV head, plus optional split-K. */
        AttnSplitP sp;
        uint32_t split = (ctx->cfg.flashSplit >= 1) ? (uint32_t)ctx->cfg.flashSplit : 1u;
        if (split > 8u) split = 8u;
        memset(&sp, 0, sizeof(sp));
        sp.basePos = ap->basePos; sp.maxCtx = ap->maxCtx; sp.B = ap->B; sp.stride = ap->stride;
        sp.useM4 = ap->useM4; sp.splitPos = ap->splitPos; sp.linearCausal = ap->linearCausal; sp.pad0 = ap->pad0;
        for (uint32_t i = 0; i < ap->B && i < MAX_B; i++) {
            sp.depth[i] = ap->depth[i];
            sp.ancMask[i] = ap->ancMask[i];
        }
        sp.split = split;
        sp.flags = (uint32_t)useAot;
        [enc setComputePipelineState:P->pFlashGqa2S];
        [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
        if (useAot) {
            [enc setBuffer:ctx->bufAotQNorm[ai] offset:0 atIndex:1];
        } else {
            [enc setBuffer:L->buf offset:L->qNormOff atIndex:1];
        }
        [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:2];
        [enc setBuffer:ctx->bufKCache[ai] offset:0 atIndex:3];
        [enc setBuffer:ctx->bufVCache[ai] offset:0 atIndex:4];
        [enc setBuffer:ctx->bFlashPart offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:7];
#if MODEL_KV_INT8
        [enc setBuffer:ctx->bufKScale[ai] offset:0 atIndex:8];
        [enc setBuffer:ctx->bufVScale[ai] offset:0 atIndex:9];
#endif
        [enc dispatchThreadgroups:MTLSizeMake(ATTN_QH / 2u, ap->B, (NSUInteger)split)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:P->pFlashMerge2];
        [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
        [enc setBuffer:ctx->bFlashPart offset:0 atIndex:1];
        [enc setBuffer:ctx->bMixXT offset:0 atIndex:2];
        [enc setBytes:&sp length:sizeof(sp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ATTN_QH / 2u, ap->B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [enc setComputePipelineState:(useAot ? P->pFlashAot : P->pFlash)];
    [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
    if (useAot) {
        [enc setBuffer:ctx->bufAotQNorm[ai] offset:0 atIndex:1];
    } else {
        [enc setBuffer:L->buf offset:L->qNormOff atIndex:1];
    }
    [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:2];
    [enc setBuffer:ctx->bufKCache[ai] offset:0 atIndex:3];
    [enc setBuffer:ctx->bufVCache[ai] offset:0 atIndex:4];
    [enc setBuffer:ctx->bMixXT offset:0 atIndex:5];
    [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:7];
#if MODEL_KV_INT8
    [enc setBuffer:ctx->bufKScale[ai] offset:0 atIndex:8];
    [enc setBuffer:ctx->bufVScale[ai] offset:0 atIndex:9];
#endif
    [enc setBytes:ap length:sizeof(*ap) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(ATTN_QH, ap->B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_main_tree_layers_target(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> tokBuf,
    size_t tokOff,
    uint32_t B,
    uint32_t basePos,
    int activeSlot,
    int activeMSlot,
    const uint32_t *workSlots,
    const int32_t *parent,
    const uint32_t *depth,
    const uint32_t *ancMask,
    int doLmHead,
    int useExactLm,
    uint32_t mSaveTarget
) {
    EnginePipelines *P = &ctx->pipe;
    uint32_t st = xt_stride_for_B(B);
    uint32_t uM4 = (uint32_t)ctx->cfg.useMitchell;
    int useEpi = ctx->cfg.useEpilogue ? 1 : 0;
    int isLinearPrefill = (parent == NULL);
    int hasBranch = 0;
    if (!isLinearPrefill) {
        for (uint32_t b = 1; b < B; b++) {
            if (parent[b] != (int32_t)(b - 1u)) hasBranch = 1;
        }
    }

    TreeMetaHost tm;
    memset(&tm, 0, sizeof(tm));
    tm.B = B;
    tm.activeSlot = (uint32_t)activeSlot;
    tm.stride = st;
    tm.useM4 = uM4;
    tm.mActiveSlot = (uint32_t)activeMSlot;
    tm.mScratchSlot = (uint32_t)(1 - activeMSlot);
    tm.mSaveNode0  = (B == 1u || hasBranch) ? 1u : 0u;
    tm.mSaveLast   = (B > 1u && !hasBranch) ? 1u : 0u;
    tm.isPrefill   = isLinearPrefill ? 1u : 0u;
    tm.mSaveTargetPlus1 = (ctx->cfg.useDeltaWy && !isLinearPrefill && !hasBranch && mSaveTarget < B) ? (mSaveTarget + 1u) : 0u;
    if (isLinearPrefill) {
        tm.workSlot[0] = workSlots[0];
    } else {
        for (uint32_t b = 0; b < B; b++) {
            tm.parent[b] = parent[b];
            tm.workSlot[b] = workSlots[b];
        }
    }

    AttnTreeHost ap;
    memset(&ap, 0, sizeof(ap));
    ap.basePos = basePos;
    ap.maxCtx = ctx->cfg.maxCtx;
    ap.B = B;
    ap.stride = st;
    ap.useM4 = uM4;
    ap.linearCausal = isLinearPrefill ? 1u : 0u;
    ap.pad0 = (ctx->cfg.useRopeTable && isLinearPrefill && B >= 16u) ? 1u : 0u;
    if (!isLinearPrefill) {
        for (uint32_t b = 0; b < B; b++) {
            ap.depth[b] = depth[b];
            ap.ancMask[b] = ancMask[b];
        }
    }

    if (ctx->embedQpack) {
        struct { uint32_t bits, rowBytes, levels, B; } qe = {
            ctx->embedBits, ctx->embedRowBytes, ctx->embedLevels, B
        };
        [enc setComputePipelineState:P->pEmbGathQpack];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedDataOff atIndex:0];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedCbOff atIndex:1];
        [enc setBuffer:tokBuf offset:tokOff atIndex:2];
        [enc setBuffer:ctx->bH offset:0 atIndex:3];
        [enc setBytes:&qe length:sizeof(qe) atIndex:4];
    } else if (ctx->embedI8) {
        [enc setComputePipelineState:P->pEmbGathI8];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedDataOff atIndex:0];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedScaleOff atIndex:1];
        [enc setBuffer:tokBuf offset:tokOff atIndex:2];
        [enc setBuffer:ctx->bH offset:0 atIndex:3];
        [enc setBytes:&B length:4 atIndex:4];
    } else {
        [enc setComputePipelineState:P->pEmbGath];
        [enc setBuffer:ctx->bufEmbed offset:0 atIndex:0];
        [enc setBuffer:tokBuf offset:tokOff atIndex:1];
        [enc setBuffer:ctx->bH offset:0 atIndex:2];
        [enc setBytes:&B length:4 atIndex:3];
    }
    [enc dispatchThreadgroups:MTLSizeMake((HIDDEN + 255u) / 256u, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    struct { uint32_t H, stride, B, pad; } np = { HIDDEN, st, B, 0 };
    uint32_t totH = B * HIDDEN;

    for (int l = 0; l < NUM_LAYERS; l++) {
#if ENABLE_CROSS_LAYER_COLLAPSE
        if (metal_layer_is_collapsed(l)) {
            encode_collapsed_pair(ctx, enc, l, B, st);
            l++;
            continue;
        }
#endif
        if (ctx->dumpPairFile && l == ctx->dumpPairLayer) {
            encode_copy_f32(ctx, enc, ctx->bH, ctx->bDumpIn, totH);
            ctx->dumpLastB = B;
        }
        const LayerPack *L = &ctx->layers[l];
        encode_rmsnorm_xt(ctx, enc, ctx->bH, 0, L->buf, L->inNormOff, ctx->bXnXT, HIDDEN, B, st);

        if (L->kind == 0) {
#if HAS_DELTANET
            int di = ctx->deltaIdOf[l];
#if ENABLE_HORIZONTAL_FUSION
            if (B <= 8u) {
                encode_sb512_hsuper2(ctx, enc, L->buf, &L->wQkv, ctx->bQkv, &L->wZ, ctx->bZ, ctx->bXnXT, B);
            } else {
                encode_sb512(ctx, enc, L->buf, &L->wQkv, ctx->bXnXT, ctx->bQkv, B);
                encode_sb512(ctx, enc, L->buf, &L->wZ,   ctx->bXnXT, ctx->bZ,   B);
            }
#else
            encode_sb512(ctx, enc, L->buf, &L->wQkv, ctx->bXnXT, ctx->bQkv, B);
            encode_sb512(ctx, enc, L->buf, &L->wZ,   ctx->bXnXT, ctx->bZ,   B);
#endif

            encode_deltanet_ab(ctx, enc, L, B, st);

            [enc setComputePipelineState:P->pDConv];
            [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
            [enc setBuffer:L->buf offset:L->convWOff atIndex:1];
            [enc setBuffer:ctx->bufDeltaC[di] offset:0 atIndex:2];
            [enc setBuffer:ctx->bMixed offset:0 atIndex:3];
            [enc setBytes:&tm length:sizeof(tm) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((DELTA_QKV + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:P->pDQK];
            [enc setBuffer:ctx->bMixed offset:0 atIndex:0];
            [enc setBuffer:ctx->bQn offset:0 atIndex:1];
            [enc setBuffer:ctx->bKn offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(DELTA_KH, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            encode_deltanet_rec(ctx, enc, L, di, &tm);
#endif
        } else {
            int ai = ctx->attnIdOf[l];
#if ENABLE_HORIZONTAL_FUSION
            if (B <= 8u) {
                encode_sb512_hsuper3(ctx, enc, L->buf, &L->wQ, ctx->bQkv, &L->wK, ctx->bKraw, &L->wV, ctx->bVraw, ctx->bXnXT, B);
            } else {
                encode_sb512(ctx, enc, L->buf, &L->wQ, ctx->bXnXT, ctx->bQkv,  B);
                encode_sb512(ctx, enc, L->buf, &L->wK, ctx->bXnXT, ctx->bKraw, B);
                encode_sb512(ctx, enc, L->buf, &L->wV, ctx->bXnXT, ctx->bVraw, B);
            }
#else
            encode_sb512(ctx, enc, L->buf, &L->wQ, ctx->bXnXT, ctx->bQkv,  B);
            encode_sb512(ctx, enc, L->buf, &L->wK, ctx->bXnXT, ctx->bKraw, B);
            encode_sb512(ctx, enc, L->buf, &L->wV, ctx->bXnXT, ctx->bVraw, B);
#endif

            [enc setComputePipelineState:P->pPrepKV];
            [enc setBuffer:ctx->bKraw offset:0 atIndex:0];
            [enc setBuffer:ctx->bVraw offset:0 atIndex:1];
            [enc setBuffer:L->buf offset:L->kNormOff atIndex:2];
            [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:3];
            [enc setBuffer:ctx->bufKCache[ai] offset:0 atIndex:4];
            [enc setBuffer:ctx->bufVCache[ai] offset:0 atIndex:5];
            [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:7];
#if MODEL_KV_INT8
            [enc setBuffer:ctx->bufKScale[ai] offset:0 atIndex:8];
            [enc setBuffer:ctx->bufVScale[ai] offset:0 atIndex:9];
#endif
            [enc setBytes:&ap length:sizeof(ap) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ATTN_KVH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_attn_flash(ctx, enc, L, ai, &ap);
        }

        if (useEpi) {
            encode_sb512_res(ctx, enc, L->buf, &L->wO, ctx->bMixXT, ctx->bH, ctx->bR, B, st);
            encode_rmsnorm_xt(ctx, enc, ctx->bR, 0, L->buf, L->postNormOff, ctx->bXnXT, HIDDEN, B, st);
            encode_sb512_gate_up_swiglu(ctx, enc, L->buf, &L->wGate, &L->wUp,
                                        ctx->bXnXT, ctx->bActXT, B, st, uM4);
            encode_sb512_res(ctx, enc, L->buf, &L->wDown, ctx->bActXT, ctx->bR, ctx->bH, B, st);
        } else {
            encode_sb512(ctx, enc, L->buf, &L->wO, ctx->bMixXT, ctx->bOout, B);
            encode_res_add_rmsnorm_xt(ctx, enc, ctx->bH, ctx->bOout, L->buf, L->postNormOff,
                                      ctx->bR, ctx->bXnXT, HIDDEN, B, st);

            encode_sb512(ctx, enc, L->buf, &L->wGate, ctx->bXnXT, ctx->bGate, B);
            encode_sb512(ctx, enc, L->buf, &L->wUp,   ctx->bXnXT, ctx->bUp,   B);
            encode_swiglu_xt(ctx, enc, ctx->bGate, ctx->bUp, ctx->bActXT, INTER, B, st, uM4);

            encode_sb512(ctx, enc, L->buf, &L->wDown, ctx->bActXT, ctx->bDown, B);
            encode_vec_add(ctx, enc, ctx->bR, ctx->bDown, ctx->bH, totH, B);
        }
        if (ctx->dumpPairFile && l == ctx->dumpPairLayer + 1) {
            encode_copy_f32(ctx, enc, ctx->bH, ctx->bDumpOut, totH);
        }
    }

    if (doLmHead) {
        if (isLinearPrefill) {
            struct { uint32_t H, stride, B, pad; } npLast = { HIDDEN, 1u, 1u, 0u };
            [enc setComputePipelineState:P->pRms];
            [enc setBuffer:ctx->bH offset:(size_t)(B - 1u) * HIDDEN * 4 atIndex:0];
            [enc setBuffer:ctx->bufFinalNorm offset:0 atIndex:1];
            [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
            [enc setBytes:&npLast length:sizeof(npLast) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (useExactLm) {
                encode_exact_lmhead(ctx, enc, 1u, 1u);
            } else {
                encode_mips_top2(ctx, enc, ctx->bXnXT, 0u, 1u, (uint32_t)ctx->cfg.mipsK,
                                 ctx->bMtpT2, 0, ctx->bBestTok, 0, ctx->bDummyU, 0);
            }
        } else {
            [enc setComputePipelineState:P->pRms];
            [enc setBuffer:ctx->bH offset:0 atIndex:0];
            [enc setBuffer:ctx->bufFinalNorm offset:0 atIndex:1];
            [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (useExactLm) {
                encode_exact_lmhead(ctx, enc, B, st);
            } else {
                for (uint32_t b = 0; b < B; b++) {
                    encode_mips_top2(ctx, enc, ctx->bXnXT, b, st, (uint32_t)ctx->cfg.mipsK,
                                     ctx->bMtpT2, 0, ctx->bBestTok, (size_t)b * 4, ctx->bDummyU, 0);
                }
            }
        }
    }
}

void encode_main_tree_layers(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> tokBuf,
    size_t tokOff,
    uint32_t B,
    uint32_t basePos,
    int activeSlot,
    int activeMSlot,
    const uint32_t *workSlots,
    const int32_t *parent,
    const uint32_t *depth,
    const uint32_t *ancMask,
    int doLmHead,
    int useExactLm
) {
    encode_main_tree_layers_target(ctx, enc, tokBuf, tokOff, B, basePos, activeSlot, activeMSlot,
                                   workSlots, parent, depth, ancMask, doLmHead, useExactLm, 0xFFFFFFFFu);
}

void run_main_tree_target(
    EngineContext *ctx,
    const uint32_t *inToks,
    uint32_t B,
    uint32_t basePos,
    int activeSlot,
    int activeMSlot,
    const uint32_t *workSlots,
    const int32_t *parent,
    const uint32_t *depth,
    const uint32_t *ancMask,
    uint32_t *outToks,
    int doLmHead,
    int useExactLm,
    PendingDeltaCommit *pendingCommit,
    uint32_t mSaveTarget
) {
    memcpy([ctx->bInToks contents], inToks, (size_t)B * 4);
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (pendingCommit && pendingCommit->active) {
        encode_commit_delta_path(ctx, enc, pendingCommit->mAct, pendingCommit->mScr,
                                 pendingCommit->path, pendingCommit->pathLen);
        pendingCommit->active = 0;
    }
    encode_main_tree_layers_target(ctx, enc, ctx->bInToks, 0u, B, basePos, activeSlot, activeMSlot,
                                   workSlots, parent, depth, ancMask, doLmHead, useExactLm, mSaveTarget);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (ctx->dumpPairFile && ctx->dumpLastB > 0u) {
        FILE *fp = (FILE *)ctx->dumpPairFile;
        const float *pIn  = (const float *)[ctx->bDumpIn contents];
        const float *pOut = (const float *)[ctx->bDumpOut contents];
        for (uint32_t bi = 0; bi < ctx->dumpLastB; bi++) {
            fwrite(pIn  + (size_t)bi * HIDDEN, sizeof(float), HIDDEN, fp);
            fwrite(pOut + (size_t)bi * HIDDEN, sizeof(float), HIDDEN, fp);
        }
        fflush(fp);
        ctx->dumpLastB = 0u;
    }

    if (doLmHead) {
        const uint32_t *res = (const uint32_t *)[ctx->bBestTok contents];
        if (parent == NULL) {
            outToks[0] = res[0];
        } else {
            for (uint32_t b = 0; b < B; b++) outToks[b] = res[b];
        }
    }
}

void run_main_tree(
    EngineContext *ctx,
    const uint32_t *inToks,
    uint32_t B,
    uint32_t basePos,
    int activeSlot,
    int activeMSlot,
    const uint32_t *workSlots,
    const int32_t *parent,
    const uint32_t *depth,
    const uint32_t *ancMask,
    uint32_t *outToks,
    int doLmHead,
    int useExactLm,
    PendingDeltaCommit *pendingCommit
) {
    run_main_tree_target(ctx, inToks, B, basePos, activeSlot, activeMSlot,
                         workSlots, parent, depth, ancMask, outToks, doLmHead, useExactLm,
                         pendingCommit, 0xFFFFFFFFu);
}

/* Pipelined multi-chunk prefill: encodes up to 4 chunks per command buffer and warms the
 * MTP KV chunk by chunk straight from bH (no prompt-sized hidden staging). */
void run_prefill_segment(
    EngineContext *ctx,
    const uint32_t *tokens,
    uint32_t startPos,
    uint32_t endPos,
    uint32_t matchLen,
    const float *prevLastH,
    int *ioActiveSlot,
    int *ioActiveMSlot,
    int doLmHeadAtEnd,
    int useExactLm,
    uint32_t *outLastB,
    uint32_t *outTok
) {
    uint32_t pos = startPos;
    (void)matchLen;
    uint32_t chunkCap = ctx->cfg.prefillB;
    if (chunkCap == 0u) chunkCap = MAX_PREFILL_B;
    if (ctx->cfg.prefillBAuto && (endPos - startPos) >= 384u && ctx->prefillCap >= 512u) {
        chunkCap = 512u;
    }
    if (chunkCap > ctx->prefillCap) chunkCap = ctx->prefillCap;
    int warmMtp = 0;
#if HAS_MTP
    warmMtp = (ctx->mtp.buf && ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT) ? 1 : 0;
#endif
    uint32_t lastB = 0u;
    while (pos < endPos) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            uint32_t cbToks = 0u;
            int maxChunks = ctx->dumpPairFile ? 1 : 4;
            for (int c = 0; c < maxChunks && pos < endPos && cbToks < 512u; c++) {
                uint32_t B = endPos - pos;
                if (B > chunkCap) B = chunkCap;
                uint32_t nextSlot = (*ioActiveSlot == 0) ? 1u : 0u;
                int isLast = (doLmHeadAtEnd && (pos + B == endPos)) ? 1 : 0;
                uint32_t tail = (pos + B < endPos) ? 1u : 0u;
                size_t tokOff = (size_t)c * (size_t)(ctx->prefillCap + 1u) * sizeof(uint32_t);
                memcpy((uint8_t *)[ctx->bPrefToks contents] + tokOff, tokens + pos,
                       (size_t)(B + tail) * sizeof(uint32_t));

                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_main_tree_layers(ctx, enc, ctx->bPrefToks, tokOff, B, pos,
                                        *ioActiveSlot, *ioActiveMSlot, &nextSlot,
                                        NULL, NULL, NULL, isLast, useExactLm);
#if HAS_MTP
                if (warmMtp) {
                    if (pos == startPos && pos > 0u && prevLastH) {
                        memcpy([ctx->bMtpH contents], prevLastH, HIDDEN * sizeof(float));
                        encode_warmup_mtp_slice(ctx, enc, pos - 1u, 1u, ctx->bMtpH, 0u,
                                                ctx->bPrefToks, tokOff);
                    }
                    uint32_t warmCount = B - 1u + tail;
                    if (warmCount > 0u) {
                        encode_warmup_mtp_slice(ctx, enc, pos, warmCount, ctx->bH, 0u,
                                                ctx->bPrefToks, tokOff + sizeof(uint32_t));
                    }
                }
#endif
                [enc endEncoding];
                cbToks += B;

                *ioActiveSlot = (int)nextSlot;
                *ioActiveMSlot = 1 - *ioActiveMSlot;
                lastB = B;
                pos += B;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (ctx->dumpPairFile && ctx->dumpLastB > 0u) {
                FILE *fp = (FILE *)ctx->dumpPairFile;
                const float *pIn  = (const float *)[ctx->bDumpIn contents];
                const float *pOut = (const float *)[ctx->bDumpOut contents];
                for (uint32_t bi = 0; bi < ctx->dumpLastB; bi++) {
                    fwrite(pIn  + (size_t)bi * HIDDEN, sizeof(float), HIDDEN, fp);
                    fwrite(pOut + (size_t)bi * HIDDEN, sizeof(float), HIDDEN, fp);
                }
                fflush(fp);
                ctx->dumpLastB = 0u;
            }
        }
    }
    if (outLastB) *outLastB = lastB;
    if (doLmHeadAtEnd && outTok) {
        *outTok = ((const uint32_t *)[ctx->bBestTok contents])[0];
    }
}
