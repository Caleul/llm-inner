#include "mtp_engine.h"
#include "layer_ops.h"
#include "utils.h"
#include <string.h>

#if HAS_MTP
void encode_mtp_pass(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    size_t tokOff,
    uint32_t B,
    uint32_t copyH0,
    uint32_t mtpPos,
    uint32_t splitPos,
    int doMips,
    size_t out1OffA,
    size_t out2OffA,
    size_t t2OffA,
    size_t out1OffB,
    size_t t2OffB
) {
    EnginePipelines *P = &ctx->pipe;
    const MtpPack *mtpP = &ctx->mtp;
    uint32_t st = xt_stride_for_B(B);
    uint32_t uM4 = (uint32_t)ctx->cfg.useMitchell;
    int useEpi = ctx->cfg.useEpilogue ? 1 : 0;
    struct { uint32_t concatHE, B, stride, copyH0; } cp = { mtpP->concatOrder, B, st, copyH0 };

    if (ctx->embedQpack) {
        struct { uint32_t concatHE, B, stride, copyH0, bits, rowBytes, levels, pad; } qp = {
            mtpP->concatOrder, B, st, copyH0, ctx->embedBits, ctx->embedRowBytes,
            ctx->embedLevels, 0u
        };
        [enc setComputePipelineState:P->pMtpCatQpack];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedDataOff atIndex:0];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedCbOff atIndex:1];
        [enc setBuffer:ctx->bMtpTok offset:tokOff atIndex:2];
        [enc setBuffer:ctx->bMtpH offset:0 atIndex:3];
        [enc setBuffer:mtpP->buf offset:mtpP->preNormEmbOff atIndex:4];
        [enc setBuffer:mtpP->buf offset:mtpP->preNormHidOff atIndex:5];
        [enc setBuffer:ctx->bMtpCat offset:0 atIndex:6];
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
    } else if (ctx->embedI8) {
        [enc setComputePipelineState:P->pMtpCatI8];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedDataOff atIndex:0];
        [enc setBuffer:ctx->bufEmbed offset:ctx->embedScaleOff atIndex:1];
        [enc setBuffer:ctx->bMtpTok offset:tokOff atIndex:2];
        [enc setBuffer:ctx->bMtpH offset:0 atIndex:3];
        [enc setBuffer:mtpP->buf offset:mtpP->preNormEmbOff atIndex:4];
        [enc setBuffer:mtpP->buf offset:mtpP->preNormHidOff atIndex:5];
        [enc setBuffer:ctx->bMtpCat offset:0 atIndex:6];
        [enc setBytes:&cp length:sizeof(cp) atIndex:7];
    } else {
        [enc setComputePipelineState:P->pMtpCat];
        [enc setBuffer:ctx->bufEmbed offset:0 atIndex:0];
        [enc setBuffer:ctx->bMtpTok offset:tokOff atIndex:1];
        [enc setBuffer:ctx->bMtpH offset:0 atIndex:2];
        [enc setBuffer:mtpP->buf offset:mtpP->preNormEmbOff atIndex:3];
        [enc setBuffer:mtpP->buf offset:mtpP->preNormHidOff atIndex:4];
        [enc setBuffer:ctx->bMtpCat offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof(cp) atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    encode_sb512(ctx, enc, mtpP->buf, &mtpP->fc, ctx->bMtpCat, ctx->bMtpH, B);

    struct { uint32_t H, stride, B, pad; } np = { HIDDEN, st, B, 0 };
    [enc setComputePipelineState:P->pRms];
    [enc setBuffer:ctx->bMtpH offset:0 atIndex:0];
    [enc setBuffer:mtpP->buf offset:mtpP->inNormOff atIndex:1];
    [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

#if ENABLE_HORIZONTAL_FUSION
    if (B <= 8u) {
        encode_sb512_hsuper3(ctx, enc, mtpP->buf, &mtpP->wQ, ctx->bQkv,
                             &mtpP->wK, ctx->bKraw, &mtpP->wV, ctx->bVraw, ctx->bXnXT, B);
    } else
#endif
    {
        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wQ, ctx->bXnXT, ctx->bQkv,  B);
        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wK, ctx->bXnXT, ctx->bKraw, B);
        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wV, ctx->bXnXT, ctx->bVraw, B);
    }

    AttnTreeHost ap;
    memset(&ap, 0, sizeof(ap));
    ap.basePos = mtpPos + mtpP->ropeOffset;
    ap.maxCtx = ctx->cfg.maxCtx;
    ap.B = B;
    ap.stride = st;
    ap.useM4 = uM4;
    ap.splitPos = splitPos + mtpP->ropeOffset;
    ap.pad0 = 0u; /* MTP decode stays on direct cos/sin */

    [enc setComputePipelineState:P->pPrepMtp2];
    [enc setBuffer:ctx->bKraw offset:0 atIndex:0];
    [enc setBuffer:ctx->bVraw offset:0 atIndex:1];
    [enc setBuffer:mtpP->buf offset:mtpP->kNormOff atIndex:2];
    [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:3];
    [enc setBuffer:ctx->bufKCache[MTP_KV_MAIN_IDX] offset:0 atIndex:4];
    [enc setBuffer:ctx->bufVCache[MTP_KV_MAIN_IDX] offset:0 atIndex:5];
    [enc setBuffer:ctx->bufKCache[MTP_KV_ALT_IDX] offset:0 atIndex:6];
    [enc setBuffer:ctx->bufVCache[MTP_KV_ALT_IDX] offset:0 atIndex:7];
    [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:9];
#if MODEL_KV_INT8
    [enc setBuffer:ctx->bufKScale[MTP_KV_MAIN_IDX] offset:0 atIndex:10];
    [enc setBuffer:ctx->bufVScale[MTP_KV_MAIN_IDX] offset:0 atIndex:11];
    [enc setBuffer:ctx->bufKScale[MTP_KV_ALT_IDX] offset:0 atIndex:12];
    [enc setBuffer:ctx->bufVScale[MTP_KV_ALT_IDX] offset:0 atIndex:13];
#endif
    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ATTN_KVH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    int useAot = (ctx->cfg.useAotZeroUlp && ctx->bufAotMtpQNorm != nil) ? 1 : 0;
    [enc setComputePipelineState:(useAot ? P->pFlMtp2Aot : P->pFlMtp2)];
    [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
    if (useAot) {
        [enc setBuffer:ctx->bufAotMtpQNorm offset:0 atIndex:1];
    } else {
        [enc setBuffer:mtpP->buf offset:mtpP->qNormOff atIndex:1];
    }
    [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:2];
    [enc setBuffer:ctx->bufKCache[MTP_KV_MAIN_IDX] offset:0 atIndex:3];
    [enc setBuffer:ctx->bufVCache[MTP_KV_MAIN_IDX] offset:0 atIndex:4];
    [enc setBuffer:ctx->bufKCache[MTP_KV_ALT_IDX] offset:0 atIndex:5];
    [enc setBuffer:ctx->bufVCache[MTP_KV_ALT_IDX] offset:0 atIndex:6];
    [enc setBuffer:ctx->bMixXT offset:0 atIndex:7];
    [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:9];
#if MODEL_KV_INT8
    [enc setBuffer:ctx->bufKScale[MTP_KV_MAIN_IDX] offset:0 atIndex:10];
    [enc setBuffer:ctx->bufVScale[MTP_KV_MAIN_IDX] offset:0 atIndex:11];
    [enc setBuffer:ctx->bufKScale[MTP_KV_ALT_IDX] offset:0 atIndex:12];
    [enc setBuffer:ctx->bufVScale[MTP_KV_ALT_IDX] offset:0 atIndex:13];
#endif
    [enc setBytes:&ap length:sizeof(ap) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ATTN_QH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (useEpi) {
        encode_sb512_res(ctx, enc, mtpP->buf, &mtpP->wO, ctx->bMixXT, ctx->bMtpH, ctx->bR, B, st);
        encode_rmsnorm_xt(ctx, enc, ctx->bR, 0, mtpP->buf, mtpP->postNormOff, ctx->bXnXT, HIDDEN, B, st);
        encode_sb512_gate_up_swiglu(ctx, enc, mtpP->buf, &mtpP->wGate, &mtpP->wUp,
                                    ctx->bXnXT, ctx->bActXT, B, st, uM4);
        encode_sb512_res(ctx, enc, mtpP->buf, &mtpP->wDown, ctx->bActXT, ctx->bR, ctx->bMtpH, B, st);
    } else {
        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wO, ctx->bMixXT, ctx->bOout, B);
        [enc setComputePipelineState:P->pResRms];
        [enc setBuffer:ctx->bMtpH offset:0 atIndex:0];
        [enc setBuffer:ctx->bOout offset:0 atIndex:1];
        [enc setBuffer:mtpP->buf offset:mtpP->postNormOff atIndex:2];
        [enc setBuffer:ctx->bR offset:0 atIndex:3];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:4];
        [enc setBytes:&np length:sizeof(np) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wGate, ctx->bXnXT, ctx->bGate, B);
        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wUp,   ctx->bXnXT, ctx->bUp,   B);
        struct { uint32_t N, B, stride, useM4; } swp = { INTER, B, st, uM4 };
        [enc setComputePipelineState:P->pSwiglu];
        [enc setBuffer:ctx->bGate offset:0 atIndex:0];
        [enc setBuffer:ctx->bUp offset:0 atIndex:1];
        [enc setBuffer:ctx->bActXT offset:0 atIndex:2];
        [enc setBytes:&swp length:sizeof(swp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((INTER + 255u) / 256u, B, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wDown, ctx->bActXT, ctx->bDown, B);
        uint32_t totH = B * HIDDEN;
        [enc setComputePipelineState:P->pAdd];
        [enc setBuffer:ctx->bR offset:0 atIndex:0];
        [enc setBuffer:ctx->bDown offset:0 atIndex:1];
        [enc setBuffer:ctx->bMtpH offset:0 atIndex:2];
        [enc setBytes:&totH length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((totH + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (doMips) {
        [enc setComputePipelineState:P->pRms];
        [enc setBuffer:ctx->bMtpH offset:0 atIndex:0];
        [enc setBuffer:mtpP->buf offset:mtpP->outNormOff atIndex:1];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> dst2A = (out2OffA == (size_t)-1) ? ctx->bDummyU : ctx->bMtpTok;
        size_t d2OffA = (out2OffA == (size_t)-1) ? 0 : out2OffA;
        uint32_t mtpK = (ctx->cfg.mtpMipsK >= 4 && ctx->cfg.mtpMipsK <= (int)MIPS_MAX_K)
                        ? (uint32_t)ctx->cfg.mtpMipsK : 8u;
        encode_mips_top2(ctx, enc, ctx->bXnXT, 0, st, mtpK, ctx->bMtpT2, t2OffA,
                         ctx->bMtpTok, out1OffA, dst2A, d2OffA);
        if (B == 2u) {
            encode_mips_top2(ctx, enc, ctx->bXnXT, 1, st, mtpK, ctx->bMtpT2, t2OffB,
                             ctx->bMtpTok, out1OffB, ctx->bDummyU, 0);
        }
    }
}

/* Encodes the MTP KV warm-up for `count` tokens into the caller's encoder, reading hidden
 * states from hBuf/hOff and token ids from tokBuf/tokOff. The hidden row i is paired with
 * token row i+1, so callers pass the token slice one position ahead. */
void encode_warmup_mtp_slice(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    uint32_t startPos,
    uint32_t count,
    id<MTLBuffer> hBuf,
    size_t hOff,
    id<MTLBuffer> tokBuf,
    size_t tokOff
) {
    EnginePipelines *P = &ctx->pipe;
    const MtpPack *mtpP = &ctx->mtp;
    uint32_t done = 0u;
    uint32_t chunkCap = ctx->cfg.prefillB;
    if (chunkCap == 0u || chunkCap > ctx->prefillCap) chunkCap = ctx->prefillCap;
    while (done < count) {
        uint32_t B = count - done;
        if (B > chunkCap) B = chunkCap;
        uint32_t st = xt_stride_for_B(B);

        struct { uint32_t concatHE, B, stride, copyH0; } cp = { mtpP->concatOrder, B, st, 0u };
        if (ctx->embedQpack) {
            struct { uint32_t concatHE, B, stride, copyH0, bits, rowBytes, levels, pad; } qp = {
                mtpP->concatOrder, B, st, 0u, ctx->embedBits, ctx->embedRowBytes,
                ctx->embedLevels, 0u
            };
            [enc setComputePipelineState:P->pMtpCatQpack];
            [enc setBuffer:ctx->bufEmbed offset:ctx->embedDataOff atIndex:0];
            [enc setBuffer:ctx->bufEmbed offset:ctx->embedCbOff atIndex:1];
            [enc setBuffer:tokBuf offset:tokOff + (size_t)done * 4 atIndex:2];
            [enc setBuffer:hBuf offset:hOff + (size_t)done * HIDDEN * 4 atIndex:3];
            [enc setBuffer:mtpP->buf offset:mtpP->preNormEmbOff atIndex:4];
            [enc setBuffer:mtpP->buf offset:mtpP->preNormHidOff atIndex:5];
            [enc setBuffer:ctx->bMtpCat offset:0 atIndex:6];
            [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        } else if (ctx->embedI8) {
            [enc setComputePipelineState:P->pMtpCatI8];
            [enc setBuffer:ctx->bufEmbed offset:ctx->embedDataOff atIndex:0];
            [enc setBuffer:ctx->bufEmbed offset:ctx->embedScaleOff atIndex:1];
            [enc setBuffer:tokBuf offset:tokOff + (size_t)done * 4 atIndex:2];
            [enc setBuffer:hBuf offset:hOff + (size_t)done * HIDDEN * 4 atIndex:3];
            [enc setBuffer:mtpP->buf offset:mtpP->preNormEmbOff atIndex:4];
            [enc setBuffer:mtpP->buf offset:mtpP->preNormHidOff atIndex:5];
            [enc setBuffer:ctx->bMtpCat offset:0 atIndex:6];
            [enc setBytes:&cp length:sizeof(cp) atIndex:7];
        } else {
            [enc setComputePipelineState:P->pMtpCat];
            [enc setBuffer:ctx->bufEmbed offset:0 atIndex:0];
            [enc setBuffer:tokBuf offset:tokOff + (size_t)done * 4 atIndex:1];
            [enc setBuffer:hBuf offset:hOff + (size_t)done * HIDDEN * 4 atIndex:2];
            [enc setBuffer:mtpP->buf offset:mtpP->preNormEmbOff atIndex:3];
            [enc setBuffer:mtpP->buf offset:mtpP->preNormHidOff atIndex:4];
            [enc setBuffer:ctx->bMtpCat offset:0 atIndex:5];
            [enc setBytes:&cp length:sizeof(cp) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_sb512(ctx, enc, mtpP->buf, &mtpP->fc, ctx->bMtpCat, ctx->bMtpH, B);

        encode_rmsnorm_xt(ctx, enc, ctx->bMtpH, 0, mtpP->buf, mtpP->inNormOff, ctx->bXnXT, HIDDEN, B, st);

        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wK, ctx->bXnXT, ctx->bKraw, B);
        encode_sb512(ctx, enc, mtpP->buf, &mtpP->wV, ctx->bXnXT, ctx->bVraw, B);

        AttnTreeHost ap;
        memset(&ap, 0, sizeof(ap));
        ap.basePos = startPos + done + mtpP->ropeOffset;
        ap.maxCtx = ctx->cfg.maxCtx;
        ap.B = B;
        ap.stride = st;
        ap.useM4 = (uint32_t)ctx->cfg.useMitchell;
        ap.linearCausal = 1u;
        ap.pad0 = (ctx->cfg.useRopeTable && B >= 16u) ? 1u : 0u;

        [enc setComputePipelineState:P->pPrepKV];
        [enc setBuffer:ctx->bKraw offset:0 atIndex:0];
        [enc setBuffer:ctx->bVraw offset:0 atIndex:1];
        [enc setBuffer:mtpP->buf offset:mtpP->kNormOff atIndex:2];
        [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:3];
        [enc setBuffer:ctx->bufKCache[MTP_KV_MAIN_IDX] offset:0 atIndex:4];
        [enc setBuffer:ctx->bufVCache[MTP_KV_MAIN_IDX] offset:0 atIndex:5];
        [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:7];
#if MODEL_KV_INT8
        [enc setBuffer:ctx->bufKScale[MTP_KV_MAIN_IDX] offset:0 atIndex:8];
        [enc setBuffer:ctx->bufVScale[MTP_KV_MAIN_IDX] offset:0 atIndex:9];
#endif
        [enc setBytes:&ap length:sizeof(ap) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(ATTN_KVH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        done += B;
    }
}

/* Single-CB incremental MTP KV warmup reading slices from bWarmH & bWarmTok. */
void warmup_mtp_kv_range(
    EngineContext *ctx,
    uint32_t startPos,
    uint32_t count,
    uint32_t warmHStartIdx,
    uint32_t warmTokStartIdx
) {
    if (count == 0u) return;
    uint32_t done = 0u;
    while (done < count) {
        @autoreleasepool {
            uint32_t slice = count - done;
            if (slice > 512u) slice = 512u;
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_warmup_mtp_slice(ctx, enc, startPos + done, slice, ctx->bWarmH,
                                    (size_t)(warmHStartIdx + done) * HIDDEN * 4, ctx->bWarmTok,
                                    (size_t)(warmTokStartIdx + done) * 4);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            done += slice;
        }
    }
}
#endif
