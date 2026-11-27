#include "layer_ops.h"
#include "utils.h"

void encode_rmsnorm_xt(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> xBuf,
    size_t xOff,
    id<MTLBuffer> wBuf,
    size_t wOff,
    id<MTLBuffer> yBuf,
    uint32_t H,
    uint32_t B,
    uint32_t st
) {
    EnginePipelines *P = &ctx->pipe;
    struct { uint32_t H, stride, B, pad; } np = { H, st, B, 0u };
    if (B >= 16u && (H & 3u) == 0u) {
        [enc setComputePipelineState:P->pRmsInv];
        [enc setBuffer:xBuf offset:xOff atIndex:0];
        [enc setBuffer:ctx->bRmsInv offset:0 atIndex:1];
        [enc setBytes:&np length:sizeof(np) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:P->pScaleXT];
        [enc setBuffer:xBuf offset:xOff atIndex:0];
        [enc setBuffer:wBuf offset:wOff atIndex:1];
        [enc setBuffer:ctx->bRmsInv offset:0 atIndex:2];
        [enc setBuffer:yBuf offset:0 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, (B + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:P->pRms];
    [enc setBuffer:xBuf offset:xOff atIndex:0];
    [enc setBuffer:wBuf offset:wOff atIndex:1];
    [enc setBuffer:yBuf offset:0 atIndex:2];
    [enc setBytes:&np length:sizeof(np) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_res_add_rmsnorm_xt(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> hBuf,
    id<MTLBuffer> oBuf,
    id<MTLBuffer> wBuf,
    size_t wOff,
    id<MTLBuffer> rBuf,
    id<MTLBuffer> yBuf,
    uint32_t H,
    uint32_t B,
    uint32_t st
) {
    EnginePipelines *P = &ctx->pipe;
    struct { uint32_t H, stride, B, pad; } np = { H, st, B, 0u };
    if (B >= 16u && (H & 3u) == 0u) {
        [enc setComputePipelineState:P->pResRmsInv];
        [enc setBuffer:hBuf offset:0 atIndex:0];
        [enc setBuffer:oBuf offset:0 atIndex:1];
        [enc setBuffer:rBuf offset:0 atIndex:2];
        [enc setBuffer:ctx->bRmsInv offset:0 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:P->pScaleXT];
        [enc setBuffer:rBuf offset:0 atIndex:0];
        [enc setBuffer:wBuf offset:wOff atIndex:1];
        [enc setBuffer:ctx->bRmsInv offset:0 atIndex:2];
        [enc setBuffer:yBuf offset:0 atIndex:3];
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, (B + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:P->pResRms];
    [enc setBuffer:hBuf offset:0 atIndex:0];
    [enc setBuffer:oBuf offset:0 atIndex:1];
    [enc setBuffer:wBuf offset:wOff atIndex:2];
    [enc setBuffer:rBuf offset:0 atIndex:3];
    [enc setBuffer:yBuf offset:0 atIndex:4];
    [enc setBytes:&np length:sizeof(np) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_swiglu_xt(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> gateBuf,
    id<MTLBuffer> upBuf,
    id<MTLBuffer> yBuf,
    uint32_t N,
    uint32_t B,
    uint32_t st,
    uint32_t uM4
) {
    EnginePipelines *P = &ctx->pipe;
    struct { uint32_t N, B, stride, useM4; } swp = { N, B, st, uM4 };
    if (B >= 16u) {
        [enc setComputePipelineState:P->pSwigluTiled];
        [enc setBuffer:gateBuf offset:0 atIndex:0];
        [enc setBuffer:upBuf offset:0 atIndex:1];
        [enc setBuffer:yBuf offset:0 atIndex:2];
        [enc setBytes:&swp length:sizeof(swp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (B + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    [enc setComputePipelineState:P->pSwiglu];
    [enc setBuffer:gateBuf offset:0 atIndex:0];
    [enc setBuffer:upBuf offset:0 atIndex:1];
    [enc setBuffer:yBuf offset:0 atIndex:2];
    [enc setBytes:&swp length:sizeof(swp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, B, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_vec_add(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> aBuf,
    id<MTLBuffer> bBuf,
    id<MTLBuffer> outBuf,
    uint32_t totH,
    uint32_t B
) {
    EnginePipelines *P = &ctx->pipe;
    if (B >= 16u && (totH & 3u) == 0u) {
        uint32_t n4 = totH >> 2;
        [enc setComputePipelineState:P->pAdd4];
        [enc setBuffer:aBuf offset:0 atIndex:0];
        [enc setBuffer:bBuf offset:0 atIndex:1];
        [enc setBuffer:outBuf offset:0 atIndex:2];
        [enc setBytes:&n4 length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n4 + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    [enc setComputePipelineState:P->pAdd];
    [enc setBuffer:aBuf offset:0 atIndex:0];
    [enc setBuffer:bBuf offset:0 atIndex:1];
    [enc setBuffer:outBuf offset:0 atIndex:2];
    [enc setBytes:&totH length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((totH + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#ifdef LLM_INNER_SB512_PROBE
/* Test-only observer (test/native/engine_tests.m), encoded right before each SB512 matmul. */
static void sb512_probe_hook(EngineContext *ctx, id<MTLComputeCommandEncoder> enc, id<MTLBuffer> lBuf,
                             const QMatSB *m, id<MTLBuffer> xBuf, uint32_t B);
#endif

void encode_sb512(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> lBuf,
    const QMatSB *m,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> oBuf,
    uint32_t B
) {
#ifdef LLM_INNER_SB512_PROBE
    sb512_probe_hook(ctx, enc, lBuf, m, xBuf, B);
#endif
    struct { uint32_t rows, cols, B, nSB; } gp = { m->rows, m->cols, B, m->nSB };
    EnginePipelines *P = &ctx->pipe;
    int wide = ctx->cfg.useWidePrefill;
    id<MTLComputePipelineState> pipe;
    uint32_t tgThreads = 128u;
    uint32_t tgB = 64u;
    uint32_t rTiles = (m->rows + 63u) / 64u;
    uint32_t tiles128 = rTiles * ((B + 127u) / 128u);
    uint32_t tiles256 = rTiles * ((B + 255u) / 256u);
    if ((wide & 1) && B >= 128u && tiles128 >= 32u) {
        pipe = P->pSbB128r;
        tgThreads = 256u;
        tgB = 128u;
    } else {
        pipe =
            (B <= 1u)  ? P->pSbK1  :
            ((B <= 4u) ? P->pSbB4  :
            ((B <= 6u) ? P->pSbB6  :
            ((B <= 8u) ? P->pSbB8  :
            ((B <= 16u) ? P->pSbB16 :
            ((B <= 32u) ? P->pSbB32 : P->pSbB64)))));
    }
    [enc setComputePipelineState:pipe];
    [enc setBuffer:lBuf offset:m->sbOff atIndex:0];
    [enc setBytes:m->codebook length:sizeof(m->codebook) atIndex:1];
    [enc setBuffer:xBuf offset:0 atIndex:2];
    [enc setBuffer:oBuf offset:0 atIndex:3];
    [enc setBytes:&gp length:sizeof(gp) atIndex:4];
    if (B > 32u) {
        [enc dispatchThreadgroups:MTLSizeMake((B + tgB - 1u) / tgB, (m->rows + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(tgThreads, 1, 1)];
    } else {
        uint32_t rptg = (B <= 1u) ? 4u : ((B <= 8u) ? 16u : 64u);
        [enc dispatchThreadgroups:MTLSizeMake((m->rows + rptg - 1u) / rptg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void encode_sb512_res(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> lBuf,
    const QMatSB *m,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> resBuf,
    id<MTLBuffer> outBuf,
    uint32_t B,
    uint32_t st
) {
#ifdef LLM_INNER_SB512_PROBE
    sb512_probe_hook(ctx, enc, lBuf, m, xBuf, B);
#endif
    struct { uint32_t rows, cols, B, nSB, stride, writeRowMajor, pad0, pad1; } gp = {
        m->rows, m->cols, B, m->nSB, st, 1u, 0u, 0u
    };
    EnginePipelines *P = &ctx->pipe;
    uint32_t wideTiles = ((m->rows + 63u) / 64u) * ((B + 127u) / 128u);
    int wideFlags = ctx->cfg.useWidePrefill;
    int useWide = (wideFlags & 4) && B >= 128u && wideTiles >= 32u ? 2 :
                  ((wideFlags & 2) && B >= 128u && wideTiles >= 32u ? 1 : 0);
    id<MTLComputePipelineState> pipe = (useWide == 2) ? P->pSbResB128e :
        (useWide == 1) ? P->pSbResB128 :
        ((B <= 1u)  ? P->pSbResK1 :
        ((B <= 4u) ? P->pSbResB4 :
        ((B <= 6u) ? P->pSbResB6 :
        ((B <= 8u) ? P->pSbResB8 :
        ((B <= 16u) ? P->pSbResB16 :
        ((B <= 32u) ? P->pSbResB32 : P->pSbResB64))))));
    [enc setComputePipelineState:pipe];
    [enc setBuffer:lBuf offset:m->sbOff atIndex:0];
    [enc setBytes:m->codebook length:sizeof(m->codebook) atIndex:1];
    [enc setBuffer:xBuf offset:0 atIndex:2];
    [enc setBuffer:resBuf offset:0 atIndex:3];
    [enc setBuffer:outBuf offset:0 atIndex:4];
    [enc setBytes:&gp length:sizeof(gp) atIndex:5];
    if (B > 32u) {
        uint32_t tgB = useWide ? 128u : 64u;
        uint32_t tgT = useWide ? 256u : 128u;
        [enc dispatchThreadgroups:MTLSizeMake((B + tgB - 1u) / tgB, (m->rows + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(tgT, 1, 1)];
    } else {
        uint32_t rptg = (B <= 1u) ? 4u : ((B <= 8u) ? 16u : 64u);
        [enc dispatchThreadgroups:MTLSizeMake((m->rows + rptg - 1u) / rptg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void encode_sb512_gate_up_swiglu(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> lBuf,
    const QMatSB *mGate,
    const QMatSB *mUp,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> actOutBuf,
    uint32_t B,
    uint32_t st,
    uint32_t uM4
) {
#ifdef LLM_INNER_SB512_PROBE
    sb512_probe_hook(ctx, enc, lBuf, mGate, xBuf, B);
    sb512_probe_hook(ctx, enc, lBuf, mUp, xBuf, B);
#endif
    struct { uint32_t rows, cols, B, nSB, stride, useM4, pad0, pad1; } gp = {
        mGate->rows, mGate->cols, B, mGate->nSB, st, uM4, 0u, 0u
    };
    EnginePipelines *P = &ctx->pipe;
    uint32_t wideTiles = ((mGate->rows + 31u) / 32u) * ((B + 127u) / 128u);
    int useWide = (ctx->cfg.useWidePrefill & 8) && B >= 128u && wideTiles >= 32u ? 1 : 0;
    id<MTLComputePipelineState> pipe = useWide ? P->pSbGateUpB128 :
        ((B <= 1u)  ? P->pSbGateUpK1 :
        ((B <= 4u) ? P->pSbGateUpB4 :
        ((B <= 6u) ? P->pSbGateUpB6 :
        ((B <= 8u) ? P->pSbGateUpB8 :
        ((B <= 16u) ? P->pSbGateUpB16 :
        ((B <= 32u) ? P->pSbGateUpB32 : P->pSbGateUpB64))))));
    [enc setComputePipelineState:pipe];
    [enc setBuffer:lBuf offset:mGate->sbOff atIndex:0];
    [enc setBytes:mGate->codebook length:sizeof(mGate->codebook) atIndex:1];
    [enc setBuffer:lBuf offset:mUp->sbOff atIndex:2];
    [enc setBytes:mUp->codebook length:sizeof(mUp->codebook) atIndex:3];
    [enc setBuffer:xBuf offset:0 atIndex:4];
    [enc setBuffer:actOutBuf offset:0 atIndex:5];
    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
    if (B > 32u) {
        uint32_t tgB = useWide ? 128u : 64u;
        uint32_t tgT = useWide ? 256u : 128u;
        [enc dispatchThreadgroups:MTLSizeMake((B + tgB - 1u) / tgB, (mGate->rows + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(tgT, 1, 1)];
    } else {
        uint32_t rptg = (B <= 1u) ? 4u : ((B <= 8u) ? 8u : 32u);
        [enc dispatchThreadgroups:MTLSizeMake((mGate->rows + rptg - 1u) / rptg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

void encode_mips_top2(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> xtBuf,
    uint32_t bIdx,
    uint32_t stride,
    uint32_t K,
    id<MTLBuffer> t2Buf,
    size_t t2Off,
    id<MTLBuffer> t1Dst,
    size_t t1Off,
    id<MTLBuffer> t2Dst,
    size_t t2DstOff
) {
    EnginePipelines *P = &ctx->pipe;
    struct { uint32_t bIdx, stride, K, pad; } mp = { bIdx, stride, K, 0u };

    [enc setComputePipelineState:P->pMipsF];
    [enc setBuffer:ctx->bufLmPack offset:ctx->lmFineCOff atIndex:0];
    [enc setBuffer:xtBuf offset:0 atIndex:1];
    [enc setBuffer:ctx->bFScores offset:0 atIndex:2];
    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(C_FINE, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:P->pMipsTK];
    [enc setBuffer:ctx->bFScores offset:0 atIndex:0];
    [enc setBuffer:ctx->bufLmPack offset:ctx->lmFineOffOff atIndex:1];
    [enc setBuffer:ctx->bRowMap offset:0 atIndex:2];
    [enc setBuffer:ctx->bRowCnt offset:0 atIndex:3];
    [enc setBuffer:ctx->bDispArgs offset:0 atIndex:4];
    [enc setBytes:&K length:4 atIndex:5];
    [enc setBytes:&ctx->mipsRowCap length:4 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (ctx->lmCodec != MODEL_CODEC_EXACT_I8) {
        struct { uint32_t bIdx, stride, bits, pad; } qp = { bIdx, stride, ctx->lmBits, 0u };
        [enc setComputePipelineState:P->pMipsProbeQpack];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmDataOff atIndex:0];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmCbOff atIndex:1];
        [enc setBuffer:xtBuf offset:0 atIndex:2];
        [enc setBuffer:ctx->bRowMap offset:0 atIndex:3];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmTokIdsOff atIndex:4];
        [enc setBuffer:ctx->bPScore offset:0 atIndex:5];
        [enc setBuffer:ctx->bRowCnt offset:0 atIndex:6];
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
    } else {
        [enc setComputePipelineState:P->pMipsPr];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmWOff atIndex:0];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmScOff atIndex:1];
        [enc setBuffer:xtBuf offset:0 atIndex:2];
        [enc setBuffer:ctx->bRowMap offset:0 atIndex:3];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmTokIdsOff atIndex:4];
        [enc setBuffer:ctx->bPScore offset:0 atIndex:5];
        [enc setBuffer:ctx->bRowCnt offset:0 atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
    }
    [enc dispatchThreadgroupsWithIndirectBuffer:ctx->bDispArgs
                            indirectBufferOffset:0
                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:P->pMipsTop2];
    [enc setBuffer:ctx->bPScore offset:0 atIndex:0];
    [enc setBuffer:ctx->bRowMap offset:0 atIndex:1];
    [enc setBuffer:ctx->bufLmPack offset:ctx->lmTokIdsOff atIndex:2];
    [enc setBuffer:ctx->bRowCnt offset:0 atIndex:3];
    [enc setBuffer:t2Buf offset:t2Off atIndex:4];
    [enc setBuffer:t1Dst offset:t1Off atIndex:5];
    [enc setBuffer:t2Dst offset:t2DstOff atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void encode_copy_f32(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> srcBuf,
    id<MTLBuffer> dstBuf,
    uint32_t count
) {
    [enc setComputePipelineState:ctx->pipe.pCopyF32];
    [enc setBuffer:srcBuf offset:0 atIndex:0];
    [enc setBuffer:dstBuf offset:0 atIndex:1];
    [enc setBytes:&count length:4 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

#if ENABLE_HORIZONTAL_FUSION
void encode_sb512_hsuper2(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> lBuf,
    const QMatSB *m0,
    id<MTLBuffer> o0,
    const QMatSB *m1,
    id<MTLBuffer> o1,
    id<MTLBuffer> xBuf,
    uint32_t B
) {
    if (B > 8u) {
        encode_sb512(ctx, enc, lBuf, m0, xBuf, o0, B);
        encode_sb512(ctx, enc, lBuf, m1, xBuf, o1, B);
        return;
    }
    EnginePipelines *P = &ctx->pipe;
    id<MTLComputePipelineState> pipe =
        (B <= 1u) ? P->pSbH2K1 : ((B <= 4u) ? P->pSbH2B4 : ((B <= 6u) ? P->pSbH2B6 : P->pSbH2B8));
    uint32_t rptg = (B <= 1u) ? 4u : 16u;
    uint32_t tg0 = (m0->rows + rptg - 1u) / rptg;
    uint32_t tg1 = (m1->rows + rptg - 1u) / rptg;
    struct { uint32_t rows0, rows1, cols, B, nSB, tg0, pad0, pad1; } hp = {
        m0->rows, m1->rows, m0->cols, B, m0->nSB, tg0, 0u, 0u
    };
    [enc setComputePipelineState:pipe];
    [enc setBuffer:lBuf offset:m0->sbOff atIndex:0];
    [enc setBytes:m0->codebook length:sizeof(m0->codebook) atIndex:1];
    [enc setBuffer:o0 offset:0 atIndex:2];
    [enc setBuffer:lBuf offset:m1->sbOff atIndex:3];
    [enc setBytes:m1->codebook length:sizeof(m1->codebook) atIndex:4];
    [enc setBuffer:o1 offset:0 atIndex:5];
    [enc setBuffer:xBuf offset:0 atIndex:6];
    [enc setBytes:&hp length:sizeof(hp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(tg0 + tg1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void encode_sb512_hsuper3(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> lBuf,
    const QMatSB *m0,
    id<MTLBuffer> o0,
    const QMatSB *m1,
    id<MTLBuffer> o1,
    const QMatSB *m2,
    id<MTLBuffer> o2,
    id<MTLBuffer> xBuf,
    uint32_t B
) {
    if (B > 8u) {
        encode_sb512(ctx, enc, lBuf, m0, xBuf, o0, B);
        encode_sb512(ctx, enc, lBuf, m1, xBuf, o1, B);
        encode_sb512(ctx, enc, lBuf, m2, xBuf, o2, B);
        return;
    }
    EnginePipelines *P = &ctx->pipe;
    id<MTLComputePipelineState> pipe =
        (B <= 1u) ? P->pSbH3K1 : ((B <= 4u) ? P->pSbH3B4 : ((B <= 6u) ? P->pSbH3B6 : P->pSbH3B8));
    uint32_t rptg = (B <= 1u) ? 4u : 16u;
    uint32_t tg0 = (m0->rows + rptg - 1u) / rptg;
    uint32_t tg1 = (m1->rows + rptg - 1u) / rptg;
    uint32_t tg2 = (m2->rows + rptg - 1u) / rptg;
    struct { uint32_t rows0, rows1, rows2, cols, B, nSB, tg0, tg01; } hp = {
        m0->rows, m1->rows, m2->rows, m0->cols, B, m0->nSB, tg0, tg0 + tg1
    };
    [enc setComputePipelineState:pipe];
    [enc setBuffer:lBuf offset:m0->sbOff atIndex:0];
    [enc setBytes:m0->codebook length:sizeof(m0->codebook) atIndex:1];
    [enc setBuffer:o0 offset:0 atIndex:2];
    [enc setBuffer:lBuf offset:m1->sbOff atIndex:3];
    [enc setBytes:m1->codebook length:sizeof(m1->codebook) atIndex:4];
    [enc setBuffer:o1 offset:0 atIndex:5];
    [enc setBuffer:lBuf offset:m2->sbOff atIndex:6];
    [enc setBytes:m2->codebook length:sizeof(m2->codebook) atIndex:7];
    [enc setBuffer:o2 offset:0 atIndex:8];
    [enc setBuffer:xBuf offset:0 atIndex:9];
    [enc setBytes:&hp length:sizeof(hp) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(tg0 + tg1 + tg2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
#endif

#if ENABLE_CROSS_LAYER_COLLAPSE
void encode_collapsed_pair(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    int layerIdx,
    uint32_t B,
    uint32_t st
) {
    int pidx = ctx->collapsePairIndexOf[layerIdx];
    if (pidx < 0) return; /* identity_residual fallback: H_out = H_in */
    const CollapsePairMetal *e = &ctx->collapsePairs[pidx];
    if (e->strategyId == 2u) return;
    const LayerPack *L = &ctx->layers[layerIdx];
    encode_rmsnorm_xt(ctx, enc, ctx->bH, 0, L->buf, L->inNormOff, ctx->bXnXT, HIDDEN, B, st);
    if (e->rank == 0u && e->bufW) {
        struct { uint32_t rows, cols, B, stride, addRes, hasBias, pad0, pad1; } cp = {
            HIDDEN, HIDDEN, B, st, 1u, e->bufBias ? 1u : 0u, 0u, 0u
        };
        [enc setComputePipelineState:ctx->pipe.pColF16];
        [enc setBuffer:e->bufW offset:0 atIndex:0];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:1];
        [enc setBuffer:(e->bufBias ? e->bufBias : ctx->bDummyU) offset:0 atIndex:2];
        [enc setBuffer:ctx->bH offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((HIDDEN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (e->rank > 0u && e->bufVt && e->bufU && ctx->bCollapseMid) {
        struct { uint32_t rows, cols, B, stride, addRes, hasBias, pad0, pad1; } cp1 = {
            e->rank, HIDDEN, B, st, 0u, 0u, 0u, 0u
        };
        [enc setComputePipelineState:ctx->pipe.pColLr1];
        [enc setBuffer:e->bufVt offset:0 atIndex:0];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:1];
        [enc setBuffer:ctx->bCollapseMid offset:0 atIndex:2];
        [enc setBytes:&cp1 length:sizeof(cp1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((e->rank + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        struct { uint32_t rows, cols, B, stride, addRes, hasBias, pad0, pad1; } cp2 = {
            HIDDEN, e->rank, B, st, 1u, e->bufBias ? 1u : 0u, 0u, 0u
        };
        [enc setComputePipelineState:ctx->pipe.pColF16];
        [enc setBuffer:e->bufU offset:0 atIndex:0];
        [enc setBuffer:ctx->bCollapseMid offset:0 atIndex:1];
        [enc setBuffer:(e->bufBias ? e->bufBias : ctx->bDummyU) offset:0 atIndex:2];
        [enc setBuffer:ctx->bH offset:0 atIndex:3];
        [enc setBytes:&cp2 length:sizeof(cp2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((HIDDEN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}
#endif

void encode_exact_lmhead(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    uint32_t B,
    uint32_t stride
) {
    EnginePipelines *P = &ctx->pipe;
    if (ctx->lmCodec != MODEL_CODEC_EXACT_I8) {
        struct { uint32_t B, stride, bits, pad; } qp = { B, stride, ctx->lmBits, 0u };
        [enc setComputePipelineState:P->pExactQpack];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmDataOff atIndex:0];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmCbOff atIndex:1];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
        [enc setBuffer:ctx->bExactSc offset:0 atIndex:3];
        [enc setBytes:&qp length:sizeof(qp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((VOCAB + 63u) / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        /* B=1 also goes through the MMA kernel: one accumulation order for every B. */
        struct { uint32_t B, stride; } lp = { B, stride };
        [enc setComputePipelineState:P->pExactMma];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmWOff atIndex:0];
        [enc setBuffer:ctx->bufLmPack offset:ctx->lmScOff atIndex:1];
        [enc setBuffer:ctx->bXnXT offset:0 atIndex:2];
        [enc setBuffer:ctx->bExactSc offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((VOCAB + 63u) / 64u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc setComputePipelineState:P->pExactArg];
    [enc setBuffer:ctx->bExactSc offset:0 atIndex:0];
    [enc setBuffer:ctx->bBestTok offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
