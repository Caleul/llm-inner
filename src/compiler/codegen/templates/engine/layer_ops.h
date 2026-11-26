#ifndef LLM_INNER_LAYER_OPS_H
#define LLM_INNER_LAYER_OPS_H

#include "engine_types.h"

#ifdef __OBJC__
int use_exact_lm_for_req(const EngineContext *ctx, int doSample);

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
);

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
);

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
);

void encode_vec_add(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> aBuf,
    id<MTLBuffer> bBuf,
    id<MTLBuffer> outBuf,
    uint32_t totH,
    uint32_t B
);

void encode_sb512(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> lBuf,
    const QMatSB *m,
    id<MTLBuffer> xBuf,
    id<MTLBuffer> oBuf,
    uint32_t B
);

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
);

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
);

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
);

void encode_copy_f32(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> srcBuf,
    id<MTLBuffer> dstBuf,
    uint32_t count
);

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
);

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
);
#endif

#if ENABLE_CROSS_LAYER_COLLAPSE
void encode_collapsed_pair(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    int layerIdx,
    uint32_t B,
    uint32_t st
);
#endif

void encode_exact_lmhead(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    uint32_t B,
    uint32_t stride
);
#endif

#endif /* LLM_INNER_LAYER_OPS_H */
