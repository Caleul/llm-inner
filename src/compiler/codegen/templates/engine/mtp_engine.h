#ifndef LLM_INNER_MTP_ENGINE_H
#define LLM_INNER_MTP_ENGINE_H

#include "engine_types.h"

#ifdef __OBJC__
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
);

void encode_warmup_mtp_slice(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    uint32_t startPos,
    uint32_t count,
    id<MTLBuffer> hBuf,
    size_t hOff,
    id<MTLBuffer> tokBuf,
    size_t tokOff
);

void warmup_mtp_kv_range(
    EngineContext *ctx,
    uint32_t startPos,
    uint32_t count,
    uint32_t warmHStartIdx,
    uint32_t warmTokStartIdx
);
#endif
#endif

#endif /* LLM_INNER_MTP_ENGINE_H */
