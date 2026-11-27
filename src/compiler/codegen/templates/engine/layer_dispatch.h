#ifndef LLM_INNER_LAYER_DISPATCH_H
#define LLM_INNER_LAYER_DISPATCH_H

#include "engine_types.h"

#ifdef __OBJC__
void encode_commit_delta_path(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    int mAct,
    int mScr,
    const uint32_t *path,
    int pathLen
);

void flush_pending_delta_commit(EngineContext *ctx, PendingDeltaCommit *pending);

#if HAS_DELTANET
void encode_deltanet_ab(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const LayerPack *L,
    uint32_t B,
    uint32_t st
);

void encode_deltanet_rec(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const LayerPack *L,
    int di,
    const TreeMetaHost *tm
);
#endif

void encode_attn_flash(
    EngineContext *ctx,
    id<MTLComputeCommandEncoder> enc,
    const LayerPack *L,
    int ai,
    const AttnTreeHost *ap
);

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
);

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
);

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
);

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
);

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
);
#endif

#endif /* LLM_INNER_LAYER_DISPATCH_H */
