/* Auto-generated Metal/Objective-C backend and CLI. */
#include "engine.h"
/* === engine/bpe_tokenizer.h === */
#ifndef LLM_INNER_BPE_TOKENIZER_H
#define LLM_INNER_BPE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#define BPE_MAGIC 0x42504531u
#define BPE_EMPTY_RANK 0xFFFFFFFFu

typedef struct {
    uint64_t pairKey;
    uint32_t rank;
    uint32_t mergedId;
} BpeMergeSlot;

/* v3 appends the tokenizer plan (pretokenizer id, normalizer id, pattern). */
#define BPE_VERSION 3u
#define BPE_SPECIAL_CONTROL 1u /* role/turn token: only recognized in template markup */

#define BPE_PRETOK_QWEN2 0u
#define BPE_PRETOK_LLAMA3 1u
#define BPE_PRETOK_CUSTOM 2u
#define BPE_PRETOK_NONE 3u

#define BPE_NORM_NONE 0u
#define BPE_NORM_NFC 1u
#define BPE_NORM_NFKC 2u

typedef struct {
    uint32_t tokenId;
    uint32_t strOff;
    uint32_t strLen;
    uint32_t flags;
} BpeSpecialEntry;

typedef struct {
    const char *text;
    size_t len;
    int trusted;
} BpeSegment;

typedef struct {
    int loaded;
    uint32_t version;
    uint32_t tableCap;
    uint32_t numSpecial;
    uint32_t chatTemplateKind; /* 0=chatml, 1=llama3, 2=raw */
    uint32_t pretokenizerId;
    uint32_t normalizerId;
    const char *pretokenizerPattern;
    uint32_t pretokenizerPatternLen;
    uint32_t byteTokenId[256];
    const BpeMergeSlot *slots;
    const BpeSpecialEntry *specials;
    const uint8_t *specialBlob;
    uint8_t *ownedBuf;
} BpeEncoder;

int bpe_load_mem(BpeEncoder *enc, const uint8_t *data, size_t size);
int bpe_load_file(BpeEncoder *enc, const char *path);
void bpe_free(BpeEncoder *enc);

int bpe_effort_index(const char *effort);
const char *bpe_effort_name(int effortIdx);
/* Encodes trusted text: every added token, control tokens included, is recognized. */
uint32_t bpe_encode(const BpeEncoder *enc, const char *utf8, uint32_t *outIds, uint32_t maxIds);
uint32_t bpe_encode_segments(const BpeEncoder *enc, const BpeSegment *segs, size_t nSegs,
                             uint32_t *outIds, uint32_t maxIds);
uint32_t bpe_encode_effort_prefix(const BpeEncoder *enc, int effortIdx, uint32_t *outIds, uint32_t maxIds);
uint32_t bpe_encode_chat_fast(
    const BpeEncoder *enc,
    const uint32_t effortVec[3][64],
    const uint32_t effortLen[3],
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort,
    uint32_t *outIds,
    uint32_t maxIds
);
char *bpe_format_chat(
    uint32_t templateKind,
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort
);

#endif /* LLM_INNER_BPE_TOKENIZER_H */


/* === engine/draft_api.h === */
#ifndef LLM_INNER_DRAFT_API_H
#define LLM_INNER_DRAFT_API_H

#include <stdint.h>

typedef void *(*LlmDraftCreateFn)(
    const char *weightsPath,
    uint32_t maxCtx,
    uint32_t prefillB,
    int useExactLm,
    int mipsK
);
typedef uint32_t (*LlmDraftVocabFn)(void *handle);
typedef int (*LlmDraftPrefillFn)(void *handle, const uint32_t *toks, uint32_t len);
typedef int (*LlmDraftFeedFn)(void *handle, const uint32_t *toks, uint32_t count, uint32_t startPos);
typedef int (*LlmDraftProposeFn)(
    void *handle,
    uint32_t startTok,
    uint32_t startPos,
    uint32_t maxD,
    uint32_t *outToks
);
typedef int (*LlmDraftCommitFn)(void *handle, int acc, uint32_t newPos);
typedef void (*LlmDraftDestroyFn)(void *handle);

typedef struct {
    void *dlHandle;
    void *draftHandle;
    uint32_t vocabSize;
    LlmDraftCreateFn createFn;
    LlmDraftVocabFn vocabFn;
    LlmDraftPrefillFn prefillFn;
    LlmDraftFeedFn feedFn;
    LlmDraftProposeFn proposeFn;
    LlmDraftCommitFn commitFn;
    LlmDraftDestroyFn destroyFn;
} LlmDraftClient;

int llm_draft_client_open(
    LlmDraftClient *client,
    const char *artifactDir,
    uint32_t expectedVocab,
    uint32_t maxCtx
);
void llm_draft_client_close(LlmDraftClient *client);

#endif /* LLM_INNER_DRAFT_API_H */


/* === engine/engine_metal_types.h === */
#ifndef LLM_INNER_ENGINE_METAL_TYPES_H
#define LLM_INNER_ENGINE_METAL_TYPES_H

/*
 * Metal backend-only runtime types. The portable ABI lives in engine.h;
 * EngineContext is private to engine_metal.m and is reached through
 * EngineState.backend by the BackendOps implementation.
 */

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct {
    uint32_t kind, layerIdx;
    id<MTLBuffer> buf;
    size_t inNormOff, postNormOff;
    size_t convWOff, aLogOff, dtBiasOff, headNormOff, wAOff, wBOff;
    QMatSB wQkv, wZ;
    size_t qNormOff, kNormOff;
    QMatSB wQ, wK, wV;
    QMatSB wO, wGate, wUp, wDown;
} LayerPack;

typedef struct {
    uint32_t gSize, concatOrder, ropeOffset;
    id<MTLBuffer> buf;
    size_t preNormEmbOff, preNormHidOff, inNormOff, postNormOff, qNormOff, kNormOff, outNormOff;
    QMatSB fc, wQ, wK, wV, wO, wGate, wUp, wDown;
} MtpPack;

typedef struct {
    id<MTLComputePipelineState> pRms, pRmsInv, pResRms, pResRmsInv, pScaleXT;
    id<MTLComputePipelineState> pCopyF32, pAdd, pAdd4, pSwiglu, pSwigluTiled, pEmbGath, pMtpCat;
    id<MTLComputePipelineState> pEmbGathI8, pMtpCatI8;
    id<MTLComputePipelineState> pSbK1, pSbB4, pSbB6, pSbB8, pSbB16, pSbB32, pSbB64;
    id<MTLComputePipelineState> pSbB128r;
    id<MTLComputePipelineState> pSbResK1, pSbResB4, pSbResB6, pSbResB8, pSbResB16, pSbResB32, pSbResB64;
    id<MTLComputePipelineState> pSbResB128, pSbResB128e;
    id<MTLComputePipelineState> pSbGateUpK1, pSbGateUpB4, pSbGateUpB6, pSbGateUpB8, pSbGateUpB16, pSbGateUpB32, pSbGateUpB64;
    id<MTLComputePipelineState> pSbGateUpB128;
    id<MTLComputePipelineState> pSmallMv, pSmallAbFused, pSmallAbMma;
    id<MTLComputePipelineState> pDConv, pDQK, pDRec, pDPrefChunk, pDPrefNorm, pDCommit;
    id<MTLComputePipelineState> pDWyB8, pDWyB16, pDCommitWy;
    id<MTLComputePipelineState> pPrepKV, pFlash, pFlashAot, pFlashPref, pPrepMtp2, pFlMtp2, pFlMtp2Aot;
    id<MTLComputePipelineState> pFlashGqa2S, pFlashMerge2;
    id<MTLComputePipelineState> pExactMma, pExactArg, pExactQpack;
    id<MTLComputePipelineState> pMipsF, pMipsTK, pMipsPr, pMipsTop2, pMipsProbeQpack;
    id<MTLComputePipelineState> pEmbGathQpack, pMtpCatQpack;
    id<MTLComputePipelineState> pSbH2K1, pSbH2B4, pSbH2B6, pSbH2B8;
    id<MTLComputePipelineState> pSbH3K1, pSbH3B4, pSbH3B6, pSbH3B8;
    id<MTLComputePipelineState> pColF16, pColLr1;
} EnginePipelines;

typedef struct {
    int firstLayer, secondLayer;
    uint32_t rank, strategyId;
    float relError, cosSim;
    id<MTLBuffer> bufW, bufVt, bufU, bufBias;
} CollapsePairMetal;

#define METAL_PREFIX_MAX_SLOTS 16

typedef struct {
    uint8_t *deltaM;
    uint8_t *deltaC;
    int deltaHalf;
    __fp16 *kCache;
    __fp16 *vCache;
    float *kScale;
    float *vScale;
    int kvInt8;
    __fp16 *mtpK;
    __fp16 *mtpV;
    uint32_t kvCapLen;
    uint32_t mtpKvCapLen;
    uint32_t mtpLen;
    uint32_t len;
    float lastH[HIDDEN];
} MetalPrefixStore;

typedef struct {
    EngineState *state;
    EngineConfig cfg; /* mirror of state->cfg; immutable after init */
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id residencySet;
    size_t lockedBytes;
    int usingBundle;
    int bundleFd;
    uint8_t *bundleBase;
    size_t bundleSize;
    uint32_t bundleCount;
    const LmwEntry *bundleEntries;
    EnginePipelines pipe;

    BpeEncoder bpe;
    int embFd;
    __fp16 *embedH;
    size_t embedAligned;
    int embedI8;
    int embedQpack;
    size_t embedDataOff;
    size_t embedScaleOff;
    size_t embedCbOff;
    uint32_t embedBits;
    uint32_t embedLevels;
    uint32_t embedRowBytes;
    id<MTLBuffer> bufEmbed;
    id<MTLBuffer> bufFinalNorm;

    LayerPack layers[NUM_LAYERS];
    int deltaIdOf[NUM_LAYERS];
    int attnIdOf[NUM_LAYERS];
    size_t totalLayerBytes;

    MtpPack mtp;
    size_t mtpBytes;

    id<MTLBuffer> bufAotQNorm[ATTN_KV_MAIN_SLOTS];
    id<MTLBuffer> bufAotMtpQNorm;
    id<MTLBuffer> bufAotExpALog[DELTANET_BUF_SLOTS];
    size_t aotZeroUlpBytes;

    id<MTLBuffer> bufLmPack;
    size_t lmFileSz;
    uint32_t totalPacked;
    uint32_t mipsRowCap;
    int lmCodec;
    uint32_t lmBits;
    uint32_t lmLevels;
    uint32_t lmRowBytes;
    size_t lmCbOff, lmDataOff, lmFineCOff, lmFineOffOff, lmTokIdsOff;
    size_t lmWOff, lmScOff;

    id<MTLBuffer> bufInvFreq;
    id<MTLBuffer> bufRopeTab; /* [cos(maxCtx*ROPE_HALF) | sin(maxCtx*ROPE_HALF)] */

    size_t deltaMBytesPerLayer;
    size_t deltaCBytesPerLayer;
    size_t deltaMSlotBytes;
    size_t deltaCSlotBytes;
    size_t repKStride, repVStride, repABStride;
    id<MTLBuffer> bufDeltaM[DELTANET_BUF_SLOTS];
    id<MTLBuffer> bufDeltaC[DELTANET_BUF_SLOTS];
    id<MTLBuffer> bufRepK, bufRepV, bufRepA, bufRepB;

    id<MTLBuffer> bufKCache[ATTN_KV_TOTAL_SLOTS];
    id<MTLBuffer> bufVCache[ATTN_KV_TOTAL_SLOTS];
#if MODEL_KV_INT8
    id<MTLBuffer> bufKScale[ATTN_KV_TOTAL_SLOTS];
    id<MTLBuffer> bufVScale[ATTN_KV_TOTAL_SLOTS];
#endif

    id<MTLBuffer> bInToks, bH, bR, bRmsInv, bXnXT, bQkv, bZ, bA, bB;
    id<MTLBuffer> bKraw, bVraw, bMixed, bQn, bKn, bMixXT, bOout;
    id<MTLBuffer> bGate, bUp, bActXT, bDown;

    id<MTLBuffer> bMtpCat, bMtpH, bMtpTok, bMtpT2, bDummyU;
    /* bWarmH/bWarmTok are only used by the MTP catch-up tail (<= MAX_B tokens) and by
     * per-chunk token staging during prefill; prompt-sized hidden staging was removed (F6-T06). */
    id<MTLBuffer> bWarmH, bWarmTok;
    id<MTLBuffer> bPrefToks; /* 4 chunk slots of prefillCap+1 tokens for pipelined prefill */
    uint32_t warmCap;
    uint32_t prefillCap; /* scratch batch capacity: max(cfg.prefillB, MAX_B), capped at MAX_PREFILL_B */

    id<MTLBuffer> bExactSc, bFScores, bRowMap, bRowCnt, bDispArgs, bPScore, bBestTok;
    id<MTLBuffer> bFlashPart; /* F5-T03: split-K partial softmax states */

    PendingDeltaCommit pending;
    uint32_t mtpKvCatchupStart;
    uint32_t mtpKvCatchupCount;

    MetalPrefixStore prefixStores[METAL_PREFIX_MAX_SLOTS];

    CollapsePairMetal collapsePairs[NUM_LAYERS];
    int collapsePairIndexOf[NUM_LAYERS];
    uint32_t collapseNumPairs;
    uint32_t collapseMaxRank;
    size_t collapseBytes;
    id<MTLBuffer> bCollapseMid;

    int dumpPairLayer;
    void *dumpPairFile;
    id<MTLBuffer> bDumpIn;
    id<MTLBuffer> bDumpOut;
    uint32_t dumpLastB;

    LlmDraftClient draftClient;
    int hasDraftClient;

    double loadMs;
    double shaderMs;
    int shaderCacheState; /* 0=off/miss, 1=loaded from disk, 2=written after boot */
} EngineContext;
#endif /* __OBJC__ */

#endif /* LLM_INNER_ENGINE_METAL_TYPES_H */


/* === engine/qpack_format.h === */
#ifndef LLM_INNER_QPACK_FORMAT_H
#define LLM_INNER_QPACK_FORMAT_H

#include <stdint.h>

#define QPACK_MAGIC 0x314b5051u
#define QPACK_VERSION 1u
#define QPACK_HEADER_BYTES 64u
#define QPACK_GROUP 64u
#define QPACK_SB 512u
#define QPACK_FLAG_CLUSTERED 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;
    uint32_t group;
    uint32_t levels;
    uint32_t totalPacked;
    uint32_t headerBytes;
    uint32_t cbOff;
    uint32_t dataOff;
    uint32_t fineCOff;
    uint32_t fineOffOff;
    uint32_t tokIdsOff;
    uint32_t flags;
    uint32_t reserved;
} QpackHeader;

static inline uint32_t qpack_row_bytes(uint32_t cols, uint32_t bits) {
    return (cols / QPACK_SB) * (16u + 64u * bits);
}

static inline uint32_t qpack_code_bytes(uint32_t bits) {
    return 64u * bits;
}

#endif /* LLM_INNER_QPACK_FORMAT_H */


/* === engine/trace.h === */
#ifndef LLM_INNER_TRACE_H
#define LLM_INNER_TRACE_H


#ifdef __OBJC__
#import <Metal/Metal.h>

void engine_trace_install(EngineContext *ctx);
void engine_trace_reset(EngineContext *ctx);
void engine_trace_snapshot(EngineContext *ctx, EngineTraceDelta *out);

#endif /* __OBJC__ */

#endif /* LLM_INNER_TRACE_H */


/* === engine/aot_constants.h === */
#ifndef LLM_INNER_AOT_CONSTANTS_H
#define LLM_INNER_AOT_CONSTANTS_H


/* Builds exact 0-ULP AOT constant buffers (~26 KB):
 *   - qNorm * (1 / sqrt(ATTN_HD)) for full-attention layers and MTP head
 *   - expf(aLog) for DeltaNet layers */
int aot_constants_build(EngineContext *ctx);

#endif /* LLM_INNER_AOT_CONSTANTS_H */


/* === engine/metal_runtime.h === */
#ifndef LLM_INNER_METAL_RUNTIME_H
#define LLM_INNER_METAL_RUNTIME_H


int metal_context_init(EngineState *st, const EngineConfig *cfg);
int metal_load_weights(EngineState *st);
int metal_alloc(EngineState *st);
void metal_context_free(EngineState *st);
int metal_reset_state(EngineState *st);
const LmwEntry *bundle_find_entry(const EngineContext *ctx, const char *name);

#endif /* LLM_INNER_METAL_RUNTIME_H */


/* === engine/metal_prefix.h === */
#ifndef LLM_INNER_METAL_PREFIX_H
#define LLM_INNER_METAL_PREFIX_H


int metal_prefix_save(EngineState *st, int slot, uint32_t len, int activeSlot, int activeMSlot,
                      const float *lastH, int pinned);
int metal_prefix_restore(EngineState *st, int slot, float *outLastH);
void metal_prefix_release(EngineState *st, int slot);
size_t metal_prefix_bytes(EngineState *st);

#endif /* LLM_INNER_METAL_PREFIX_H */


/* === engine/layer_ops.h === */
#ifndef LLM_INNER_LAYER_OPS_H
#define LLM_INNER_LAYER_OPS_H


#ifdef __OBJC__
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


/* === engine/layer_dispatch.h === */
#ifndef LLM_INNER_LAYER_DISPATCH_H
#define LLM_INNER_LAYER_DISPATCH_H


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


/* === engine/mtp_engine.h === */
#ifndef LLM_INNER_MTP_ENGINE_H
#define LLM_INNER_MTP_ENGINE_H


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


/* === engine/profiler.h === */
#ifndef LLM_INNER_PROFILER_H
#define LLM_INNER_PROFILER_H


void engine_run_profile(EngineContext *ctx);

#endif /* LLM_INNER_PROFILER_H */


/* === engine/forward_pass.h === */
#ifndef LLM_INNER_FORWARD_PASS_H
#define LLM_INNER_FORWARD_PASS_H


int metal_prefill(EngineState *st, const PrefillRequest *req, PrefillResult *out);
int metal_forward_tree(EngineState *st, const TreeRequest *req, TreeResult *out);
int metal_mtp_draft(EngineState *st, const MtpDraftRequest *req, MtpDraftResult *out);
int metal_commit_delta(EngineState *st, const CommitRequest *req);
int metal_warmup_mtp(EngineState *st, const MtpWarmupRequest *req);
int metal_mtp_catchup(EngineState *st, const MtpCatchupRequest *req);

/* Draft-library internal prefill helper. */
void run_prefill_segment(EngineContext *ctx, const uint32_t *tokens, uint32_t startPos,
                         uint32_t endPos, uint32_t matchLen, const float *prevLastH,
                         int *ioActiveSlot, int *ioActiveMSlot, int doLmHeadAtEnd,
                         int useExactLm, uint32_t *outLastB, uint32_t *outTok);

#endif /* LLM_INNER_FORWARD_PASS_H */


/* === engine/serve_stdio.h === */
#ifndef LLM_INNER_SERVE_STDIO_H
#define LLM_INNER_SERVE_STDIO_H


int engine_serve_stdio(EngineState *st);

#endif /* LLM_INNER_SERVE_STDIO_H */


#define EMBEDDED_METAL_SHADERS llm_inner_embedded_metal_shaders
static const char llm_inner_embedded_metal_shaders[] =
  "#include <metal_stdlib>\n"
  "#include <metal_simdgroup_matrix>\n"
  "using namespace metal;\n"
  "\n"
  "inline float fast_exp_m4(float z, uint useM4) {\n"
  "    if (!useM4) return exp(z);\n"
  "    float y = clamp(z * 1.44269504f, -126.0f, 126.0f);\n"
  "    float kf = floor(y);\n"
  "    int k = int(kf);\n"
  "    float f = y - kf;\n"
  "    float val;\n"
  "    if (f < 0.25f) val = 0.7568285f * f + 0.9986f;\n"
  "    else if (f < 0.50f) val = 0.9000258f * f + 0.9625f;\n"
  "    else if (f < 0.75f) val = 1.0703171f * f + 0.8770f;\n"
  "    else val = 1.2728287f * f + 0.7248f;\n"
  "    return val * as_type<float>(uint((k + 127) << 23));\n"
  "}\n"
  "inline float fast_sig(float x, uint useM4) { return 1.0f / (1.0f + fast_exp_m4(-x, useM4)); }\n"
  "#ifndef M_PWL_ACT_MODE\n"
  "#define M_PWL_ACT_MODE 0\n"
  "#endif\n"
  "\n"
  "inline float pwl_silu_mode(float x) {\n"
  "#if M_PWL_ACT_MODE == 1\n"
  "    // pwl_3seg (exact match to vertical-sram-megablock.planner.ts & CUDA)\n"
  "    if (x <= -5.5f) return 0.0f;\n"
  "    if (x <= -1.1f) return -0.082321f * x - 0.452767f;\n"
  "    if (x <=  0.6f) return  0.399475f * x + 0.077209f;\n"
  "    if (x <= 3.75f) return  1.089875f * x - 0.337031f;\n"
  "    return x;\n"
  "#elif M_PWL_ACT_MODE == 2\n"
  "    // pwl_5seg (exact match to vertical-sram-megablock.planner.ts & CUDA)\n"
  "    if (x <= -5.5f) return 0.0f;\n"
  "    if (x <= -2.1f) return -0.067383f * x - 0.370608f;\n"
  "    if (x <= -0.9f) return -0.059202f * x - 0.353427f;\n"
  "    if (x <= 0.25f) return  0.348426f * x + 0.013438f;\n"
  "    if (x <=  1.5f) return  0.900654f * x - 0.124619f;\n"
  "    if (x <=  4.5f) return  1.091213f * x - 0.410457f;\n"
  "    return x;\n"
  "#elif M_PWL_ACT_MODE == 3\n"
  "    // hard_swish\n"
  "    if (x <= -3.0f) return 0.0f;\n"
  "    if (x >=  3.0f) return x;\n"
  "    return x * (x + 3.0f) * (1.0f / 6.0f);\n"
  "#elif M_PWL_ACT_MODE == 4\n"
  "    // relu_approx\n"
  "    return max(0.0f, x);\n"
  "#else\n"
  "    return x;\n"
  "#endif\n"
  "}\n"
  "\n"
  "inline float fast_silu(float x, uint useM4) {\n"
  "#if M_PWL_ACT_MODE != 0\n"
  "    (void)useM4;\n"
  "    return pwl_silu_mode(x);\n"
  "#else\n"
  "    return x * fast_sig(x, useM4);\n"
  "#endif\n"
  "}\n"
  "inline float fast_softplus(float x, uint useM4) {\n"
  "    if (x > 20.0f) return x;\n"
  "    if (x < -20.0f) return fast_exp_m4(x, useM4);\n"
  "    return log(1.0f + fast_exp_m4(x, useM4));\n"
  "}\n"
  "\n"
  "// Precise helpers for the DeltaNet gates. These feed decay = exp(-exp(A_log) * softplus(a + dt_bias)),\n"
  "// which compounds once per token in the recurrent state, so they never use the piecewise approximation.\n"
  "inline float precise_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }\n"
  "\n"
  "// softplus(x) = max(x, 0) + log1p(exp(-|x|)), with log1p(t) evaluated as log(u) * t / (u - 1), u = 1 + t.\n"
  "inline float precise_softplus(float x) {\n"
  "    if (x > 20.0f) return x;\n"
  "    float t = precise::exp(-fabs(x));\n"
  "    float u = 1.0f + t;\n"
  "    float l1p = (u == 1.0f) ? t : precise::log(u) * (t / (u - 1.0f));\n"
  "    return max(x, 0.0f) + l1p;\n"
  "}\n"
  "\n"
  "inline float deltanet_decay(float aLogExp, float aPlusDt) {\n"
  "    return precise::exp(-aLogExp * precise_softplus(aPlusDt));\n"
  "}\n"
  "\n"
  "struct GemvP { uint rows; uint cols; uint B; uint nSB; };\n"
  "struct NormP { uint H; uint stride; uint B; uint pad; };\n"
  "struct SwiP  { uint N; uint B; uint stride; uint useM4; };\n"
  "struct SmallP { uint rows; uint cols; uint B; uint stride; };\n"
  "struct GemvResP    { uint rows; uint cols; uint B; uint nSB; uint stride; uint writeRowMajor; uint pad0; uint pad1; };\n"
  "struct GemvGateUpP { uint rows; uint cols; uint B; uint nSB; uint stride; uint useM4; uint pad0; uint pad1; };\n"
  "\n"
  "// 1. RMSNorm writing directly to XT[H, stride] (stride=1 for B=1, 4 for B=2..4, 8 for B=5..8)!\n"
  "kernel void rmsnorm_to_xt(\n"
  "    device const float *X [[buffer(0)]],\n"
  "    device const float *W [[buffer(1)]],\n"
  "    device half        *Y [[buffer(2)]],\n"
  "    constant NormP     &P [[buffer(3)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sSum[8];\n"
  "    device const float *xr = X + (ulong)b * P.H;\n"
  "    float ss = 0.0f;\n"
  "    for (uint i = tid; i < P.H; i += 256u) { float v = xr[i]; ss += v * v; }\n"
  "    ss = simd_sum(ss);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "        sSum[0] = rsqrt(tot / float(P.H) + M_RMS_EPS);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float inv = sSum[0];\n"
  "    uint st = P.stride;\n"
  "    for (uint i = tid; i < P.H; i += 256u) {\n"
  "        Y[(ulong)i * st + b] = half(xr[i] * inv * W[i]);\n"
  "    }\n"
  "}\n"
  "\n"
  "// 1b. Prefill RMSNorm pass 1: float4 sum-of-squares -> Inv[B] (high occupancy for B >= 16)\n"
  "kernel void rmsnorm_inv(\n"
  "    device const float4 *X [[buffer(0)]],\n"
  "    device float        *Inv [[buffer(1)]],\n"
  "    constant NormP      &P [[buffer(2)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sSum[8];\n"
  "    uint H4 = P.H >> 2;\n"
  "    device const float4 *xr = X + (ulong)b * H4;\n"
  "    float ss = 0.0f;\n"
  "    for (uint i = tid; i < H4; i += 256u) {\n"
  "        float4 v = xr[i];\n"
  "        ss += dot(v, v);\n"
  "    }\n"
  "    ss = simd_sum(ss);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float tot = (sSum[0] + sSum[1] + sSum[2] + sSum[3]) +\n"
  "                    (sSum[4] + sSum[5] + sSum[6] + sSum[7]);\n"
  "        Inv[b] = rsqrt(tot / float(P.H) + M_RMS_EPS);\n"
  "    }\n"
  "}\n"
  "\n"
  "// 2. Residual Add + RMSNorm fused -> writes R[b, H] (f32) and Y_xt[H, stride] (half)!\n"
  "kernel void res_add_rmsnorm_to_xt(\n"
  "    device const float *H_in [[buffer(0)]],\n"
  "    device const float *O_in [[buffer(1)]],\n"
  "    device const float *W [[buffer(2)]],\n"
  "    device float       *R_out [[buffer(3)]],\n"
  "    device half        *Y_out [[buffer(4)]],\n"
  "    constant NormP     &P [[buffer(5)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sSum[8];\n"
  "    ulong off = (ulong)b * P.H;\n"
  "    float ss = 0.0f;\n"
  "    for (uint i = tid; i < P.H; i += 256u) {\n"
  "        float v = H_in[off + i] + O_in[off + i];\n"
  "        R_out[off + i] = v;\n"
  "        ss += v * v;\n"
  "    }\n"
  "    ss = simd_sum(ss);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "        sSum[0] = rsqrt(tot / float(P.H) + M_RMS_EPS);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float inv = sSum[0];\n"
  "    uint st = P.stride;\n"
  "    for (uint i = tid; i < P.H; i += 256u) {\n"
  "        Y_out[(ulong)i * st + b] = half(R_out[off + i] * inv * W[i]);\n"
  "    }\n"
  "}\n"
  "\n"
  "// 2b. Prefill Residual Add + RMSNorm pass 1: float4 add -> R_out[B, H] + Inv[B]\n"
  "kernel void res_add_rmsnorm_inv(\n"
  "    device const float4 *H_in [[buffer(0)]],\n"
  "    device const float4 *O_in [[buffer(1)]],\n"
  "    device float4       *R_out [[buffer(2)]],\n"
  "    device float        *Inv [[buffer(3)]],\n"
  "    constant NormP      &P [[buffer(4)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sSum[8];\n"
  "    uint H4 = P.H >> 2;\n"
  "    ulong off = (ulong)b * H4;\n"
  "    float ss = 0.0f;\n"
  "    for (uint i = tid; i < H4; i += 256u) {\n"
  "        float4 v = H_in[off + i] + O_in[off + i];\n"
  "        R_out[off + i] = v;\n"
  "        ss += dot(v, v);\n"
  "    }\n"
  "    ss = simd_sum(ss);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float tot = (sSum[0] + sSum[1] + sSum[2] + sSum[3]) +\n"
  "                    (sSum[4] + sSum[5] + sSum[6] + sSum[7]);\n"
  "        Inv[b] = rsqrt(tot / float(P.H) + M_RMS_EPS);\n"
  "    }\n"
  "}\n"
  "\n"
  "// 2c. Shared coalesced 32x32 tiled scale + transpose -> Y[H, stride] (half) for prefill B >= 16!\n"
  "kernel void scale_to_xt_tiled(\n"
  "    device const float *X [[buffer(0)]],\n"
  "    device const float *W [[buffer(1)]],\n"
  "    device const float *Inv [[buffer(2)]],\n"
  "    device half        *Y [[buffer(3)]],\n"
  "    constant NormP     &P [[buffer(4)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    threadgroup half sTile[32][33];\n"
  "    uint i0 = gid.x * 32u, b0 = gid.y * 32u;\n"
  "    uint blk = min(32u, P.B - b0);\n"
  "    uint nI  = min(32u, P.H - i0);\n"
  "    uint i = i0 + lane;\n"
  "    if (lane < nI) {\n"
  "        float w = W[i];\n"
  "        for (uint m = sg; m < blk; m += 4u) {\n"
  "            sTile[lane][m] = half(X[(ulong)(b0 + m) * P.H + i] * Inv[b0 + m] * w);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (lane < blk) {\n"
  "        uint st = P.stride;\n"
  "        for (uint r = sg; r < nI; r += 4u) {\n"
  "            Y[(ulong)(i0 + r) * st + (b0 + lane)] = sTile[r][lane];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 3. Residual Add only: Out = A + B\n"
  "kernel void copy_f32(\n"
  "    device const float *Src [[buffer(0)]],\n"
  "    device float       *Dst [[buffer(1)]],\n"
  "    constant uint      &N   [[buffer(2)]],\n"
  "    uint i [[thread_position_in_grid]]\n"
  ") {\n"
  "    if (i < N) Dst[i] = Src[i];\n"
  "}\n"
  "\n"
  "kernel void vec_add_f32(\n"
  "    device const float *A [[buffer(0)]],\n"
  "    device const float *B [[buffer(1)]],\n"
  "    device float       *Out [[buffer(2)]],\n"
  "    constant uint      &N [[buffer(3)]],\n"
  "    uint i [[thread_position_in_grid]]\n"
  ") {\n"
  "    if (i < N) Out[i] = A[i] + B[i];\n"
  "}\n"
  "\n"
  "// 3b. Vectorized float4 Residual Add for prefill B >= 16\n"
  "kernel void vec_add_f32_v4(\n"
  "    device const float4 *A [[buffer(0)]],\n"
  "    device const float4 *B [[buffer(1)]],\n"
  "    device float4       *Out [[buffer(2)]],\n"
  "    constant uint       &N4 [[buffer(3)]],\n"
  "    uint i [[thread_position_in_grid]]\n"
  ") {\n"
  "    if (i < N4) Out[i] = A[i] + B[i];\n"
  "}\n"
  "\n"
  "// 4. Fused SwiGLU writing directly to XT[N, stride]! (grid = ((N+255)/256, B, 1))\n"
  "kernel void swiglu_to_xt(\n"
  "    device const float *Gate [[buffer(0)]],\n"
  "    device const float *Up [[buffer(1)]],\n"
  "    device half        *Y [[buffer(2)]],\n"
  "    constant SwiP      &P [[buffer(3)]],\n"
  "    uint2 gid [[thread_position_in_grid]]\n"
  ") {\n"
  "    uint i = gid.x, b = gid.y;\n"
  "    if (i < P.N && b < P.B) {\n"
  "        ulong off = (ulong)b * P.N + i;\n"
  "        Y[(ulong)i * P.stride + b] = half(fast_silu(Gate[off], P.useM4) * Up[off]);\n"
  "    }\n"
  "}\n"
  "\n"
  "// 4b. Coalesced 32x32 tiled SwiGLU -> XT[N, stride] for prefill B >= 16!\n"
  "kernel void swiglu_to_xt_tiled(\n"
  "    device const float *Gate [[buffer(0)]],\n"
  "    device const float *Up [[buffer(1)]],\n"
  "    device half        *Y [[buffer(2)]],\n"
  "    constant SwiP      &P [[buffer(3)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    threadgroup half sTile[32][33];\n"
  "    uint i0 = gid.x * 32u, b0 = gid.y * 32u;\n"
  "    uint blk = min(32u, P.B - b0);\n"
  "    uint nI  = min(32u, P.N - i0);\n"
  "    uint i = i0 + lane;\n"
  "    if (lane < nI) {\n"
  "        for (uint m = sg; m < blk; m += 4u) {\n"
  "            ulong off = (ulong)(b0 + m) * P.N + i;\n"
  "            sTile[lane][m] = half(fast_silu(Gate[off], P.useM4) * Up[off]);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (lane < blk) {\n"
  "        uint st = P.stride;\n"
  "        for (uint r = sg; r < nI; r += 4u) {\n"
  "            Y[(ulong)(i0 + r) * st + (b0 + lane)] = sTile[r][lane];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 5. GPU Embedding Gather -> float[B, 5120] (for main model prefill/verify!)\n"
  "kernel void embed_gather_f32(\n"
  "    device const half *Embed [[buffer(0)]],\n"
  "    device const uint *Toks [[buffer(1)]],\n"
  "    device float      *Out [[buffer(2)]],\n"
  "    constant uint     &B [[buffer(3)]],\n"
  "    uint2 gid [[thread_position_in_grid]]\n"
  ") {\n"
  "    uint i = gid.x, b = gid.y;\n"
  "    if (i < M_HIDDEN && b < B) {\n"
  "        Out[(ulong)b * M_HIDDEN + i] = float(Embed[(ulong)Toks[b] * M_HIDDEN + i]);\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void embed_gather_i8(\n"
  "    device const char  *Embed [[buffer(0)]],\n"
  "    device const half  *Scales [[buffer(1)]],\n"
  "    device const uint  *Toks [[buffer(2)]],\n"
  "    device float       *Out [[buffer(3)]],\n"
  "    constant uint      &B [[buffer(4)]],\n"
  "    uint2 gid [[thread_position_in_grid]]\n"
  ") {\n"
  "    uint i = gid.x, b = gid.y;\n"
  "    if (i < M_HIDDEN && b < B) {\n"
  "        uint tok = Toks[b];\n"
  "        float scale = float(Scales[tok * (M_HIDDEN / 64u) + (i / 64u)]);\n"
  "        Out[(ulong)b * M_HIDDEN + i] = float((int)Embed[(ulong)tok * M_HIDDEN + i]) * scale;\n"
  "    }\n"
  "}\n"
  "\n"
  "// 6. MTP Concat + Norm (fp16 and i8 embedding variants).\n"
  "struct MtpCatP { uint concatHE; uint B; uint stride; uint copyH0; };\n"
  "\n"
  "// 6a. MTP Concat + Norm with 8-bit embedding (int8 row * per-row scale).\n"
  "kernel void mtp_concat_norm_gpu_i8(\n"
  "    device const char  *Embed [[buffer(0)]],\n"
  "    device const half  *EScales [[buffer(1)]],\n"
  "    device const uint  *TokIds [[buffer(2)]],\n"
  "    device const float *H_in [[buffer(3)]],\n"
  "    device const float *wE [[buffer(4)]],\n"
  "    device const float *wH [[buffer(5)]],\n"
  "    device half        *Out [[buffer(6)]],\n"
  "    constant MtpCatP   &P [[buffer(7)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sE[8], sH[8];\n"
  "    uint tok = TokIds[b];\n"
  "    uint nGrp = M_HIDDEN / 64u;\n"
  "    device const char *eRow = Embed + (ulong)tok * M_HIDDEN;\n"
  "    device const float *hRow = H_in + (ulong)(P.copyH0 ? 0u : b) * M_HIDDEN;\n"
  "    float sse = 0.0f, ssh = 0.0f;\n"
  "    for (uint i = tid; i < M_HIDDEN; i += 256u) {\n"
  "        float scale = float(EScales[tok * nGrp + (i / 64u)]);\n"
  "        float ve = float((int)eRow[i]) * scale; sse += ve * ve;\n"
  "        float vh = hRow[i]; ssh += vh * vh;\n"
  "    }\n"
  "    sse = simd_sum(sse); ssh = simd_sum(ssh);\n"
  "    if (lane == 0u) { sE[sg] = sse; sH[sg] = ssh; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float te = sE[0]+sE[1]+sE[2]+sE[3]+sE[4]+sE[5]+sE[6]+sE[7];\n"
  "        float th = sH[0]+sH[1]+sH[2]+sH[3]+sH[4]+sH[5]+sH[6]+sH[7];\n"
  "        sE[0] = rsqrt(te / float(M_HIDDEN) + M_RMS_EPS);\n"
  "        sH[0] = rsqrt(th / float(M_HIDDEN) + M_RMS_EPS);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float invE = sE[0], invH = sH[0];\n"
  "    uint eOff = P.concatHE ? M_HIDDEN : 0u;\n"
  "    uint hOff = P.concatHE ? 0u : M_HIDDEN;\n"
  "    uint st = P.stride;\n"
  "    for (uint i = tid; i < M_HIDDEN; i += 256u) {\n"
  "        float scale = float(EScales[tok * nGrp + (i / 64u)]);\n"
  "        float ve = float((int)eRow[i]) * scale;\n"
  "        Out[(ulong)(eOff + i) * st + b] = half(ve * invE * wE[i]);\n"
  "        Out[(ulong)(hOff + i) * st + b] = half(hRow[i] * invH * wH[i]);\n"
  "    }\n"
  "}\n"
  "// 6b. MTP Concat + Norm with fp16 embedding.\n"
  "kernel void mtp_concat_norm_gpu(\n"
  "    device const half  *Embed [[buffer(0)]],\n"
  "    device const uint  *TokIds [[buffer(1)]], // [B] token IDs\n"
  "    device const float *H_in [[buffer(2)]],   // [B, 5120] (if copyH0=1, both b=0,1 read H_in[0]!)\n"
  "    device const float *wE [[buffer(3)]],\n"
  "    device const float *wH [[buffer(4)]],\n"
  "    device half        *Out [[buffer(5)]],    // XT[10240, stride]\n"
  "    constant MtpCatP   &P [[buffer(6)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sE[8], sH[8];\n"
  "    uint tok = TokIds[b];\n"
  "    device const half *eRow = Embed + (ulong)tok * M_HIDDEN;\n"
  "    device const float *hRow = H_in + (ulong)(P.copyH0 ? 0u : b) * M_HIDDEN;\n"
  "    float sse = 0.0f, ssh = 0.0f;\n"
  "    for (uint i = tid; i < M_HIDDEN; i += 256u) {\n"
  "        float ve = float(eRow[i]); sse += ve * ve;\n"
  "        float vh = hRow[i];        ssh += vh * vh;\n"
  "    }\n"
  "    sse = simd_sum(sse); ssh = simd_sum(ssh);\n"
  "    if (lane == 0u) { sE[sg] = sse; sH[sg] = ssh; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float te = sE[0]+sE[1]+sE[2]+sE[3]+sE[4]+sE[5]+sE[6]+sE[7];\n"
  "        float th = sH[0]+sH[1]+sH[2]+sH[3]+sH[4]+sH[5]+sH[6]+sH[7];\n"
  "        sE[0] = rsqrt(te / float(M_HIDDEN) + M_RMS_EPS);\n"
  "        sH[0] = rsqrt(th / float(M_HIDDEN) + M_RMS_EPS);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float invE = sE[0], invH = sH[0];\n"
  "    uint eOff = P.concatHE ? M_HIDDEN : 0u;\n"
  "    uint hOff = P.concatHE ? 0u : M_HIDDEN;\n"
  "    uint st = P.stride;\n"
  "    for (uint i = tid; i < M_HIDDEN; i += 256u) {\n"
  "        Out[(ulong)(eOff + i) * st + b] = half(float(eRow[i]) * invE * wE[i]);\n"
  "        Out[(ulong)(hOff + i) * st + b] = half(hRow[i] * invH * wH[i]);\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 7. BIT-EXACT Superblock512 LUT4b Kernels across B=1..8!\n"
  "//    ALL 4 kernels perform the IDENTICAL 16 half FMAs per lane per SB,\n"
  "//    then multiply by float(sc) and accumulate into float, then simd_sum!\n"
  "//    Result: ZERO ULP difference between B=1, B=2..4, B=5..6, and B=7..8!\n"
  "// =========================================================================\n"
  "kernel void sb512_k1_match(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half  *X [[buffer(2)]],    // [cols] (stride=1)\n"
  "    device float       *O [[buffer(3)]],    // [rows]\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r = tg * 4u + sg;\n"
  "    if (r >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    device const uint4 *rowSB = SB + (ulong)r * P.nSB * 17u;\n"
  "    float acc = 0.0f;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        half sc = ((device const half *)p)[grp];\n"
  "        uint2 pk = ((device const uint2 *)(p + 1u))[lane]; // 256B coalesced across 32 lanes!\n"
  "        device const half4 *xp = (device const half4 *)(X + sb * 512u + lane * 16u);\n"
  "        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];\n"
  "        half h = 0.0h;\n"
  "        h = fma(CB16[(pk.x >>  0u) & 15u], x0.x, h);\n"
  "        h = fma(CB16[(pk.x >>  4u) & 15u], x0.y, h);\n"
  "        h = fma(CB16[(pk.x >>  8u) & 15u], x0.z, h);\n"
  "        h = fma(CB16[(pk.x >> 12u) & 15u], x0.w, h);\n"
  "        h = fma(CB16[(pk.x >> 16u) & 15u], x1.x, h);\n"
  "        h = fma(CB16[(pk.x >> 20u) & 15u], x1.y, h);\n"
  "        h = fma(CB16[(pk.x >> 24u) & 15u], x1.z, h);\n"
  "        h = fma(CB16[(pk.x >> 28u) & 15u], x1.w, h);\n"
  "        h = fma(CB16[(pk.y >>  0u) & 15u], x2.x, h);\n"
  "        h = fma(CB16[(pk.y >>  4u) & 15u], x2.y, h);\n"
  "        h = fma(CB16[(pk.y >>  8u) & 15u], x2.z, h);\n"
  "        h = fma(CB16[(pk.y >> 12u) & 15u], x2.w, h);\n"
  "        h = fma(CB16[(pk.y >> 16u) & 15u], x3.x, h);\n"
  "        h = fma(CB16[(pk.y >> 20u) & 15u], x3.y, h);\n"
  "        h = fma(CB16[(pk.y >> 24u) & 15u], x3.z, h);\n"
  "        h = fma(CB16[(pk.y >> 28u) & 15u], x3.w, h);\n"
  "        acc += float(h) * float(sc);\n"
  "    }\n"
  "    acc = simd_sum(acc);\n"
  "    if (lane == 0u) O[r] = acc;\n"
  "}\n"
  "\n"
  "kernel void sb512_xt_b4_4r(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half4 *XT [[buffer(2)]],   // [cols, 4]\n"
  "    device float       *O [[buffer(3)]],    // [B, rows]\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 4u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u;\n"
  "        device const uint4 *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u;\n"
  "        device const uint4 *p3 = row3 + sb * 17u;\n"
  "        float f0 = float(((device const half *)p0)[grp]);\n"
  "        float f1 = float(((device const half *)p1)[grp]);\n"
  "        float f2 = float(((device const half *)p2)[grp]);\n"
  "        float f3 = float(((device const half *)p3)[grp]);\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];\n"
  "        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];\n"
  "        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + sb * 512u + lane * 16u;\n"
  "\n"
  "        half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv = xp[i];\n"
  "            h0 = fma(CB16[(pk0.x >> (i * 4u)) & 15u], xv, h0);\n"
  "            h1 = fma(CB16[(pk1.x >> (i * 4u)) & 15u], xv, h1);\n"
  "            h2 = fma(CB16[(pk2.x >> (i * 4u)) & 15u], xv, h2);\n"
  "            h3 = fma(CB16[(pk3.x >> (i * 4u)) & 15u], xv, h3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv = xp[i + 8u];\n"
  "            h0 = fma(CB16[(pk0.y >> (i * 4u)) & 15u], xv, h0);\n"
  "            h1 = fma(CB16[(pk1.y >> (i * 4u)) & 15u], xv, h1);\n"
  "            h2 = fma(CB16[(pk2.y >> (i * 4u)) & 15u], xv, h2);\n"
  "            h3 = fma(CB16[(pk3.y >> (i * 4u)) & 15u], xv, h3);\n"
  "        }\n"
  "        a0 += float4(h0) * f0;\n"
  "        a1 += float4(h1) * f1;\n"
  "        a2 += float4(h2) * f2;\n"
  "        a3 += float4(h3) * f3;\n"
  "    }\n"
  "    float4 s[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {\n"
  "            if (P.B > 0u) O[r0 + rr] = s[rr].x;\n"
  "            if (P.B > 1u) O[P.rows + r0 + rr] = s[rr].y;\n"
  "            if (P.B > 2u) O[2u * P.rows + r0 + rr] = s[rr].z;\n"
  "            if (P.B > 3u) O[3u * P.rows + r0 + rr] = s[rr].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_xt_b6_4r(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half4 *XT [[buffer(2)]],   // [cols, 8] (uses 0..5)\n"
  "    device float       *O [[buffer(3)]],\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 4u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    float2 b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u;\n"
  "        device const uint4 *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u;\n"
  "        device const uint4 *p3 = row3 + sb * 17u;\n"
  "        float f0 = float(((device const half *)p0)[grp]);\n"
  "        float f1 = float(((device const half *)p1)[grp]);\n"
  "        float f2 = float(((device const half *)p2)[grp]);\n"
  "        float f3 = float(((device const half *)p3)[grp]);\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];\n"
  "        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];\n"
  "        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "\n"
  "        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;\n"
  "        half2 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u];\n"
  "            half2 xv1 = xp[i * 2u + 1u].xy;\n"
  "            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.x >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.x >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u];\n"
  "            half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;\n"
  "            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.y >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.y >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        a0 += float4(ha0) * f0; b0 += float2(hb0) * f0;\n"
  "        a1 += float4(ha1) * f1; b1 += float2(hb1) * f1;\n"
  "        a2 += float4(ha2) * f2; b2 += float2(hb2) * f2;\n"
  "        a3 += float4(ha3) * f3; b3 += float2(hb3) * f3;\n"
  "    }\n"
  "    float4 sa[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    float2 sb2[4] = {\n"
  "        float2(simd_sum(b0.x), simd_sum(b0.y)),\n"
  "        float2(simd_sum(b1.x), simd_sum(b1.y)),\n"
  "        float2(simd_sum(b2.x), simd_sum(b2.y)),\n"
  "        float2(simd_sum(b3.x), simd_sum(b3.y))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {\n"
  "            if (P.B > 0u) O[r0 + rr] = sa[rr].x;\n"
  "            if (P.B > 1u) O[P.rows + r0 + rr] = sa[rr].y;\n"
  "            if (P.B > 2u) O[2u * P.rows + r0 + rr] = sa[rr].z;\n"
  "            if (P.B > 3u) O[3u * P.rows + r0 + rr] = sa[rr].w;\n"
  "            if (P.B > 4u) O[4u * P.rows + r0 + rr] = sb2[rr].x;\n"
  "            if (P.B > 5u) O[5u * P.rows + r0 + rr] = sb2[rr].y;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_xt_b8_4r(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half4 *XT [[buffer(2)]],   // [cols, 8]\n"
  "    device float       *O [[buffer(3)]],\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 4u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u;\n"
  "        device const uint4 *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u;\n"
  "        device const uint4 *p3 = row3 + sb * 17u;\n"
  "        float f0 = float(((device const half *)p0)[grp]);\n"
  "        float f1 = float(((device const half *)p1)[grp]);\n"
  "        float f2 = float(((device const half *)p2)[grp]);\n"
  "        float f3 = float(((device const half *)p3)[grp]);\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];\n"
  "        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];\n"
  "        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "\n"
  "        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;\n"
  "        half4 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];\n"
  "            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.x >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.x >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];\n"
  "            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.y >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.y >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        a0 += float4(ha0) * f0; b0 += float4(hb0) * f0;\n"
  "        a1 += float4(ha1) * f1; b1 += float4(hb1) * f1;\n"
  "        a2 += float4(ha2) * f2; b2 += float4(hb2) * f2;\n"
  "        a3 += float4(ha3) * f3; b3 += float4(hb3) * f3;\n"
  "    }\n"
  "    float4 sa[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    float4 sb4[4] = {\n"
  "        float4(simd_sum(b0.x), simd_sum(b0.y), simd_sum(b0.z), simd_sum(b0.w)),\n"
  "        float4(simd_sum(b1.x), simd_sum(b1.y), simd_sum(b1.z), simd_sum(b1.w)),\n"
  "        float4(simd_sum(b2.x), simd_sum(b2.y), simd_sum(b2.z), simd_sum(b2.w)),\n"
  "        float4(simd_sum(b3.x), simd_sum(b3.y), simd_sum(b3.z), simd_sum(b3.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {\n"
  "            if (P.B > 0u) O[r0 + rr] = sa[rr].x;\n"
  "            if (P.B > 1u) O[P.rows + r0 + rr] = sa[rr].y;\n"
  "            if (P.B > 2u) O[2u * P.rows + r0 + rr] = sa[rr].z;\n"
  "            if (P.B > 3u) O[3u * P.rows + r0 + rr] = sa[rr].w;\n"
  "            if (P.B > 4u) O[4u * P.rows + r0 + rr] = sb4[rr].x;\n"
  "            if (P.B > 5u) O[5u * P.rows + r0 + rr] = sb4[rr].y;\n"
  "            if (P.B > 6u) O[6u * P.rows + r0 + rr] = sb4[rr].z;\n"
  "            if (P.B > 7u) O[7u * P.rows + r0 + rr] = sb4[rr].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "\n"
  "// 7e. High-throughput 64-row Hardware MMA 8x8 Superblock512 kernel for fast batched prefill (B in [9..16], stride=16)!\n"
  "kernel void sb512_mma_b16_64r(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],   // [cols, 16]\n"
  "    device float       *O [[buffer(3)]],    // [B, rows]\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup half  sW[64 * 64];\n"
  "    threadgroup half  sX[64 * 16];\n"
  "    threadgroup float sO[64 * 16];\n"
  "\n"
  "    uint r0 = tg * 64u;\n"
  "    uint lr = tid >> 1;   // 0..63 row within TG\n"
  "    uint sub = tid & 1u;  // 0 = cols 0..31, 1 = cols 32..63\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half sc = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;\n"
  "            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;\n"
  "            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;\n"
  "            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;\n"
  "            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;\n"
  "            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;\n"
  "            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;\n"
  "            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 2u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 2;\n"
  "                uint b4 = idx4 & 3u;\n"
  "                uint bBase = b4 * 4u;\n"
  "                ulong xRow = (ulong)(k0 + kl) * 16u;\n"
  "                half4 xv;\n"
  "                if (bBase + 3u < P.B) {\n"
  "                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 4u + b4];\n"
  "                } else {\n"
  "                    xv = half4(\n"
  "                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                    );\n"
  "                }\n"
  "                ((threadgroup half4 *)sX)[idx4] = xv;\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a0, a1, b0, b1;\n"
  "                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);\n"
  "                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(b0, sX + kk * 16u + 0u, 16);\n"
  "                simdgroup_load(b1, sX + kk * 16u + 8u, 16);\n"
  "                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
  "                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
  "                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
  "                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    simdgroup_store(acc00, sO + (sg * 16u) * 16u + 0u, 16);\n"
  "    simdgroup_store(acc01, sO + (sg * 16u) * 16u + 8u, 16);\n"
  "    simdgroup_store(acc10, sO + (sg * 16u + 8u) * 16u + 0u, 16);\n"
  "    simdgroup_store(acc11, sO + (sg * 16u + 8u) * 16u + 8u, 16);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 16u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if (bb < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)bb * P.rows + r0 + rr] = sO[rr * 16u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 7f. High-throughput 64-row Hardware MMA 8x8 Superblock512 kernel for fast batched prefill (B in [17..32], stride=32)!\n"
  "kernel void sb512_mma_b32_64r(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],   // [cols, 32]\n"
  "    device float       *O [[buffer(3)]],    // [B, rows]\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[3072]; // 12 KB: sW[64*64]=8KB + sX[64*32]=4KB (reused as sO[64*32]=8KB)\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint r0 = tg * 64u;\n"
  "    uint lr = tid >> 1;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half sc = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;\n"
  "            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;\n"
  "            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;\n"
  "            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;\n"
  "            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;\n"
  "            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;\n"
  "            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;\n"
  "            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 4u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 3;\n"
  "                uint b4 = idx4 & 7u;\n"
  "                uint bBase = b4 * 4u;\n"
  "                ulong xRow = (ulong)(k0 + kl) * 32u;\n"
  "                half4 xv;\n"
  "                if (bBase + 3u < P.B) {\n"
  "                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 8u + b4];\n"
  "                } else {\n"
  "                    xv = half4(\n"
  "                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                    );\n"
  "                }\n"
  "                ((threadgroup half4 *)sX)[idx4] = xv;\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;\n"
  "                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);\n"
  "                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(b0, sX + kk * 32u + 0u,  32);\n"
  "                simdgroup_load(b1, sX + kk * 32u + 8u,  32);\n"
  "                simdgroup_load(b2, sX + kk * 32u + 16u, 32);\n"
  "                simdgroup_load(b3, sX + kk * 32u + 24u, 32);\n"
  "                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
  "                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
  "                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);\n"
  "                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);\n"
  "                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
  "                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
  "                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);\n"
  "                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    simdgroup_store(acc00, sO + (sg * 16u) * 32u + 0u,  32);\n"
  "    simdgroup_store(acc01, sO + (sg * 16u) * 32u + 8u,  32);\n"
  "    simdgroup_store(acc02, sO + (sg * 16u) * 32u + 16u, 32);\n"
  "    simdgroup_store(acc03, sO + (sg * 16u) * 32u + 24u, 32);\n"
  "    simdgroup_store(acc10, sO + (sg * 16u + 8u) * 32u + 0u,  32);\n"
  "    simdgroup_store(acc11, sO + (sg * 16u + 8u) * 32u + 8u,  32);\n"
  "    simdgroup_store(acc12, sO + (sg * 16u + 8u) * 32u + 16u, 32);\n"
  "    simdgroup_store(acc13, sO + (sg * 16u + 8u) * 32u + 24u, 32);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 32u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if (bb < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)bb * P.rows + r0 + rr] = sO[rr * 32u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 7g. Fused 2D-Tiled 64x64 Hardware MMA 4x4 Superblock512 kernel for ALL B > 32 (up to 512)!\n"
  "//     128 threads (4 simdgroups = 2x2, each 32x32 = 4x4 = 16 MMA accs), 16 KB shmem (2 TGs/core),\n"
  "//     overlaps SB weight fetch with L2 sX loads, coalesced O[b, r] epilogue, 0 ULP bit-exact!\n"
  "kernel void sb512_mma_b64_64r(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half      *CB16 [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],   // [cols, st] where st = (B<=64 ? 64 : (B+7)&~7)\n"
  "    device float       *O [[buffer(3)]],    // [B, rows]\n"
  "    constant GemvP     &P [[buffer(4)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]], // x = bTile (0..ceil(B/64)-1), y = rTile (0..ceil(rows/64)-1)\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[4096]; // 16 KB: sW[64*64]=8KB + sX[64*64]=8KB (reused as sO[64*64]=16KB)\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint b0 = tg.x * 64u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);\n"
  "    bool fullB = (b0 + 64u <= P.B);\n"
  "\n"
  "    uint lr = tid >> 1;   // 0..63 row within TG\n"
  "    uint sub = tid & 1u;  // 0 = cols 0..31, 1 = cols 32..63\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    uint sr = (sg >> 1) * 32u;\n"
  "    uint sc = (sg & 1u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            // Issue DRAM weight fetch first so latency overlaps with L2 sX loads\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "\n"
  "            if (fullB) {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] =\n"
  "                        ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                }\n"
  "            } else {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    uint bBase = b0 + b4 * 4u;\n"
  "                    half4 xv;\n"
  "                    if (bBase + 3u < P.B) {\n"
  "                        xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                    } else {\n"
  "                        ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                        xv = half4(\n"
  "                            (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                            (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                            (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                            (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                        );\n"
  "                    }\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] = xv;\n"
  "                }\n"
  "            }\n"
  "\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * scv;\n"
  "            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * scv;\n"
  "            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * scv;\n"
  "            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * scv;\n"
  "            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * scv;\n"
  "            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * scv;\n"
  "            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * scv;\n"
  "            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 64u + sc + j * 8u, 64);\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (uint j = 0u; j < 4u; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 64u + sc + j * 8u, 64);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 64u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * 64u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 8. Batched FP32 GEMV for DeltaNet wA, wB reading W ONCE per <=8 tokens (register-only, 0 ULP bit-exact!)\n"
  "\n"
  "// =========================================================================\n"
  "// F4 — Prefill GEMM experiments (sb512, tile TILE_R x TILE_N).\n"
  "//\n"
  "// Every kernel below computes the IDENTICAL arithmetic as sb512_mma_b64_64r:\n"
  "// 16 half FMAs per lane per SB, half4 * half scale, float accumulation of the\n"
  "// scaled half partial. Variants change scheduling only, so the reference\n"
  "// microbenchmark must report bit-exact equality for each one.\n"
  "// =========================================================================\n"
  "\n"
  "// Experimental instantiations live behind LLM_SB512_EXP; the two production\n"
  "// kernels at the end of this file are always compiled.\n"
  "\n"
  "// --- codebook source ---\n"
  "// 0 = constant (baseline), 1 = threadgroup copy, 2 = simd_shuffle registers.\n"
  "template <int CB_MODE>\n"
  "static inline half sb512_cb_lookup(uint idx, constant half *CB16, threadgroup const half *tcb,\n"
  "                                   uint cbU) {\n"
  "    if (CB_MODE == 1) {\n"
  "        return tcb[idx];\n"
  "    }\n"
  "    if (CB_MODE == 2) {\n"
  "        uint u = simd_shuffle(cbU, ushort(idx >> 1));\n"
  "        half2 h2 = as_type<half2>(u);\n"
  "        return (idx & 1u) ? h2.y : h2.x;\n"
  "    }\n"
  "    return CB16[idx];\n"
  "}\n"
  "\n"
  "template <int CB_MODE>\n"
  "static inline half4 sb512_cb4(uint bits, constant half *CB16, threadgroup const half *tcb,\n"
  "                              uint cbU) {\n"
  "    return half4(\n"
  "        sb512_cb_lookup<CB_MODE>((bits >> 0u) & 15u, CB16, tcb, cbU),\n"
  "        sb512_cb_lookup<CB_MODE>((bits >> 4u) & 15u, CB16, tcb, cbU),\n"
  "        sb512_cb_lookup<CB_MODE>((bits >> 8u) & 15u, CB16, tcb, cbU),\n"
  "        sb512_cb_lookup<CB_MODE>((bits >> 12u) & 15u, CB16, tcb, cbU));\n"
  "}\n"
  "\n"
  "// Decodes one KCHUNK slice of a 64-column group into sW.\n"
  "template <int TILE_R, int KCHUNK, int DEC, int CB_MODE, int PAD>\n"
  "static inline void sb512_decode_w(device const uint4 *p, uint kg, uint sub, half scv, uint tid,\n"
  "                                  constant half *CB16, threadgroup const half *tcb, uint cbU,\n"
  "                                  threadgroup half *sW, uint lr) {\n"
  "    constexpr int TPR = DEC / TILE_R;        // threads per row\n"
  "    constexpr int HPC = KCHUNK / TPR;        // halfs per thread\n"
  "    constexpr int UN = HPC / 8;              // packed uints per thread\n"
  "    if (tid >= uint(DEC)) return;\n"
  "    uint seg = tid & uint(TPR - 1u);\n"
  "    device const uint *wu = (device const uint *)(p + 1u) + kg * 8u + sub * uint(KCHUNK / 8);\n"
  "    threadgroup half4 *dst =\n"
  "        (threadgroup half4 *)(sW + lr * uint(KCHUNK + PAD) + seg * uint(HPC));\n"
  "    if (UN == 4) {\n"
  "        uint4 pk = ((device const uint4 *)wu)[seg];\n"
  "        dst[0] = sb512_cb4<CB_MODE>(pk.x & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[1] = sb512_cb4<CB_MODE>(pk.x >> 16, CB16, tcb, cbU) * scv;\n"
  "        dst[2] = sb512_cb4<CB_MODE>(pk.y & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[3] = sb512_cb4<CB_MODE>(pk.y >> 16, CB16, tcb, cbU) * scv;\n"
  "        dst[4] = sb512_cb4<CB_MODE>(pk.z & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[5] = sb512_cb4<CB_MODE>(pk.z >> 16, CB16, tcb, cbU) * scv;\n"
  "        dst[6] = sb512_cb4<CB_MODE>(pk.w & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[7] = sb512_cb4<CB_MODE>(pk.w >> 16, CB16, tcb, cbU) * scv;\n"
  "    } else if (UN == 2) {\n"
  "        uint2 pk = ((device const uint2 *)wu)[seg];\n"
  "        dst[0] = sb512_cb4<CB_MODE>(pk.x & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[1] = sb512_cb4<CB_MODE>(pk.x >> 16, CB16, tcb, cbU) * scv;\n"
  "        dst[2] = sb512_cb4<CB_MODE>(pk.y & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[3] = sb512_cb4<CB_MODE>(pk.y >> 16, CB16, tcb, cbU) * scv;\n"
  "    } else if (UN == 1) {\n"
  "        uint pk = wu[seg];\n"
  "        dst[0] = sb512_cb4<CB_MODE>(pk & 0xffffu, CB16, tcb, cbU) * scv;\n"
  "        dst[1] = sb512_cb4<CB_MODE>(pk >> 16, CB16, tcb, cbU) * scv;\n"
  "    } else {\n"
  "        uint pk = wu[seg >> 1];\n"
  "        uint bits = (seg & 1u) ? (pk >> 16) : (pk & 0xffffu);\n"
  "        dst[0] = sb512_cb4<CB_MODE>(bits, CB16, tcb, cbU) * scv;\n"
  "    }\n"
  "}\n"
  "\n"
  "// X staging for THREADS over a KCHUNK x TILE_N slice.\n"
  "template <int THREADS, int KCHUNK, int TILE_N, int PAD>\n"
  "static inline void sb512_load_x(device const half *XT, uint k0, uint b0, uint st, uint fullB,\n"
  "                                uint B, uint tid, threadgroup half *sX) {\n"
  "    constexpr int XS = TILE_N + PAD;\n"
  "    constexpr int B4 = TILE_N / 4;\n"
  "    constexpr int XITER = KCHUNK * TILE_N / (4 * THREADS);\n"
  "    if (fullB) {\n"
  "        #pragma unroll\n"
  "        for (int t = 0; t < XITER; t++) {\n"
  "            uint idx4 = tid + uint(t * THREADS);\n"
  "            uint kl = idx4 / uint(B4);\n"
  "            uint b4 = idx4 % uint(B4);\n"
  "            ((threadgroup half4 *)(sX + kl * uint(XS)))[b4] =\n"
  "                ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "        }\n"
  "    } else {\n"
  "        #pragma unroll\n"
  "        for (int t = 0; t < XITER; t++) {\n"
  "            uint idx4 = tid + uint(t * THREADS);\n"
  "            uint kl = idx4 / uint(B4);\n"
  "            uint b4 = idx4 % uint(B4);\n"
  "            uint bBase = b0 + b4 * 4u;\n"
  "            half4 xv;\n"
  "            if (bBase + 3u < B) {\n"
  "                xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "            } else {\n"
  "                ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                xv = half4((bBase < B) ? XT[xRow + bBase] : half(0.0h),\n"
  "                           (bBase + 1u < B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                           (bBase + 2u < B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                           (bBase + 3u < B) ? XT[xRow + bBase + 3u] : half(0.0h));\n"
  "            }\n"
  "            ((threadgroup half4 *)(sX + kl * uint(XS)))[b4] = xv;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "template <int THREADS, int TILE_R, int SGR, int SGC, int TILE_N, int KCHUNK, int CB_MODE,\n"
  "          int EPI, int PAD, int DEC>\n"
  "static inline void sb512_tile_body(device const uint4 *SB, constant half *CB16,\n"
  "                                   device const half *XT, device float *O, constant GemvP &P,\n"
  "                                   uint2 tg, uint sg, uint tid, threadgroup half *sW,\n"
  "                                   threadgroup half *sX, threadgroup float *sO,\n"
  "                                   threadgroup half *tcb) {\n"
  "    constexpr int ACCR = TILE_R / (SGR * 8);\n"
  "    constexpr int ACCC = TILE_N / (SGC * 8);\n"
  "    constexpr int WS = KCHUNK + PAD;\n"
  "    constexpr int XS = TILE_N + PAD;\n"
  "    constexpr int SUBS = 64 / KCHUNK;\n"
  "\n"
  "    uint b0 = tg.x * uint(TILE_N);\n"
  "    uint r0 = tg.y * uint(TILE_R);\n"
  "    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);\n"
  "    bool fullB = (b0 + uint(TILE_N) <= P.B);\n"
  "\n"
  "    uint lr = tid / uint(DEC / TILE_R);\n"
  "    uint lane = tid & 31u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    uint cbU = 0u;\n"
  "    if (CB_MODE == 2 && lane < 8u) {\n"
  "        cbU = ((constant const uint *)CB16)[lane];\n"
  "    }\n"
  "    if (CB_MODE == 1) {\n"
  "        if (tid < 16u) tcb[tid] = CB16[tid];\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    uint sr = (sg / uint(SGC)) * uint(TILE_R / SGR);\n"
  "    uint sc = (sg % uint(SGC)) * uint(TILE_N / SGC);\n"
  "\n"
  "    simdgroup_float8x8 acc[ACCR][ACCC];\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < ACCR; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < ACCC; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        for (uint gc = 0u; gc < 8u * uint(SUBS); gc++) {\n"
  "            uint kg = gc / uint(SUBS);\n"
  "            uint sub = gc % uint(SUBS);\n"
  "            uint k0 = sb * 512u + kg * 64u + sub * uint(KCHUNK);\n"
  "            half scv = validR ? scPtr[kg] : half(0.0h);\n"
  "            sb512_load_x<THREADS, KCHUNK, TILE_N, PAD>(XT, k0, b0, st, fullB ? 1u : 0u, P.B,\n"
  "                                                        tid, sX);\n"
  "            sb512_decode_w<TILE_R, KCHUNK, DEC, CB_MODE, PAD>(p, kg, sub, scv, tid, CB16, tcb,\n"
  "                                                              cbU, sW, lr);\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < uint(KCHUNK); kk += 8u) {\n"
  "                simdgroup_half8x8 a[ACCR], b[ACCC];\n"
  "                #pragma unroll\n"
  "                for (int i = 0; i < ACCR; i++) {\n"
  "                    simdgroup_load(a[i], sW + (sr + uint(i) * 8u) * uint(WS) + kk, WS);\n"
  "                }\n"
  "                #pragma unroll\n"
  "                for (int j = 0; j < ACCC; j++) {\n"
  "                    simdgroup_load(b[j], sX + kk * uint(XS) + sc + uint(j) * 8u, XS);\n"
  "                }\n"
  "                #pragma unroll\n"
  "                for (int i = 0; i < ACCR; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (int j = 0; j < ACCC; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    if (EPI == 1) {\n"
  "        // Epilogue without sO: each SG reuses its slice of sW as a 64-float\n"
  "        // transpose scratch, then copies transposed 8x8 blocks to global.\n"
  "        constexpr int NR = TILE_R / SGR;\n"
  "        constexpr int NC = TILE_N / SGC;\n"
  "        threadgroup float *scratch = (threadgroup float *)sW;\n"
  "        #pragma unroll\n"
  "        for (int i = 0; i < ACCR; i++) {\n"
  "            #pragma unroll\n"
  "            for (int j = 0; j < ACCC; j++) {\n"
  "                threadgroup float *dst = scratch + uint(sg) * 64u;\n"
  "                simdgroup_store(acc[i][j], dst, 8);\n"
  "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "                for (uint t = lane; t < 64u; t += 32u) {\n"
  "                    uint m = t >> 3;\n"
  "                    uint n = t & 7u;\n"
  "                    if ((b0 + sc + uint(j) * 8u + n) < P.B &&\n"
  "                        (r0 + sr + uint(i) * 8u + m) < P.rows) {\n"
  "                        O[(ulong)(b0 + sc + uint(j) * 8u + n) * P.rows +\n"
  "                          (r0 + sr + uint(i) * 8u + m)] = dst[t];\n"
  "                    }\n"
  "                }\n"
  "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "            }\n"
  "        }\n"
  "        return;\n"
  "    }\n"
  "\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < ACCR; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < ACCC; j++) {\n"
  "            simdgroup_store(acc[i][j],\n"
  "                            sO + (sr + uint(i) * 8u) * uint(TILE_N) + sc + uint(j) * 8u, TILE_N);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    constexpr int COUNT = TILE_R * TILE_N;\n"
  "    for (int i = 0; i < COUNT / THREADS; i++) {\n"
  "        uint idx = tid + uint(i * THREADS);\n"
  "        uint bb = idx / uint(TILE_R);\n"
  "        uint rr = idx % uint(TILE_R);\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * uint(TILE_N) + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "#define SB512_EXP_BUF(TILE_R, TILE_N, KCHUNK, PAD, EPI)                                        \\\n"
  "    ((EPI) ? ((TILE_R * (KCHUNK + (PAD)) + (KCHUNK) * ((TILE_N) + (PAD))) / 2)                  \\\n"
  "           : (((TILE_R * (TILE_N)) >                                                           \\\n"
  "               ((TILE_R * (KCHUNK + (PAD)) + (KCHUNK) * ((TILE_N) + (PAD))) / 2))              \\\n"
  "                  ? (TILE_R * (TILE_N))                                                        \\\n"
  "                  : ((TILE_R * (KCHUNK + (PAD)) + (KCHUNK) * ((TILE_N) + (PAD))) / 2)))\n"
  "\n"
  "#define SB512_EXP_KERNEL(NAME, THREADS, TILE_R, SGR, SGC, TILE_N, KCHUNK, CBM, EPI, PAD, DEC) \\\n"
  "    kernel void NAME(device const uint4 *SB [[buffer(0)]],                                    \\\n"
  "                     constant half *CB16 [[buffer(1)]],                                       \\\n"
  "                     device const half *XT [[buffer(2)]],                                     \\\n"
  "                     device float *O [[buffer(3)]],                                           \\\n"
  "                     constant GemvP &P [[buffer(4)]],                                         \\\n"
  "                     uint2 tg [[threadgroup_position_in_grid]],                               \\\n"
  "                     uint sg [[simdgroup_index_in_threadgroup]],                              \\\n"
  "                     uint tid [[thread_index_in_threadgroup]]) {                              \\\n"
  "        threadgroup float sBuf[SB512_EXP_BUF(TILE_R, TILE_N, KCHUNK, PAD, EPI)];               \\\n"
  "        threadgroup half tcb[((CBM) == 1) ? 16 : 1];                                          \\\n"
  "        threadgroup half *sW = (threadgroup half *)sBuf;                                      \\\n"
  "        threadgroup half *sX = sW + uint(TILE_R) * uint(KCHUNK + (PAD));                      \\\n"
  "        sb512_tile_body<THREADS, TILE_R, SGR, SGC, TILE_N, KCHUNK, CBM, EPI, PAD, DEC>(       \\\n"
  "            SB, CB16, XT, O, P, tg, sg, tid, sW, sX, sBuf, tcb);                              \\\n"
  "    }\n"
  "\n"
  "#if defined(LLM_SB512_EXP) && LLM_SB512_EXP\n"
  "\n"
  "// T01: 512 threads / 16 SGs / 2x2 accumulators.\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_c, 512, 64, 4, 4, 64, 64, 0, 0, 0, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_c_dec256, 512, 64, 4, 4, 64, 64, 0, 0, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_c_dec128, 512, 64, 4, 4, 64, 64, 0, 0, 0, 128)\n"
  "// Occupancy-oriented geometry: 256 threads / 8 SGs / 4x2 accumulators.\n"
  "SB512_EXP_KERNEL(sb512_exp_t256_c, 256, 64, 2, 4, 64, 64, 0, 0, 0, 256)\n"
  "// 512 threads with a 64x128 tile so one TG does two 64x64 tiles' work.\n"
  "SB512_EXP_KERNEL(sb512_exp_t512n128_c, 512, 64, 4, 4, 128, 64, 0, 0, 0, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512n128_epi, 512, 64, 4, 4, 128, 64, 0, 1, 0, 512)\n"
  "// Large tile: 512 threads, 128x128, 4x4 accs per SG, 32 KB shared, 1 TG/core.\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_128x128_epi, 512, 128, 4, 4, 128, 64, 0, 1, 0, 512)\n"
  "// K-split: 8 KB / 4 TGs per core and 12 KB / 2 TGs per core.\n"
  "SB512_EXP_KERNEL(sb512_exp_t128_k32, 128, 64, 2, 2, 64, 32, 0, 1, 0, 128)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256n128_k32, 256, 64, 2, 4, 128, 32, 0, 1, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256n128_k16, 256, 64, 2, 4, 128, 16, 0, 1, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256n128_k64, 256, 64, 2, 4, 128, 64, 0, 1, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512n256_k32, 512, 64, 4, 4, 256, 32, 0, 1, 0, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512n256_k32_dec256, 512, 64, 4, 4, 256, 32, 0, 1, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512n256_k16, 512, 64, 4, 4, 256, 16, 0, 1, 0, 512)\n"
  "// T02: codebook A/B at 128/256/512 threads.\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_tgcb, 512, 64, 4, 4, 64, 64, 1, 0, 0, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256_tgcb, 256, 64, 2, 4, 64, 64, 1, 0, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t128_tgcb, 128, 64, 2, 2, 64, 64, 1, 0, 0, 128)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_shuf, 512, 64, 4, 4, 64, 64, 2, 0, 0, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256_shuf, 256, 64, 2, 4, 64, 64, 2, 0, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t128_shuf, 128, 64, 2, 2, 64, 64, 2, 0, 0, 128)\n"
  "// T03: per-SG epilogue (no sO) and sW/sX padding.\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_epi, 512, 64, 4, 4, 64, 64, 0, 1, 0, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256_epi, 256, 64, 2, 4, 64, 64, 0, 1, 0, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t128_epi, 128, 64, 2, 2, 64, 64, 0, 1, 0, 128)\n"
  "SB512_EXP_KERNEL(sb512_exp_t512_pad8, 512, 64, 4, 4, 64, 64, 0, 0, 8, 512)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256_pad8, 256, 64, 2, 4, 64, 64, 0, 0, 8, 256)\n"
  "SB512_EXP_KERNEL(sb512_exp_t128_pad8, 128, 64, 2, 2, 64, 64, 0, 0, 8, 128)\n"
  "SB512_EXP_KERNEL(sb512_exp_t256_epi_pad8, 256, 64, 2, 4, 64, 64, 0, 1, 8, 256)\n"
  "\n"
  "// T06: FP16 accumulation (simdgroup_half8x8) with the baseline schedule.\n"
  "kernel void sb512_exp_t128_hacc(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half *CB16 [[buffer(1)]],\n"
  "    device const half *XT [[buffer(2)]],\n"
  "    device float *O [[buffer(3)]],\n"
  "    constant GemvP &P [[buffer(4)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[4096];\n"
  "    threadgroup half *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup half *sOh = (threadgroup half *)sBuf;\n"
  "\n"
  "    uint b0 = tg.x * 64u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);\n"
  "    bool fullB = (b0 + 64u <= P.B);\n"
  "    uint lr = tid >> 1;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "    uint sr = (sg >> 1) * 32u;\n"
  "    uint sc = (sg & 1u) * 32u;\n"
  "\n"
  "    simdgroup_half8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < 4; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < 4; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            if (fullB) {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] =\n"
  "                        ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                }\n"
  "            } else {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    uint bBase = b0 + b4 * 4u;\n"
  "                    half4 xv;\n"
  "                    if (bBase + 3u < P.B) {\n"
  "                        xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                    } else {\n"
  "                        ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                        xv = half4((bBase < P.B) ? XT[xRow + bBase] : half(0.0h),\n"
  "                                   (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                                   (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                                   (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));\n"
  "                    }\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] = xv;\n"
  "                }\n"
  "            }\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = sb512_cb4<0>(pk.x & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wDst[1] = sb512_cb4<0>(pk.x >> 16, CB16, 0, 0u) * scv;\n"
  "            wDst[2] = sb512_cb4<0>(pk.y & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wDst[3] = sb512_cb4<0>(pk.y >> 16, CB16, 0, 0u) * scv;\n"
  "            wDst[4] = sb512_cb4<0>(pk.z & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wDst[5] = sb512_cb4<0>(pk.z >> 16, CB16, 0, 0u) * scv;\n"
  "            wDst[6] = sb512_cb4<0>(pk.w & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wDst[7] = sb512_cb4<0>(pk.w >> 16, CB16, 0, 0u) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (int i = 0; i < 4; i++) simdgroup_load(a[i], sW + (sr + uint(i) * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (int j = 0; j < 4; j++) simdgroup_load(b[j], sX + kk * 64u + sc + uint(j) * 8u, 64);\n"
  "                #pragma unroll\n"
  "                for (int i = 0; i < 4; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (int j = 0; j < 4; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < 4; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < 4; j++) {\n"
  "            simdgroup_store(acc[i][j], sOh + (sr + uint(i) * 8u) * 64u + sc + uint(j) * 8u, 64);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint i = tid; i < 4096u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = float(sOh[rr * 64u + bb]);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// T04: 128-thread software reorder — issue X + W global loads, decode W into\n"
  "// registers, then write both stages. Keeps 16 KB shared / 2 TGs per core.\n"
  "kernel void sb512_exp_t128_reorder(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half *CB16 [[buffer(1)]],\n"
  "    device const half *XT [[buffer(2)]],\n"
  "    device float *O [[buffer(3)]],\n"
  "    constant GemvP &P [[buffer(4)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[4096];\n"
  "    threadgroup half *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint b0 = tg.x * 64u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);\n"
  "    bool fullB = (b0 + 64u <= P.B);\n"
  "    uint lr = tid >> 1;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "    uint sr = (sg >> 1) * 32u;\n"
  "    uint sc = (sg & 1u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < 4; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < 4; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            // Issue both global loads first.\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            half4 xr[8];\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 8u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 4;\n"
  "                uint b4 = idx4 & 15u;\n"
  "                uint bBase = b0 + b4 * 4u;\n"
  "                if (fullB || bBase + 3u < P.B) {\n"
  "                    xr[t] = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                } else {\n"
  "                    ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                    xr[t] = half4(\n"
  "                        (bBase < P.B) ? XT[xRow + bBase] : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));\n"
  "                }\n"
  "            }\n"
  "            // Decode the weight while the X loads are in flight.\n"
  "            half4 wr[8];\n"
  "            wr[0] = sb512_cb4<0>(pk.x & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wr[1] = sb512_cb4<0>(pk.x >> 16, CB16, 0, 0u) * scv;\n"
  "            wr[2] = sb512_cb4<0>(pk.y & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wr[3] = sb512_cb4<0>(pk.y >> 16, CB16, 0, 0u) * scv;\n"
  "            wr[4] = sb512_cb4<0>(pk.z & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wr[5] = sb512_cb4<0>(pk.z >> 16, CB16, 0, 0u) * scv;\n"
  "            wr[6] = sb512_cb4<0>(pk.w & 0xffffu, CB16, 0, 0u) * scv;\n"
  "            wr[7] = sb512_cb4<0>(pk.w >> 16, CB16, 0, 0u) * scv;\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 8u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 4;\n"
  "                uint b4 = idx4 & 15u;\n"
  "                ((threadgroup half4 *)(sX + kl * 64u))[b4] = xr[t];\n"
  "            }\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 8u; t++) wDst[t] = wr[t];\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (int i = 0; i < 4; i++) simdgroup_load(a[i], sW + (sr + uint(i) * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (int j = 0; j < 4; j++) simdgroup_load(b[j], sX + kk * 64u + sc + uint(j) * 8u, 64);\n"
  "                #pragma unroll\n"
  "                for (int i = 0; i < 4; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (int j = 0; j < 4; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < 4; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < 4; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + uint(i) * 8u) * 64u + sc + uint(j) * 8u, 64);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint i = tid; i < 4096u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * 64u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// T04: 32 KB double buffer (2 x 16 KB), 512 threads, 1 TG per core. Global\n"
  "// loads for the next group are issued before the current MMA and their shared\n"
  "// stores happen after it, so DRAM latency overlaps the tensor pipeline.\n"
  "kernel void sb512_exp_t512_db(\n"
  "    device const uint4 *SB [[buffer(0)]],\n"
  "    constant half *CB16 [[buffer(1)]],\n"
  "    device const half *XT [[buffer(2)]],\n"
  "    device float *O [[buffer(3)]],\n"
  "    constant GemvP &P [[buffer(4)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[8192]; // 32 KB: 2 x (sW 8 KB + sX 8 KB)\n"
  "    threadgroup half *stageW[2] = {(threadgroup half *)sBuf, (threadgroup half *)(sBuf + 4096)};\n"
  "    threadgroup half *stageX[2] = {(threadgroup half *)(sBuf + 2048),\n"
  "                                   (threadgroup half *)(sBuf + 6144)};\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint b0 = tg.x * 64u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);\n"
  "    bool fullB = (b0 + 64u <= P.B);\n"
  "    uint lr = tid >> 3;\n"
  "    uint s8 = tid & 7u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "    uint sr = (sg >> 2) * 16u;\n"
  "    uint sc = (sg & 3u) * 16u;\n"
  "\n"
  "    simdgroup_float8x8 acc[2][2];\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < 2; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < 2; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    // Register stage for one group.\n"
  "    uint pkReg = 0u;\n"
  "    half scReg = half(0.0h);\n"
  "    half4 xr0, xr1;\n"
  "\n"
  "    device const uint4 *p0 = rowSB;\n"
  "    device const half *sc0 = (device const half *)p0;\n"
  "    device const uint *w0 = (device const uint *)(p0 + 1u);\n"
  "    pkReg = validR ? w0[0 * 8u + s8] : 0u;\n"
  "    scReg = validR ? sc0[0] : half(0.0h);\n"
  "    {\n"
  "        uint kl = tid >> 3;\n"
  "        uint b4 = tid & 7u;\n"
  "        uint bBase = b0 + b4 * 8u;\n"
  "        if (fullB || bBase + 7u < P.B) {\n"
  "            xr0 = ((device const half4 *)(XT + (ulong)(0u + kl) * st + b0))[b4 * 2u];\n"
  "            xr1 = ((device const half4 *)(XT + (ulong)(0u + kl) * st + b0))[b4 * 2u + 1u];\n"
  "        } else {\n"
  "            ulong xRow = (ulong)(0u + kl) * st;\n"
  "            xr0 = half4((bBase < P.B) ? XT[xRow + bBase] : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));\n"
  "            xr1 = half4((bBase + 4u < P.B) ? XT[xRow + bBase + 4u] : half(0.0h),\n"
  "                        (bBase + 5u < P.B) ? XT[xRow + bBase + 5u] : half(0.0h),\n"
  "                        (bBase + 6u < P.B) ? XT[xRow + bBase + 6u] : half(0.0h),\n"
  "                        (bBase + 7u < P.B) ? XT[xRow + bBase + 7u] : half(0.0h));\n"
  "        }\n"
  "    }\n"
  "\n"
  "    // Store stage 0.\n"
  "    {\n"
  "        threadgroup half4 *wDst = (threadgroup half4 *)(stageW[0] + lr * 64u + s8 * 8u);\n"
  "        wDst[0] = sb512_cb4<0>(pkReg & 0xffffu, CB16, 0, 0u) * scReg;\n"
  "        wDst[1] = sb512_cb4<0>(pkReg >> 16, CB16, 0, 0u) * scReg;\n"
  "        uint kl = tid >> 3;\n"
  "        uint b4 = tid & 7u;\n"
  "        ((threadgroup half4 *)(stageX[0] + kl * 64u))[b4 * 2u] = xr0;\n"
  "        ((threadgroup half4 *)(stageX[0] + kl * 64u))[b4 * 2u + 1u] = xr1;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint groups = P.nSB * 8u;\n"
  "    for (uint gi = 0u; gi < groups; gi++) {\n"
  "        uint stage = gi & 1u;\n"
  "        uint next = gi + 1u;\n"
  "        if (next < groups) {\n"
  "            uint g = next & 7u;\n"
  "            device const uint4 *p = rowSB + (next >> 3) * 17u;\n"
  "            half scv = validR ? ((device const half *)p)[g] : half(0.0h);\n"
  "            uint pk = validR ? ((device const uint *)(p + 1u))[g * 8u + s8] : 0u;\n"
  "            uint k0 = (next >> 3) * 512u + g * 64u;\n"
  "            uint kl = tid >> 3;\n"
  "            uint b4 = tid & 7u;\n"
  "            uint bBase = b0 + b4 * 8u;\n"
  "            half4 n0, n1;\n"
  "            if (fullB || bBase + 7u < P.B) {\n"
  "                n0 = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4 * 2u];\n"
  "                n1 = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4 * 2u + 1u];\n"
  "            } else {\n"
  "                ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                n0 = half4((bBase < P.B) ? XT[xRow + bBase] : half(0.0h),\n"
  "                           (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                           (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                           (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));\n"
  "                n1 = half4((bBase + 4u < P.B) ? XT[xRow + bBase + 4u] : half(0.0h),\n"
  "                           (bBase + 5u < P.B) ? XT[xRow + bBase + 5u] : half(0.0h),\n"
  "                           (bBase + 6u < P.B) ? XT[xRow + bBase + 6u] : half(0.0h),\n"
  "                           (bBase + 7u < P.B) ? XT[xRow + bBase + 7u] : half(0.0h));\n"
  "            }\n"
  "            pkReg = pk;\n"
  "            scReg = scv;\n"
  "            xr0 = n0;\n"
  "            xr1 = n1;\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a0, a1, b0m, b1m;\n"
  "                simdgroup_load(a0, stageW[stage] + (sr) * 64u + kk, 64);\n"
  "                simdgroup_load(a1, stageW[stage] + (sr + 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(b0m, stageX[stage] + kk * 64u + sc, 64);\n"
  "                simdgroup_load(b1m, stageX[stage] + kk * 64u + sc + 8u, 64);\n"
  "                simdgroup_multiply_accumulate(acc[0][0], a0, b0m, acc[0][0]);\n"
  "                simdgroup_multiply_accumulate(acc[0][1], a0, b1m, acc[0][1]);\n"
  "                simdgroup_multiply_accumulate(acc[1][0], a1, b0m, acc[1][0]);\n"
  "                simdgroup_multiply_accumulate(acc[1][1], a1, b1m, acc[1][1]);\n"
  "            }\n"
  "\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(stageW[stage ^ 1u] + lr * 64u + s8 * 8u);\n"
  "            wDst[0] = sb512_cb4<0>(pkReg & 0xffffu, CB16, 0, 0u) * scReg;\n"
  "            wDst[1] = sb512_cb4<0>(pkReg >> 16, CB16, 0, 0u) * scReg;\n"
  "            ((threadgroup half4 *)(stageX[stage ^ 1u] + kl * 64u))[b4 * 2u] = xr0;\n"
  "            ((threadgroup half4 *)(stageX[stage ^ 1u] + kl * 64u))[b4 * 2u + 1u] = xr1;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        } else {\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a0, a1, b0m, b1m;\n"
  "                simdgroup_load(a0, stageW[stage] + (sr) * 64u + kk, 64);\n"
  "                simdgroup_load(a1, stageW[stage] + (sr + 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(b0m, stageX[stage] + kk * 64u + sc, 64);\n"
  "                simdgroup_load(b1m, stageX[stage] + kk * 64u + sc + 8u, 64);\n"
  "                simdgroup_multiply_accumulate(acc[0][0], a0, b0m, acc[0][0]);\n"
  "                simdgroup_multiply_accumulate(acc[0][1], a0, b1m, acc[0][1]);\n"
  "                simdgroup_multiply_accumulate(acc[1][0], a1, b0m, acc[1][0]);\n"
  "                simdgroup_multiply_accumulate(acc[1][1], a1, b1m, acc[1][1]);\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    #pragma unroll\n"
  "    for (int i = 0; i < 2; i++) {\n"
  "        #pragma unroll\n"
  "        for (int j = 0; j < 2; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + uint(i) * 8u) * 64u + sc + uint(j) * 8u, 64);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint i = tid; i < 4096u; i += 512u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * 64u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "#endif // LLM_SB512_EXP\n"
  "\n"
  "// =========================================================================\n"
  "// F4 production kernels. Bit-exact with sb512_mma_b64_64r (verified by\n"
  "// scripts/metal/prefill-bench.ts) and selected by encode_sb512 for B >= 128.\n"
  "// 64x128: 256 threads / 8 SGs / 32x32 per SG / 24 KB shared / 1 TG per core.\n"
  "// 64x256: 512 threads / 16 SGs / 16x64 per SG / 20 KB shared / 1 TG per core.\n"
  "// =========================================================================\n"
  "SB512_EXP_KERNEL(sb512_mma_b64_128r, 256, 64, 2, 4, 128, 64, 0, 1, 0, 256)\n"
  "\n"
  "// =========================================================================\n"
  "// 7F-1. TRACK 1A: FUSED GATE + UP + SwiGLU (XT input -> ActXT output)\n"
  "//       Reads X ONCE, eliminates separate wUp launch + swiglu_to_xt + DRAM traffic!\n"
  "//       0 ULP bit-exact vs separate wGate + wUp + swiglu_to_xt!\n"
  "// =========================================================================\n"
  "kernel void sb512_gate_up_swiglu_k1(\n"
  "    device const uint4 *SBG [[buffer(0)]],\n"
  "    constant half      *CBG [[buffer(1)]],\n"
  "    device const uint4 *SBU [[buffer(2)]],\n"
  "    constant half      *CBU [[buffer(3)]],\n"
  "    device const half  *X   [[buffer(4)]],\n"
  "    device half        *Act [[buffer(5)]],   // [rows] (stride=1)\n"
  "    constant GemvGateUpP &P [[buffer(6)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r = tg * 4u + sg;\n"
  "    if (r >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rowOff = (ulong)r * P.nSB * 17u;\n"
  "    device const uint4 *rowG = SBG + rowOff;\n"
  "    device const uint4 *rowU = SBU + rowOff;\n"
  "    float accG = 0.0f, accU = 0.0f;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *pG = rowG + sb * 17u;\n"
  "        device const uint4 *pU = rowU + sb * 17u;\n"
  "        half scG = ((device const half *)pG)[grp];\n"
  "        half scU = ((device const half *)pU)[grp];\n"
  "        uint2 pkG = ((device const uint2 *)(pG + 1u))[lane];\n"
  "        uint2 pkU = ((device const uint2 *)(pU + 1u))[lane];\n"
  "        device const half4 *xp = (device const half4 *)(X + sb * 512u + lane * 16u);\n"
  "        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];\n"
  "        half hG = 0.0h, hU = 0.0h;\n"
  "        hG = fma(CBG[(pkG.x >>  0u) & 15u], x0.x, hG); hU = fma(CBU[(pkU.x >>  0u) & 15u], x0.x, hU);\n"
  "        hG = fma(CBG[(pkG.x >>  4u) & 15u], x0.y, hG); hU = fma(CBU[(pkU.x >>  4u) & 15u], x0.y, hU);\n"
  "        hG = fma(CBG[(pkG.x >>  8u) & 15u], x0.z, hG); hU = fma(CBU[(pkU.x >>  8u) & 15u], x0.z, hU);\n"
  "        hG = fma(CBG[(pkG.x >> 12u) & 15u], x0.w, hG); hU = fma(CBU[(pkU.x >> 12u) & 15u], x0.w, hU);\n"
  "        hG = fma(CBG[(pkG.x >> 16u) & 15u], x1.x, hG); hU = fma(CBU[(pkU.x >> 16u) & 15u], x1.x, hU);\n"
  "        hG = fma(CBG[(pkG.x >> 20u) & 15u], x1.y, hG); hU = fma(CBU[(pkU.x >> 20u) & 15u], x1.y, hU);\n"
  "        hG = fma(CBG[(pkG.x >> 24u) & 15u], x1.z, hG); hU = fma(CBU[(pkU.x >> 24u) & 15u], x1.z, hU);\n"
  "        hG = fma(CBG[(pkG.x >> 28u) & 15u], x1.w, hG); hU = fma(CBU[(pkU.x >> 28u) & 15u], x1.w, hU);\n"
  "        hG = fma(CBG[(pkG.y >>  0u) & 15u], x2.x, hG); hU = fma(CBU[(pkU.y >>  0u) & 15u], x2.x, hU);\n"
  "        hG = fma(CBG[(pkG.y >>  4u) & 15u], x2.y, hG); hU = fma(CBU[(pkU.y >>  4u) & 15u], x2.y, hU);\n"
  "        hG = fma(CBG[(pkG.y >>  8u) & 15u], x2.z, hG); hU = fma(CBU[(pkU.y >>  8u) & 15u], x2.z, hU);\n"
  "        hG = fma(CBG[(pkG.y >> 12u) & 15u], x2.w, hG); hU = fma(CBU[(pkU.y >> 12u) & 15u], x2.w, hU);\n"
  "        hG = fma(CBG[(pkG.y >> 16u) & 15u], x3.x, hG); hU = fma(CBU[(pkU.y >> 16u) & 15u], x3.x, hU);\n"
  "        hG = fma(CBG[(pkG.y >> 20u) & 15u], x3.y, hG); hU = fma(CBU[(pkU.y >> 20u) & 15u], x3.y, hU);\n"
  "        hG = fma(CBG[(pkG.y >> 24u) & 15u], x3.z, hG); hU = fma(CBU[(pkU.y >> 24u) & 15u], x3.z, hU);\n"
  "        hG = fma(CBG[(pkG.y >> 28u) & 15u], x3.w, hG); hU = fma(CBU[(pkU.y >> 28u) & 15u], x3.w, hU);\n"
  "        accG += float(hG) * float(scG);\n"
  "        accU += float(hU) * float(scU);\n"
  "    }\n"
  "    accG = simd_sum(accG);\n"
  "    accU = simd_sum(accU);\n"
  "    if (lane == 0u) Act[r] = half(fast_silu(accG, P.useM4) * accU);\n"
  "}\n"
  "\n"
  "kernel void sb512_gate_up_swiglu_b4(\n"
  "    device const uint4 *SBG [[buffer(0)]],\n"
  "    constant half      *CBG [[buffer(1)]],\n"
  "    device const uint4 *SBU [[buffer(2)]],\n"
  "    constant half      *CBU [[buffer(3)]],\n"
  "    device const half4 *XT  [[buffer(4)]],\n"
  "    device half        *Act [[buffer(5)]],   // [rows, stride]\n"
  "    constant GemvGateUpP &P [[buffer(6)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 2u; // 8 rows/TG (2 rows Gate + 2 rows Up = 4 rows/sg)\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *g0 = SBG + (ulong)r0 * rs, *g1 = g0 + rs;\n"
  "    device const uint4 *u0 = SBU + (ulong)r0 * rs, *u1 = u0 + rs;\n"
  "    float4 ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *pg0 = g0 + sb * 17u, *pg1 = g1 + sb * 17u;\n"
  "        device const uint4 *pu0 = u0 + sb * 17u, *pu1 = u1 + sb * 17u;\n"
  "        half sg0 = ((device const half *)pg0)[grp], sg1 = ((device const half *)pg1)[grp];\n"
  "        half su0 = ((device const half *)pu0)[grp], su1 = ((device const half *)pu1)[grp];\n"
  "        uint2 pkg0 = ((device const uint2 *)(pg0 + 1u))[lane], pkg1 = ((device const uint2 *)(pg1 + 1u))[lane];\n"
  "        uint2 pku0 = ((device const uint2 *)(pu0 + 1u))[lane], pku1 = ((device const uint2 *)(pu1 + 1u))[lane];\n"
  "        device const half4 *xp = XT + sb * 512u + lane * 16u;\n"
  "        half4 hg0 = 0, hg1 = 0, hu0 = 0, hu1 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv = xp[i];\n"
  "            hg0 = fma(CBG[(pkg0.x >> (i * 4u)) & 15u], xv, hg0);\n"
  "            hg1 = fma(CBG[(pkg1.x >> (i * 4u)) & 15u], xv, hg1);\n"
  "            hu0 = fma(CBU[(pku0.x >> (i * 4u)) & 15u], xv, hu0);\n"
  "            hu1 = fma(CBU[(pku1.x >> (i * 4u)) & 15u], xv, hu1);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv = xp[i + 8u];\n"
  "            hg0 = fma(CBG[(pkg0.y >> (i * 4u)) & 15u], xv, hg0);\n"
  "            hg1 = fma(CBG[(pkg1.y >> (i * 4u)) & 15u], xv, hg1);\n"
  "            hu0 = fma(CBU[(pku0.y >> (i * 4u)) & 15u], xv, hu0);\n"
  "            hu1 = fma(CBU[(pku1.y >> (i * 4u)) & 15u], xv, hu1);\n"
  "        }\n"
  "        ag0 += float4(hg0) * float(sg0); ag1 += float4(hg1) * float(sg1);\n"
  "        au0 += float4(hu0) * float(su0); au1 += float4(hu1) * float(su1);\n"
  "    }\n"
  "    float4 g[2] = {\n"
  "        float4(simd_sum(ag0.x), simd_sum(ag0.y), simd_sum(ag0.z), simd_sum(ag0.w)),\n"
  "        float4(simd_sum(ag1.x), simd_sum(ag1.y), simd_sum(ag1.z), simd_sum(ag1.w))\n"
  "    };\n"
  "    float4 u[2] = {\n"
  "        float4(simd_sum(au0.x), simd_sum(au0.y), simd_sum(au0.z), simd_sum(au0.w)),\n"
  "        float4(simd_sum(au1.x), simd_sum(au1.y), simd_sum(au1.z), simd_sum(au1.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        uint st = P.stride;\n"
  "        for (uint rr = 0u; rr < 2u; rr++) if (r0 + rr < P.rows) {\n"
  "            ulong dst = (ulong)(r0 + rr) * st;\n"
  "            if (P.B > 0u) Act[dst + 0u] = half(fast_silu(g[rr].x, P.useM4) * u[rr].x);\n"
  "            if (P.B > 1u) Act[dst + 1u] = half(fast_silu(g[rr].y, P.useM4) * u[rr].y);\n"
  "            if (P.B > 2u) Act[dst + 2u] = half(fast_silu(g[rr].z, P.useM4) * u[rr].z);\n"
  "            if (P.B > 3u) Act[dst + 3u] = half(fast_silu(g[rr].w, P.useM4) * u[rr].w);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_gate_up_swiglu_b6(\n"
  "    device const uint4 *SBG [[buffer(0)]],\n"
  "    constant half      *CBG [[buffer(1)]],\n"
  "    device const uint4 *SBU [[buffer(2)]],\n"
  "    constant half      *CBU [[buffer(3)]],\n"
  "    device const half4 *XT  [[buffer(4)]],\n"
  "    device half        *Act [[buffer(5)]],\n"
  "    constant GemvGateUpP &P [[buffer(6)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 2u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *g0 = SBG + (ulong)r0 * rs, *g1 = g0 + rs;\n"
  "    device const uint4 *u0 = SBU + (ulong)r0 * rs, *u1 = u0 + rs;\n"
  "    float4 ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;\n"
  "    float2 bg0 = 0, bg1 = 0, bu0 = 0, bu1 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *pg0 = g0 + sb * 17u, *pg1 = g1 + sb * 17u;\n"
  "        device const uint4 *pu0 = u0 + sb * 17u, *pu1 = u1 + sb * 17u;\n"
  "        half sg0 = ((device const half *)pg0)[grp], sg1 = ((device const half *)pg1)[grp];\n"
  "        half su0 = ((device const half *)pu0)[grp], su1 = ((device const half *)pu1)[grp];\n"
  "        uint2 pkg0 = ((device const uint2 *)(pg0 + 1u))[lane], pkg1 = ((device const uint2 *)(pg1 + 1u))[lane];\n"
  "        uint2 pku0 = ((device const uint2 *)(pu0 + 1u))[lane], pku1 = ((device const uint2 *)(pu1 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "        half4 hag0 = 0, hag1 = 0, hau0 = 0, hau1 = 0;\n"
  "        half2 hbg0 = 0, hbg1 = 0, hbu0 = 0, hbu1 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u];\n"
  "            half2 xv1 = xp[i * 2u + 1u].xy;\n"
  "            half wg0 = CBG[(pkg0.x >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.x >> (i * 4u)) & 15u];\n"
  "            half wu0 = CBU[(pku0.x >> (i * 4u)) & 15u], wu1 = CBU[(pku1.x >> (i * 4u)) & 15u];\n"
  "            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);\n"
  "            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);\n"
  "            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);\n"
  "            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u];\n"
  "            half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;\n"
  "            half wg0 = CBG[(pkg0.y >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.y >> (i * 4u)) & 15u];\n"
  "            half wu0 = CBU[(pku0.y >> (i * 4u)) & 15u], wu1 = CBU[(pku1.y >> (i * 4u)) & 15u];\n"
  "            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);\n"
  "            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);\n"
  "            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);\n"
  "            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);\n"
  "        }\n"
  "        float fg0 = float(sg0), fg1 = float(sg1), fu0 = float(su0), fu1 = float(su1);\n"
  "        ag0 += float4(hag0) * fg0; bg0 += float2(hbg0) * fg0;\n"
  "        ag1 += float4(hag1) * fg1; bg1 += float2(hbg1) * fg1;\n"
  "        au0 += float4(hau0) * fu0; bu0 += float2(hbu0) * fu0;\n"
  "        au1 += float4(hau1) * fu1; bu1 += float2(hbu1) * fu1;\n"
  "    }\n"
  "    float4 ga[2] = {\n"
  "        float4(simd_sum(ag0.x), simd_sum(ag0.y), simd_sum(ag0.z), simd_sum(ag0.w)),\n"
  "        float4(simd_sum(ag1.x), simd_sum(ag1.y), simd_sum(ag1.z), simd_sum(ag1.w))\n"
  "    };\n"
  "    float2 gb[2] = { float2(simd_sum(bg0.x), simd_sum(bg0.y)), float2(simd_sum(bg1.x), simd_sum(bg1.y)) };\n"
  "    float4 ua[2] = {\n"
  "        float4(simd_sum(au0.x), simd_sum(au0.y), simd_sum(au0.z), simd_sum(au0.w)),\n"
  "        float4(simd_sum(au1.x), simd_sum(au1.y), simd_sum(au1.z), simd_sum(au1.w))\n"
  "    };\n"
  "    float2 ub[2] = { float2(simd_sum(bu0.x), simd_sum(bu0.y)), float2(simd_sum(bu1.x), simd_sum(bu1.y)) };\n"
  "    if (lane == 0u) {\n"
  "        uint st = P.stride;\n"
  "        for (uint rr = 0u; rr < 2u; rr++) if (r0 + rr < P.rows) {\n"
  "            ulong dst = (ulong)(r0 + rr) * st;\n"
  "            if (P.B > 0u) Act[dst + 0u] = half(fast_silu(ga[rr].x, P.useM4) * ua[rr].x);\n"
  "            if (P.B > 1u) Act[dst + 1u] = half(fast_silu(ga[rr].y, P.useM4) * ua[rr].y);\n"
  "            if (P.B > 2u) Act[dst + 2u] = half(fast_silu(ga[rr].z, P.useM4) * ua[rr].z);\n"
  "            if (P.B > 3u) Act[dst + 3u] = half(fast_silu(ga[rr].w, P.useM4) * ua[rr].w);\n"
  "            if (P.B > 4u) Act[dst + 4u] = half(fast_silu(gb[rr].x, P.useM4) * ub[rr].x);\n"
  "            if (P.B > 5u) Act[dst + 5u] = half(fast_silu(gb[rr].y, P.useM4) * ub[rr].y);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_gate_up_swiglu_b8(\n"
  "    device const uint4 *SBG [[buffer(0)]],\n"
  "    constant half      *CBG [[buffer(1)]],\n"
  "    device const uint4 *SBU [[buffer(2)]],\n"
  "    constant half      *CBU [[buffer(3)]],\n"
  "    device const half4 *XT  [[buffer(4)]],\n"
  "    device half        *Act [[buffer(5)]],\n"
  "    constant GemvGateUpP &P [[buffer(6)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 2u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *g0 = SBG + (ulong)r0 * rs, *g1 = g0 + rs;\n"
  "    device const uint4 *u0 = SBU + (ulong)r0 * rs, *u1 = u0 + rs;\n"
  "    float4 ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;\n"
  "    float4 bg0 = 0, bg1 = 0, bu0 = 0, bu1 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *pg0 = g0 + sb * 17u, *pg1 = g1 + sb * 17u;\n"
  "        device const uint4 *pu0 = u0 + sb * 17u, *pu1 = u1 + sb * 17u;\n"
  "        half sg0 = ((device const half *)pg0)[grp], sg1 = ((device const half *)pg1)[grp];\n"
  "        half su0 = ((device const half *)pu0)[grp], su1 = ((device const half *)pu1)[grp];\n"
  "        uint2 pkg0 = ((device const uint2 *)(pg0 + 1u))[lane], pkg1 = ((device const uint2 *)(pg1 + 1u))[lane];\n"
  "        uint2 pku0 = ((device const uint2 *)(pu0 + 1u))[lane], pku1 = ((device const uint2 *)(pu1 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "        half4 hag0 = 0, hag1 = 0, hau0 = 0, hau1 = 0;\n"
  "        half4 hbg0 = 0, hbg1 = 0, hbu0 = 0, hbu1 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];\n"
  "            half wg0 = CBG[(pkg0.x >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.x >> (i * 4u)) & 15u];\n"
  "            half wu0 = CBU[(pku0.x >> (i * 4u)) & 15u], wu1 = CBU[(pku1.x >> (i * 4u)) & 15u];\n"
  "            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);\n"
  "            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);\n"
  "            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);\n"
  "            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];\n"
  "            half wg0 = CBG[(pkg0.y >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.y >> (i * 4u)) & 15u];\n"
  "            half wu0 = CBU[(pku0.y >> (i * 4u)) & 15u], wu1 = CBU[(pku1.y >> (i * 4u)) & 15u];\n"
  "            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);\n"
  "            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);\n"
  "            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);\n"
  "            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);\n"
  "        }\n"
  "        float fg0 = float(sg0), fg1 = float(sg1), fu0 = float(su0), fu1 = float(su1);\n"
  "        ag0 += float4(hag0) * fg0; bg0 += float4(hbg0) * fg0;\n"
  "        ag1 += float4(hag1) * fg1; bg1 += float4(hbg1) * fg1;\n"
  "        au0 += float4(hau0) * fu0; bu0 += float4(hbu0) * fu0;\n"
  "        au1 += float4(hau1) * fu1; bu1 += float4(hbu1) * fu1;\n"
  "    }\n"
  "    float4 ga[2] = {\n"
  "        float4(simd_sum(ag0.x), simd_sum(ag0.y), simd_sum(ag0.z), simd_sum(ag0.w)),\n"
  "        float4(simd_sum(ag1.x), simd_sum(ag1.y), simd_sum(ag1.z), simd_sum(ag1.w))\n"
  "    };\n"
  "    float4 gb[2] = {\n"
  "        float4(simd_sum(bg0.x), simd_sum(bg0.y), simd_sum(bg0.z), simd_sum(bg0.w)),\n"
  "        float4(simd_sum(bg1.x), simd_sum(bg1.y), simd_sum(bg1.z), simd_sum(bg1.w))\n"
  "    };\n"
  "    float4 ua[2] = {\n"
  "        float4(simd_sum(au0.x), simd_sum(au0.y), simd_sum(au0.z), simd_sum(au0.w)),\n"
  "        float4(simd_sum(au1.x), simd_sum(au1.y), simd_sum(au1.z), simd_sum(au1.w))\n"
  "    };\n"
  "    float4 ub[2] = {\n"
  "        float4(simd_sum(bu0.x), simd_sum(bu0.y), simd_sum(bu0.z), simd_sum(bu0.w)),\n"
  "        float4(simd_sum(bu1.x), simd_sum(bu1.y), simd_sum(bu1.z), simd_sum(bu1.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        uint st = P.stride;\n"
  "        for (uint rr = 0u; rr < 2u; rr++) if (r0 + rr < P.rows) {\n"
  "            ulong dst = (ulong)(r0 + rr) * st;\n"
  "            if (P.B > 0u) Act[dst + 0u] = half(fast_silu(ga[rr].x, P.useM4) * ua[rr].x);\n"
  "            if (P.B > 1u) Act[dst + 1u] = half(fast_silu(ga[rr].y, P.useM4) * ua[rr].y);\n"
  "            if (P.B > 2u) Act[dst + 2u] = half(fast_silu(ga[rr].z, P.useM4) * ua[rr].z);\n"
  "            if (P.B > 3u) Act[dst + 3u] = half(fast_silu(ga[rr].w, P.useM4) * ua[rr].w);\n"
  "            if (P.B > 4u) Act[dst + 4u] = half(fast_silu(gb[rr].x, P.useM4) * ub[rr].x);\n"
  "            if (P.B > 5u) Act[dst + 5u] = half(fast_silu(gb[rr].y, P.useM4) * ub[rr].y);\n"
  "            if (P.B > 6u) Act[dst + 6u] = half(fast_silu(gb[rr].z, P.useM4) * ub[rr].z);\n"
  "            if (P.B > 7u) Act[dst + 7u] = half(fast_silu(gb[rr].w, P.useM4) * ub[rr].w);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_gate_up_swiglu_b16(\n"
  "    device const uint4 *SBG [[buffer(0)]],\n"
  "    constant half      *CBG [[buffer(1)]],\n"
  "    device const uint4 *SBU [[buffer(2)]],\n"
  "    constant half      *CBU [[buffer(3)]],\n"
  "    device const half  *XT  [[buffer(4)]],\n"
  "    device half        *Act [[buffer(5)]],\n"
  "    constant GemvGateUpP &P [[buffer(6)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup half  sW[64 * 64]; // [0..31] Gate, [32..63] Up\n"
  "    threadgroup half  sX[64 * 16];\n"
  "    threadgroup float sO[64 * 16]; // [0..31] Gate, [32..63] Up\n"
  "    uint r0 = tg * 32u;\n"
  "    uint lr = tid >> 2;   // 0..31\n"
  "    uint sub = tid & 1u;  // 0..1 (cols 0..31 / 32..63)\n"
  "    uint isUp = (tid >> 1) & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = (isUp ? SBU : SBG) + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "    constant half *CB = isUp ? CBU : CBG;\n"
  "\n"
  "    simdgroup_float8x8 accG0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 accG1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 accU0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 accU1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half sc = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + (isUp * 32u + lr) * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB[(pk.x >>  0u) & 15u], CB[(pk.x >>  4u) & 15u], CB[(pk.x >>  8u) & 15u], CB[(pk.x >> 12u) & 15u]) * sc;\n"
  "            wDst[1] = half4(CB[(pk.x >> 16u) & 15u], CB[(pk.x >> 20u) & 15u], CB[(pk.x >> 24u) & 15u], CB[(pk.x >> 28u) & 15u]) * sc;\n"
  "            wDst[2] = half4(CB[(pk.y >>  0u) & 15u], CB[(pk.y >>  4u) & 15u], CB[(pk.y >>  8u) & 15u], CB[(pk.y >> 12u) & 15u]) * sc;\n"
  "            wDst[3] = half4(CB[(pk.y >> 16u) & 15u], CB[(pk.y >> 20u) & 15u], CB[(pk.y >> 24u) & 15u], CB[(pk.y >> 28u) & 15u]) * sc;\n"
  "            wDst[4] = half4(CB[(pk.z >>  0u) & 15u], CB[(pk.z >>  4u) & 15u], CB[(pk.z >>  8u) & 15u], CB[(pk.z >> 12u) & 15u]) * sc;\n"
  "            wDst[5] = half4(CB[(pk.z >> 16u) & 15u], CB[(pk.z >> 20u) & 15u], CB[(pk.z >> 24u) & 15u], CB[(pk.z >> 28u) & 15u]) * sc;\n"
  "            wDst[6] = half4(CB[(pk.w >>  0u) & 15u], CB[(pk.w >>  4u) & 15u], CB[(pk.w >>  8u) & 15u], CB[(pk.w >> 12u) & 15u]) * sc;\n"
  "            wDst[7] = half4(CB[(pk.w >> 16u) & 15u], CB[(pk.w >> 20u) & 15u], CB[(pk.w >> 24u) & 15u], CB[(pk.w >> 28u) & 15u]) * sc;\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 2u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 2;\n"
  "                uint b4 = idx4 & 3u;\n"
  "                uint bBase = b4 * 4u;\n"
  "                ulong xRow = (ulong)(k0 + kl) * 16u;\n"
  "                half4 xv;\n"
  "                if (bBase + 3u < P.B) {\n"
  "                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 4u + b4];\n"
  "                } else {\n"
  "                    xv = half4(\n"
  "                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                    );\n"
  "                }\n"
  "                ((threadgroup half4 *)sX)[idx4] = xv;\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 aG, aU, b0, b1;\n"
  "                simdgroup_load(aG, sW + (sg * 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(aU, sW + (32u + sg * 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(b0, sX + kk * 16u + 0u, 16);\n"
  "                simdgroup_load(b1, sX + kk * 16u + 8u, 16);\n"
  "                simdgroup_multiply_accumulate(accG0, aG, b0, accG0);\n"
  "                simdgroup_multiply_accumulate(accG1, aG, b1, accG1);\n"
  "                simdgroup_multiply_accumulate(accU0, aU, b0, accU0);\n"
  "                simdgroup_multiply_accumulate(accU1, aU, b1, accU1);\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    simdgroup_store(accG0, sO + (sg * 8u) * 16u + 0u, 16);\n"
  "    simdgroup_store(accG1, sO + (sg * 8u) * 16u + 8u, 16);\n"
  "    simdgroup_store(accU0, sO + (32u + sg * 8u) * 16u + 0u, 16);\n"
  "    simdgroup_store(accU1, sO + (32u + sg * 8u) * 16u + 8u, 16);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 32u * 16u; i += 128u) {\n"
  "        uint rr = i >> 4;\n"
  "        uint bb = i & 15u;\n"
  "        if (bb < P.B && (r0 + rr) < P.rows) {\n"
  "            float gv = sO[i];\n"
  "            float uv = sO[32u * 16u + i];\n"
  "            Act[(ulong)(r0 + rr) * P.stride + bb] = half(fast_silu(gv, P.useM4) * uv);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 7F-1b. Fused wGate + wUp + SwiGLU -> XT[rows, 32] (B = 17..32, 12 KB shmem, 2 TGs/core, 0-ULP!)\n"
  "kernel void sb512_gate_up_swiglu_b32(\n"
  "    device const uint4 *SBG  [[buffer(0)]],\n"
  "    constant half      *CBG  [[buffer(1)]],\n"
  "    device const uint4 *SBU  [[buffer(2)]],\n"
  "    constant half      *CBU  [[buffer(3)]],\n"
  "    device const half  *XT   [[buffer(4)]], // [cols, 32]\n"
  "    device half        *Act  [[buffer(5)]], // [rows, 32]\n"
  "    constant GemvGateUpP   &P    [[buffer(6)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[3072]; // 12 KB: sW[64*64]=8KB + sX[64*32]=4KB (reused as sO[64*32]=8KB)\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint r0 = tg * 32u;\n"
  "    uint lr = tid >> 2;\n"
  "    uint sub = tid & 1u;\n"
  "    uint isUp = (tid >> 1) & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = (isUp ? SBU : SBG) + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "    constant half *CB = isUp ? CBU : CBG;\n"
  "\n"
  "    simdgroup_float8x8 accG[4], accU[4];\n"
  "    #pragma unroll\n"
  "    for (uint j = 0u; j < 4u; j++) {\n"
  "        accG[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        accU[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half sc = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 4u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 3;\n"
  "                uint b4 = idx4 & 7u;\n"
  "                uint bBase = b4 * 4u;\n"
  "                half4 xv;\n"
  "                if (bBase + 3u < P.B) {\n"
  "                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 8u + b4];\n"
  "                } else {\n"
  "                    ulong xRow = (ulong)(k0 + kl) * 32u;\n"
  "                    xv = half4(\n"
  "                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                    );\n"
  "                }\n"
  "                ((threadgroup half4 *)sX)[idx4] = xv;\n"
  "            }\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + (isUp * 32u + lr) * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB[(pk.x >>  0u) & 15u], CB[(pk.x >>  4u) & 15u], CB[(pk.x >>  8u) & 15u], CB[(pk.x >> 12u) & 15u]) * sc;\n"
  "            wDst[1] = half4(CB[(pk.x >> 16u) & 15u], CB[(pk.x >> 20u) & 15u], CB[(pk.x >> 24u) & 15u], CB[(pk.x >> 28u) & 15u]) * sc;\n"
  "            wDst[2] = half4(CB[(pk.y >>  0u) & 15u], CB[(pk.y >>  4u) & 15u], CB[(pk.y >>  8u) & 15u], CB[(pk.y >> 12u) & 15u]) * sc;\n"
  "            wDst[3] = half4(CB[(pk.y >> 16u) & 15u], CB[(pk.y >> 20u) & 15u], CB[(pk.y >> 24u) & 15u], CB[(pk.y >> 28u) & 15u]) * sc;\n"
  "            wDst[4] = half4(CB[(pk.z >>  0u) & 15u], CB[(pk.z >>  4u) & 15u], CB[(pk.z >>  8u) & 15u], CB[(pk.z >> 12u) & 15u]) * sc;\n"
  "            wDst[5] = half4(CB[(pk.z >> 16u) & 15u], CB[(pk.z >> 20u) & 15u], CB[(pk.z >> 24u) & 15u], CB[(pk.z >> 28u) & 15u]) * sc;\n"
  "            wDst[6] = half4(CB[(pk.w >>  0u) & 15u], CB[(pk.w >>  4u) & 15u], CB[(pk.w >>  8u) & 15u], CB[(pk.w >> 12u) & 15u]) * sc;\n"
  "            wDst[7] = half4(CB[(pk.w >> 16u) & 15u], CB[(pk.w >> 20u) & 15u], CB[(pk.w >> 24u) & 15u], CB[(pk.w >> 28u) & 15u]) * sc;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 aG, aU, b[4];\n"
  "                simdgroup_load(aG, sW + (sg * 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(aU, sW + (32u + sg * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) {\n"
  "                    simdgroup_load(b[j], sX + kk * 32u + j * 8u, 32);\n"
  "                    simdgroup_multiply_accumulate(accG[j], aG, b[j], accG[j]);\n"
  "                    simdgroup_multiply_accumulate(accU[j], aU, b[j], accU[j]);\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint j = 0u; j < 4u; j++) {\n"
  "        simdgroup_store(accG[j], sO + (sg * 8u) * 32u + j * 8u, 32);\n"
  "        simdgroup_store(accU[j], sO + (32u + sg * 8u) * 32u + j * 8u, 32);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 32u * 32u; i += 128u) {\n"
  "        uint rr = i >> 5;\n"
  "        uint bb = i & 31u;\n"
  "        if (bb < P.B && (r0 + rr) < P.rows) {\n"
  "            Act[(ulong)(r0 + rr) * P.stride + bb] = half(fast_silu(sO[i], P.useM4) * sO[32u * 32u + i]);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 7F-1c. 2D-Tiled 32x64 Fused wGate + wUp + SwiGLU -> XT[rows, stride] (B > 32, 16 KB shmem, 2 TGs/core, 0-ULP!)\n"
  "kernel void sb512_gate_up_swiglu_b64(\n"
  "    device const uint4 *SBG  [[buffer(0)]],\n"
  "    constant half      *CBG  [[buffer(1)]],\n"
  "    device const uint4 *SBU  [[buffer(2)]],\n"
  "    constant half      *CBU  [[buffer(3)]],\n"
  "    device const half  *XT   [[buffer(4)]], // [cols, stride]\n"
  "    device half        *Act  [[buffer(5)]], // [rows, stride]\n"
  "    constant GemvGateUpP   &P    [[buffer(6)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[4096]; // 16 KB: sW[64*64]=8KB + sX[64*64]=8KB (reused as sO[64*64]=16KB)\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint b0 = tg.x * 64u;\n"
  "    uint r0 = tg.y * 32u;\n"
  "    uint st = P.stride;\n"
  "    bool fullB = (b0 + 64u <= P.B);\n"
  "\n"
  "    uint lr = tid >> 2;\n"
  "    uint isUp = (tid >> 1) & 1u;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = (isUp ? SBU : SBG) + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "    constant half *CB = isUp ? CBU : CBG;\n"
  "\n"
  "    uint sr = (sg >> 1) * 32u;\n"
  "    uint sc = (sg & 1u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "\n"
  "            if (fullB) {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] =\n"
  "                        ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                }\n"
  "            } else {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    uint bBase = b0 + b4 * 4u;\n"
  "                    half4 xv;\n"
  "                    if (bBase + 3u < P.B) {\n"
  "                        xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                    } else {\n"
  "                        ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                        xv = half4(\n"
  "                            (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                            (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                            (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                            (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                        );\n"
  "                    }\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] = xv;\n"
  "                }\n"
  "            }\n"
  "\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + (isUp * 32u + lr) * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB[(pk.x >>  0u) & 15u], CB[(pk.x >>  4u) & 15u], CB[(pk.x >>  8u) & 15u], CB[(pk.x >> 12u) & 15u]) * scv;\n"
  "            wDst[1] = half4(CB[(pk.x >> 16u) & 15u], CB[(pk.x >> 20u) & 15u], CB[(pk.x >> 24u) & 15u], CB[(pk.x >> 28u) & 15u]) * scv;\n"
  "            wDst[2] = half4(CB[(pk.y >>  0u) & 15u], CB[(pk.y >>  4u) & 15u], CB[(pk.y >>  8u) & 15u], CB[(pk.y >> 12u) & 15u]) * scv;\n"
  "            wDst[3] = half4(CB[(pk.y >> 16u) & 15u], CB[(pk.y >> 20u) & 15u], CB[(pk.y >> 24u) & 15u], CB[(pk.y >> 28u) & 15u]) * scv;\n"
  "            wDst[4] = half4(CB[(pk.z >>  0u) & 15u], CB[(pk.z >>  4u) & 15u], CB[(pk.z >>  8u) & 15u], CB[(pk.z >> 12u) & 15u]) * scv;\n"
  "            wDst[5] = half4(CB[(pk.z >> 16u) & 15u], CB[(pk.z >> 20u) & 15u], CB[(pk.z >> 24u) & 15u], CB[(pk.z >> 28u) & 15u]) * scv;\n"
  "            wDst[6] = half4(CB[(pk.w >>  0u) & 15u], CB[(pk.w >>  4u) & 15u], CB[(pk.w >>  8u) & 15u], CB[(pk.w >> 12u) & 15u]) * scv;\n"
  "            wDst[7] = half4(CB[(pk.w >> 16u) & 15u], CB[(pk.w >> 20u) & 15u], CB[(pk.w >> 24u) & 15u], CB[(pk.w >> 28u) & 15u]) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 64u + sc + j * 8u, 64);\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (uint j = 0u; j < 4u; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 64u + sc + j * 8u, 64);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 32u * 64u; i += 128u) {\n"
  "        uint rr = i >> 6;\n"
  "        uint bb = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            Act[(ulong)(r0 + rr) * st + (b0 + bb)] = half(fast_silu(sO[i], P.useM4) * sO[32u * 64u + i]);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 7F-2. TRACK 1A: FUSED RESIDUAL ADD EPILOGUE (Row-Major Out = ResIn + W*XT)\n"
  "//       Eliminates vec_add_f32 (64 dispatches/step)! 0 ULP bit-exact!\n"
  "// =========================================================================\n"
  "kernel void sb512_res_rm_k1(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half  *X     [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r = tg * 4u + sg;\n"
  "    if (r >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    device const uint4 *rowSB = SB + (ulong)r * P.nSB * 17u;\n"
  "    float acc = 0.0f;\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        half sc = ((device const half *)p)[grp];\n"
  "        uint2 pk = ((device const uint2 *)(p + 1u))[lane];\n"
  "        device const half4 *xp = (device const half4 *)(X + sb * 512u + lane * 16u);\n"
  "        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];\n"
  "        half h = 0.0h;\n"
  "        h = fma(CB16[(pk.x >>  0u) & 15u], x0.x, h);\n"
  "        h = fma(CB16[(pk.x >>  4u) & 15u], x0.y, h);\n"
  "        h = fma(CB16[(pk.x >>  8u) & 15u], x0.z, h);\n"
  "        h = fma(CB16[(pk.x >> 12u) & 15u], x0.w, h);\n"
  "        h = fma(CB16[(pk.x >> 16u) & 15u], x1.x, h);\n"
  "        h = fma(CB16[(pk.x >> 20u) & 15u], x1.y, h);\n"
  "        h = fma(CB16[(pk.x >> 24u) & 15u], x1.z, h);\n"
  "        h = fma(CB16[(pk.x >> 28u) & 15u], x1.w, h);\n"
  "        h = fma(CB16[(pk.y >>  0u) & 15u], x2.x, h);\n"
  "        h = fma(CB16[(pk.y >>  4u) & 15u], x2.y, h);\n"
  "        h = fma(CB16[(pk.y >>  8u) & 15u], x2.z, h);\n"
  "        h = fma(CB16[(pk.y >> 12u) & 15u], x2.w, h);\n"
  "        h = fma(CB16[(pk.y >> 16u) & 15u], x3.x, h);\n"
  "        h = fma(CB16[(pk.y >> 20u) & 15u], x3.y, h);\n"
  "        h = fma(CB16[(pk.y >> 24u) & 15u], x3.z, h);\n"
  "        h = fma(CB16[(pk.y >> 28u) & 15u], x3.w, h);\n"
  "        acc += float(h) * float(sc);\n"
  "    }\n"
  "    acc = simd_sum(acc);\n"
  "    if (lane == 0u) Out[r] = ResIn[r] + acc;\n"
  "}\n"
  "\n"
  "kernel void sb512_res_rm_b4(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half4 *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 4u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u, *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u, *p3 = row3 + sb * 17u;\n"
  "        half sc0 = ((device const half *)p0)[grp], sc1 = ((device const half *)p1)[grp];\n"
  "        half sc2 = ((device const half *)p2)[grp], sc3 = ((device const half *)p3)[grp];\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane], pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane], pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + sb * 512u + lane * 16u;\n"
  "        half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv = xp[i];\n"
  "            h0 = fma(CB16[(pk0.x >> (i * 4u)) & 15u], xv, h0);\n"
  "            h1 = fma(CB16[(pk1.x >> (i * 4u)) & 15u], xv, h1);\n"
  "            h2 = fma(CB16[(pk2.x >> (i * 4u)) & 15u], xv, h2);\n"
  "            h3 = fma(CB16[(pk3.x >> (i * 4u)) & 15u], xv, h3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv = xp[i + 8u];\n"
  "            h0 = fma(CB16[(pk0.y >> (i * 4u)) & 15u], xv, h0);\n"
  "            h1 = fma(CB16[(pk1.y >> (i * 4u)) & 15u], xv, h1);\n"
  "            h2 = fma(CB16[(pk2.y >> (i * 4u)) & 15u], xv, h2);\n"
  "            h3 = fma(CB16[(pk3.y >> (i * 4u)) & 15u], xv, h3);\n"
  "        }\n"
  "        a0 += float4(h0) * float(sc0); a1 += float4(h1) * float(sc1);\n"
  "        a2 += float4(h2) * float(sc2); a3 += float4(h3) * float(sc3);\n"
  "    }\n"
  "    float4 s[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {\n"
  "            uint r = r0 + rr;\n"
  "            if (P.B > 0u) Out[r] = ResIn[r] + s[rr].x;\n"
  "            if (P.B > 1u) Out[P.rows + r] = ResIn[P.rows + r] + s[rr].y;\n"
  "            if (P.B > 2u) Out[2u * P.rows + r] = ResIn[2u * P.rows + r] + s[rr].z;\n"
  "            if (P.B > 3u) Out[3u * P.rows + r] = ResIn[3u * P.rows + r] + s[rr].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_res_rm_b6(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half4 *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 4u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs, *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs, *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    float2 b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u, *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u, *p3 = row3 + sb * 17u;\n"
  "        half sc0 = ((device const half *)p0)[grp], sc1 = ((device const half *)p1)[grp];\n"
  "        half sc2 = ((device const half *)p2)[grp], sc3 = ((device const half *)p3)[grp];\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane], pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane], pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;\n"
  "        half2 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u]; half2 xv1 = xp[i * 2u + 1u].xy;\n"
  "            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u], w1 = CB16[(pk1.x >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u], w3 = CB16[(pk3.x >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u]; half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;\n"
  "            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u], w1 = CB16[(pk1.y >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u], w3 = CB16[(pk3.y >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        float f0 = float(sc0), f1 = float(sc1), f2 = float(sc2), f3 = float(sc3);\n"
  "        a0 += float4(ha0) * f0; b0 += float2(hb0) * f0;\n"
  "        a1 += float4(ha1) * f1; b1 += float2(hb1) * f1;\n"
  "        a2 += float4(ha2) * f2; b2 += float2(hb2) * f2;\n"
  "        a3 += float4(ha3) * f3; b3 += float2(hb3) * f3;\n"
  "    }\n"
  "    float4 sa[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    float2 sb2[4] = {\n"
  "        float2(simd_sum(b0.x), simd_sum(b0.y)),\n"
  "        float2(simd_sum(b1.x), simd_sum(b1.y)),\n"
  "        float2(simd_sum(b2.x), simd_sum(b2.y)),\n"
  "        float2(simd_sum(b3.x), simd_sum(b3.y))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {\n"
  "            uint r = r0 + rr;\n"
  "            if (P.B > 0u) Out[r] = ResIn[r] + sa[rr].x;\n"
  "            if (P.B > 1u) Out[P.rows + r] = ResIn[P.rows + r] + sa[rr].y;\n"
  "            if (P.B > 2u) Out[2u * P.rows + r] = ResIn[2u * P.rows + r] + sa[rr].z;\n"
  "            if (P.B > 3u) Out[3u * P.rows + r] = ResIn[3u * P.rows + r] + sa[rr].w;\n"
  "            if (P.B > 4u) Out[4u * P.rows + r] = ResIn[4u * P.rows + r] + sb2[rr].x;\n"
  "            if (P.B > 5u) Out[5u * P.rows + r] = ResIn[5u * P.rows + r] + sb2[rr].y;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_res_rm_b8(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half4 *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r0 = (tg * 4u + sg) * 4u;\n"
  "    if (r0 >= P.rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)P.nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs, *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs, *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u, *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u, *p3 = row3 + sb * 17u;\n"
  "        half sc0 = ((device const half *)p0)[grp], sc1 = ((device const half *)p1)[grp];\n"
  "        half sc2 = ((device const half *)p2)[grp], sc3 = ((device const half *)p3)[grp];\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane], pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane], pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;\n"
  "        half4 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];\n"
  "            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u], w1 = CB16[(pk1.x >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u], w3 = CB16[(pk3.x >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];\n"
  "            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u], w1 = CB16[(pk1.y >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u], w3 = CB16[(pk3.y >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        float f0 = float(sc0), f1 = float(sc1), f2 = float(sc2), f3 = float(sc3);\n"
  "        a0 += float4(ha0) * f0; b0 += float4(hb0) * f0;\n"
  "        a1 += float4(ha1) * f1; b1 += float4(hb1) * f1;\n"
  "        a2 += float4(ha2) * f2; b2 += float4(hb2) * f2;\n"
  "        a3 += float4(ha3) * f3; b3 += float4(hb3) * f3;\n"
  "    }\n"
  "    float4 sa[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    float4 sb4[4] = {\n"
  "        float4(simd_sum(b0.x), simd_sum(b0.y), simd_sum(b0.z), simd_sum(b0.w)),\n"
  "        float4(simd_sum(b1.x), simd_sum(b1.y), simd_sum(b1.z), simd_sum(b1.w)),\n"
  "        float4(simd_sum(b2.x), simd_sum(b2.y), simd_sum(b2.z), simd_sum(b2.w)),\n"
  "        float4(simd_sum(b3.x), simd_sum(b3.y), simd_sum(b3.z), simd_sum(b3.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {\n"
  "            uint r = r0 + rr;\n"
  "            if (P.B > 0u) Out[r] = ResIn[r] + sa[rr].x;\n"
  "            if (P.B > 1u) Out[P.rows + r] = ResIn[P.rows + r] + sa[rr].y;\n"
  "            if (P.B > 2u) Out[2u * P.rows + r] = ResIn[2u * P.rows + r] + sa[rr].z;\n"
  "            if (P.B > 3u) Out[3u * P.rows + r] = ResIn[3u * P.rows + r] + sa[rr].w;\n"
  "            if (P.B > 4u) Out[4u * P.rows + r] = ResIn[4u * P.rows + r] + sb4[rr].x;\n"
  "            if (P.B > 5u) Out[5u * P.rows + r] = ResIn[5u * P.rows + r] + sb4[rr].y;\n"
  "            if (P.B > 6u) Out[6u * P.rows + r] = ResIn[6u * P.rows + r] + sb4[rr].z;\n"
  "            if (P.B > 7u) Out[7u * P.rows + r] = ResIn[7u * P.rows + r] + sb4[rr].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_res_rm_b16(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half  *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup half  sW[64 * 64];\n"
  "    threadgroup half  sX[64 * 16];\n"
  "    threadgroup float sO[64 * 16];\n"
  "    uint r0 = tg * 64u;\n"
  "    uint lr = tid >> 1;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half sc = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;\n"
  "            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;\n"
  "            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;\n"
  "            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;\n"
  "            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;\n"
  "            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;\n"
  "            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;\n"
  "            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 2u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 2;\n"
  "                uint b4 = idx4 & 3u;\n"
  "                uint bBase = b4 * 4u;\n"
  "                ulong xRow = (ulong)(k0 + kl) * 16u;\n"
  "                half4 xv;\n"
  "                if (bBase + 3u < P.B) {\n"
  "                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 4u + b4];\n"
  "                } else {\n"
  "                    xv = half4(\n"
  "                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                    );\n"
  "                }\n"
  "                ((threadgroup half4 *)sX)[idx4] = xv;\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a0, a1, b0, b1;\n"
  "                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);\n"
  "                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);\n"
  "                simdgroup_load(b0, sX + kk * 16u + 0u, 16);\n"
  "                simdgroup_load(b1, sX + kk * 16u + 8u, 16);\n"
  "                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
  "                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
  "                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
  "                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    simdgroup_store(acc00, sO + (sg * 16u) * 16u + 0u, 16);\n"
  "    simdgroup_store(acc01, sO + (sg * 16u) * 16u + 8u, 16);\n"
  "    simdgroup_store(acc10, sO + (sg * 16u + 8u) * 16u + 0u, 16);\n"
  "    simdgroup_store(acc11, sO + (sg * 16u + 8u) * 16u + 8u, 16);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 16u; i += 128u) {\n"
  "        uint rr = i >> 4;\n"
  "        uint bb = i & 15u;\n"
  "        if (bb < P.B && (r0 + rr) < P.rows) {\n"
  "            ulong idx = (ulong)bb * P.rows + r0 + rr;\n"
  "            Out[idx] = ResIn[idx] + sO[i];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_res_rm_b32(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half  *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[3072]; // 12 KB: sW[64*64]=8KB + sX[64*32]=4KB (reused as sO[64*32]=8KB)\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint r0 = tg * 64u;\n"
  "    uint lr = tid >> 1;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    simdgroup_float8x8 acc0[4], acc1[4];\n"
  "    #pragma unroll\n"
  "    for (uint j = 0u; j < 4u; j++) {\n"
  "        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half sc = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 4u; t++) {\n"
  "                uint idx4 = tid + t * 128u;\n"
  "                uint kl = idx4 >> 3;\n"
  "                uint b4 = idx4 & 7u;\n"
  "                uint bBase = b4 * 4u;\n"
  "                half4 xv;\n"
  "                if (bBase + 3u < P.B) {\n"
  "                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 8u + b4];\n"
  "                } else {\n"
  "                    ulong xRow = (ulong)(k0 + kl) * 32u;\n"
  "                    xv = half4(\n"
  "                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                    );\n"
  "                }\n"
  "                ((threadgroup half4 *)sX)[idx4] = xv;\n"
  "            }\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;\n"
  "            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;\n"
  "            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;\n"
  "            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;\n"
  "            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;\n"
  "            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;\n"
  "            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;\n"
  "            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a0, a1, b[4];\n"
  "                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);\n"
  "                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) {\n"
  "                    simdgroup_load(b[j], sX + kk * 32u + j * 8u, 32);\n"
  "                    simdgroup_multiply_accumulate(acc0[j], a0, b[j], acc0[j]);\n"
  "                    simdgroup_multiply_accumulate(acc1[j], a1, b[j], acc1[j]);\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint j = 0u; j < 4u; j++) {\n"
  "        simdgroup_store(acc0[j], sO + (sg * 16u) * 32u + j * 8u, 32);\n"
  "        simdgroup_store(acc1[j], sO + (sg * 16u + 8u) * 32u + j * 8u, 32);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 32u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if (bb < P.B && (r0 + rr) < P.rows) {\n"
  "            ulong idx = (ulong)bb * P.rows + r0 + rr;\n"
  "            Out[idx] = ResIn[idx] + sO[rr * 32u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_res_rm_b64(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half  *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[4096]; // 16 KB: sW[64*64]=8KB + sX[64*64]=8KB (reused as sO[64*64]=16KB)\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint b0 = tg.x * 64u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = P.stride;\n"
  "    bool fullB = (b0 + 64u <= P.B);\n"
  "\n"
  "    uint lr = tid >> 1;\n"
  "    uint sub = tid & 1u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    uint sr = (sg >> 1) * 32u;\n"
  "    uint sc = (sg & 1u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);\n"
  "\n"
  "            if (fullB) {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] =\n"
  "                        ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                }\n"
  "            } else {\n"
  "                #pragma unroll\n"
  "                for (uint t = 0u; t < 8u; t++) {\n"
  "                    uint idx4 = tid + t * 128u;\n"
  "                    uint kl = idx4 >> 4;\n"
  "                    uint b4 = idx4 & 15u;\n"
  "                    uint bBase = b0 + b4 * 4u;\n"
  "                    half4 xv;\n"
  "                    if (bBase + 3u < P.B) {\n"
  "                        xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];\n"
  "                    } else {\n"
  "                        ulong xRow = (ulong)(k0 + kl) * st;\n"
  "                        xv = half4(\n"
  "                            (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),\n"
  "                            (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),\n"
  "                            (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),\n"
  "                            (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)\n"
  "                        );\n"
  "                    }\n"
  "                    ((threadgroup half4 *)(sX + kl * 64u))[b4] = xv;\n"
  "                }\n"
  "            }\n"
  "\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);\n"
  "            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * scv;\n"
  "            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * scv;\n"
  "            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * scv;\n"
  "            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * scv;\n"
  "            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * scv;\n"
  "            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * scv;\n"
  "            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * scv;\n"
  "            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 64u + sc + j * 8u, 64);\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (uint j = 0u; j < 4u; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 64u + sc + j * 8u, 64);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 64u; i += 128u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            ulong idx = (ulong)(b0 + bb) * P.rows + r0 + rr;\n"
  "            Out[idx] = ResIn[idx] + sO[rr * 64u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// F4-T05 — wide fused epilogues (64 x 128 batch tile, 256 threads, 8 SGs).\n"
  "//\n"
  "// Same arithmetic as the b64 epilogues (bit-exact), but each weight row is\n"
  "// dequantized once per 128 batch columns instead of once per 64. Shared memory\n"
  "// is 32 KB (sO) so the scheduler keeps one TG per core, the same 8 warps/core\n"
  "// as two b64 TGs, while halving the weight decode traffic.\n"
  "// =========================================================================\n"
  "\n"
  "kernel void sb512_res_rm_b128(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half  *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[8192]; // 32 KB: sW 8KB + sX 16KB, reused as sO 32KB\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "    threadgroup half dummyCb[1];\n"
  "\n"
  "    uint b0 = tg.x * 128u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = P.stride;\n"
  "    bool fullB = (b0 + 128u <= P.B);\n"
  "\n"
  "    uint lr = tid >> 2;\n"
  "    uint sub = tid & 3u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    uint sr = (sg >> 2) * 32u;\n"
  "    uint sc = (sg & 3u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint2 pk = validR ? ((device const uint2 *)wPtr)[g * 4u + sub] : uint2(0u);\n"
  "            sb512_load_x<256, 64, 128, 0>(XT, k0, b0, st, fullB ? 1u : 0u, P.B, tid, sX);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 16u);\n"
  "            wDst[0] = sb512_cb4<0>(pk.x & 0xffffu, CB16, dummyCb, 0u) * scv;\n"
  "            wDst[1] = sb512_cb4<0>(pk.x >> 16, CB16, dummyCb, 0u) * scv;\n"
  "            wDst[2] = sb512_cb4<0>(pk.y & 0xffffu, CB16, dummyCb, 0u) * scv;\n"
  "            wDst[3] = sb512_cb4<0>(pk.y >> 16, CB16, dummyCb, 0u) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 128u + sc + j * 8u, 128);\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (uint j = 0u; j < 4u; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 128u + sc + j * 8u, 128);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 64u * 128u; i += 256u) {\n"
  "        uint bb = i >> 6;\n"
  "        uint rr = i & 63u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            ulong idx = (ulong)(b0 + bb) * P.rows + r0 + rr;\n"
  "            Out[idx] = ResIn[idx] + sO[rr * 128u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_gate_up_swiglu_b128(\n"
  "    device const uint4 *SBG  [[buffer(0)]],\n"
  "    constant half      *CBG  [[buffer(1)]],\n"
  "    device const uint4 *SBU  [[buffer(2)]],\n"
  "    constant half      *CBU  [[buffer(3)]],\n"
  "    device const half  *XT   [[buffer(4)]],\n"
  "    device half        *Act  [[buffer(5)]],\n"
  "    constant GemvGateUpP &P  [[buffer(6)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile (32 rows)\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[8192]; // 32 KB: sW 8KB + sX 16KB, reused as sO 32KB\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "    threadgroup half dummyCb[1];\n"
  "\n"
  "    uint b0 = tg.x * 128u;\n"
  "    uint r0 = tg.y * 32u;\n"
  "    uint st = P.stride;\n"
  "    bool fullB = (b0 + 128u <= P.B);\n"
  "\n"
  "    uint lr = tid >> 2;          // 0..63: rows 0..31 gate, 32..63 up\n"
  "    uint sub = tid & 3u;\n"
  "    bool isUp = (lr >= 32u);\n"
  "    uint row = lr & 31u;\n"
  "    bool validR = (r0 + row) < P.rows;\n"
  "    device const uint4 *rowSB = (isUp ? SBU : SBG) +\n"
  "                                (ulong)(r0 + row) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    uint sr = (sg >> 2) * 32u;\n"
  "    uint sc = (sg & 3u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            uint k0 = sb * 512u + g * 64u;\n"
  "            half scv = validR ? scPtr[g] : half(0.0h);\n"
  "            uint2 pk = validR ? ((device const uint2 *)wPtr)[g * 4u + sub] : uint2(0u);\n"
  "            sb512_load_x<256, 64, 128, 0>(XT, k0, b0, st, fullB ? 1u : 0u, P.B, tid, sX);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 16u);\n"
  "            constant half *CB = isUp ? CBU : CBG;\n"
  "            wDst[0] = sb512_cb4<0>(pk.x & 0xffffu, CB, dummyCb, 0u) * scv;\n"
  "            wDst[1] = sb512_cb4<0>(pk.x >> 16, CB, dummyCb, 0u) * scv;\n"
  "            wDst[2] = sb512_cb4<0>(pk.y & 0xffffu, CB, dummyCb, 0u) * scv;\n"
  "            wDst[3] = sb512_cb4<0>(pk.y >> 16, CB, dummyCb, 0u) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 128u + sc + j * 8u, 128);\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (uint j = 0u; j < 4u; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 128u + sc + j * 8u, 128);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 32u * 128u; i += 256u) {\n"
  "        uint rr = i >> 7;\n"
  "        uint bb = i & 127u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            Act[(ulong)(r0 + rr) * st + (b0 + bb)] =\n"
  "                half(fast_silu(sO[rr * 128u + bb], P.useM4) * sO[(32u + rr) * 128u + bb]);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// Wide residual epilogue with K=32 and per-SG scratch: 12 KB shared allows two\n"
  "// TGs per core (16 warps), unlike the 32 KB sO variant.\n"
  "kernel void sb512_res_rm_b128e(\n"
  "    device const uint4 *SB    [[buffer(0)]],\n"
  "    constant half      *CB16  [[buffer(1)]],\n"
  "    device const half  *XT    [[buffer(2)]],\n"
  "    device const float *ResIn [[buffer(3)]],\n"
  "    device float       *Out   [[buffer(4)]],\n"
  "    constant GemvResP  &P     [[buffer(5)]],\n"
  "    uint2 tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[3072]; // 12 KB: sW[64*32]=4KB + sX[32*128]=8KB\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 1024);\n"
  "    threadgroup half dummyCb[1];\n"
  "\n"
  "    uint b0 = tg.x * 128u;\n"
  "    uint r0 = tg.y * 64u;\n"
  "    uint st = P.stride;\n"
  "    bool fullB = (b0 + 128u <= P.B);\n"
  "\n"
  "    uint lr = tid >> 2;\n"
  "    uint sub = tid & 3u;\n"
  "    bool validR = (r0 + lr) < P.rows;\n"
  "    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;\n"
  "\n"
  "    uint sr = (sg >> 2) * 32u;\n"
  "    uint sc = (sg & 3u) * 32u;\n"
  "\n"
  "    simdgroup_float8x8 acc[4][4];\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    for (uint sb = 0u; sb < P.nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        device const half *scPtr = (device const half *)p;\n"
  "        device const uint4 *wPtr = p + 1u;\n"
  "        for (uint gc = 0u; gc < 16u; gc++) {\n"
  "            uint kg = gc >> 1;\n"
  "            uint halfg = gc & 1u;\n"
  "            uint k0 = sb * 512u + kg * 64u + halfg * 32u;\n"
  "            half scv = validR ? scPtr[kg] : half(0.0h);\n"
  "            uint pk = validR ? ((device const uint *)wPtr)[kg * 8u + halfg * 4u + sub] : 0u;\n"
  "            sb512_load_x<256, 32, 128, 0>(XT, k0, b0, st, fullB ? 1u : 0u, P.B, tid, sX);\n"
  "            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 32u + sub * 8u);\n"
  "            wDst[0] = sb512_cb4<0>(pk & 0xffffu, CB16, dummyCb, 0u) * scv;\n"
  "            wDst[1] = sb512_cb4<0>(pk >> 16, CB16, dummyCb, 0u) * scv;\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint kk = 0u; kk < 32u; kk += 8u) {\n"
  "                simdgroup_half8x8 a[4], b[4];\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 32u + kk, 32);\n"
  "                #pragma unroll\n"
  "                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 128u + sc + j * 8u, 128);\n"
  "                #pragma unroll\n"
  "                for (uint i = 0u; i < 4u; i++) {\n"
  "                    #pragma unroll\n"
  "                    for (uint j = 0u; j < 4u; j++) {\n"
  "                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);\n"
  "                    }\n"
  "                }\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "\n"
  "    // Per-SG transpose scratch in sW (16 SGs x 64 floats = 4 KB, sW is 4 KB).\n"
  "    threadgroup float *scratch = (threadgroup float *)sW;\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 4u; i++) {\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 4u; j++) {\n"
  "            threadgroup float *dst = scratch + sg * 64u;\n"
  "            simdgroup_store(acc[i][j], dst, 8);\n"
  "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "            for (uint t = lane; t < 64u; t += 32u) {\n"
  "                uint m = t & 7u;\n"
  "                uint n = t >> 3;\n"
  "                uint bb = b0 + sc + j * 8u + n;\n"
  "                uint rr = r0 + sr + i * 8u + m;\n"
  "                if (bb < P.B && rr < P.rows) {\n"
  "                    ulong idx = (ulong)bb * P.rows + rr;\n"
  "                    Out[idx] = ResIn[idx] + dst[m * 8u + n];\n"
  "                }\n"
  "            }\n"
  "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void gemv_f32_small_xt(\n"
  "    device const float4 *W [[buffer(0)]],\n"
  "    device const half   *XT [[buffer(1)]],\n"
  "    device float        *O [[buffer(2)]],\n"
  "    constant SmallP     &P [[buffer(3)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = row, y = bChunk (8 tokens/chunk)\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r = gid.x;\n"
  "    uint b0 = gid.y * 8u;\n"
  "    if (r >= P.rows || b0 >= P.B) return;\n"
  "    uint bn = min(8u, P.B - b0);\n"
  "    uint cols4 = P.cols >> 2;\n"
  "    uint st = P.stride;\n"
  "    device const float4 *wr = W + (ulong)r * cols4;\n"
  "\n"
  "    if (st == 1u) {\n"
  "        float a0 = 0.0f;\n"
  "        for (uint c = lane; c < cols4; c += 32u) {\n"
  "            half4 xv = ((device const half4 *)XT)[c];\n"
  "            a0 += dot(wr[c], float4(xv));\n"
  "        }\n"
  "        a0 = simd_sum(a0);\n"
  "        if (lane == 0u) O[r] = a0;\n"
  "        return;\n"
  "    }\n"
  "\n"
  "    if (st == 4u) {\n"
  "        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
  "        for (uint c = lane; c < cols4; c += 32u) {\n"
  "            float4 wv = wr[c];\n"
  "            ulong k0 = (ulong)(c * 4u);\n"
  "            half4 x0 = ((device const half4 *)XT)[k0];\n"
  "            half4 x1 = ((device const half4 *)XT)[k0 + 1ul];\n"
  "            half4 x2 = ((device const half4 *)XT)[k0 + 2ul];\n"
  "            half4 x3 = ((device const half4 *)XT)[k0 + 3ul];\n"
  "            a0 += dot(wv, float4(float(x0.x), float(x1.x), float(x2.x), float(x3.x)));\n"
  "            a1 += dot(wv, float4(float(x0.y), float(x1.y), float(x2.y), float(x3.y)));\n"
  "            a2 += dot(wv, float4(float(x0.z), float(x1.z), float(x2.z), float(x3.z)));\n"
  "            a3 += dot(wv, float4(float(x0.w), float(x1.w), float(x2.w), float(x3.w)));\n"
  "        }\n"
  "        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);\n"
  "        if (lane == 0u) {\n"
  "            if (bn > 0u) O[(b0 + 0u) * P.rows + r] = a0;\n"
  "            if (bn > 1u) O[(b0 + 1u) * P.rows + r] = a1;\n"
  "            if (bn > 2u) O[(b0 + 2u) * P.rows + r] = a2;\n"
  "            if (bn > 3u) O[(b0 + 3u) * P.rows + r] = a3;\n"
  "        }\n"
  "        return;\n"
  "    }\n"
  "\n"
  "    // st >= 8u (8, 16, 32, 64+): b0 is a multiple of 8, so 8 contiguous halfs are always in-bounds & 16B aligned!\n"
  "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
  "    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n"
  "    for (uint c = lane; c < cols4; c += 32u) {\n"
  "        float4 wv = wr[c];\n"
  "        ulong k0 = (ulong)(c * 4u);\n"
  "        device const half4 *p0 = (device const half4 *)(XT + k0 * st + b0);\n"
  "        device const half4 *p1 = (device const half4 *)(XT + (k0 + 1ul) * st + b0);\n"
  "        device const half4 *p2 = (device const half4 *)(XT + (k0 + 2ul) * st + b0);\n"
  "        device const half4 *p3 = (device const half4 *)(XT + (k0 + 3ul) * st + b0);\n"
  "        half4 x0a = p0[0], x0b = p0[1];\n"
  "        half4 x1a = p1[0], x1b = p1[1];\n"
  "        half4 x2a = p2[0], x2b = p2[1];\n"
  "        half4 x3a = p3[0], x3b = p3[1];\n"
  "        a0 += dot(wv, float4(float(x0a.x), float(x1a.x), float(x2a.x), float(x3a.x)));\n"
  "        a1 += dot(wv, float4(float(x0a.y), float(x1a.y), float(x2a.y), float(x3a.y)));\n"
  "        a2 += dot(wv, float4(float(x0a.z), float(x1a.z), float(x2a.z), float(x3a.z)));\n"
  "        a3 += dot(wv, float4(float(x0a.w), float(x1a.w), float(x2a.w), float(x3a.w)));\n"
  "        a4 += dot(wv, float4(float(x0b.x), float(x1b.x), float(x2b.x), float(x3b.x)));\n"
  "        a5 += dot(wv, float4(float(x0b.y), float(x1b.y), float(x2b.y), float(x3b.y)));\n"
  "        a6 += dot(wv, float4(float(x0b.z), float(x1b.z), float(x2b.z), float(x3b.z)));\n"
  "        a7 += dot(wv, float4(float(x0b.w), float(x1b.w), float(x2b.w), float(x3b.w)));\n"
  "    }\n"
  "    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);\n"
  "    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);\n"
  "    if (lane == 0u) {\n"
  "        if (bn > 0u) O[(b0 + 0u) * P.rows + r] = a0;\n"
  "        if (bn > 1u) O[(b0 + 1u) * P.rows + r] = a1;\n"
  "        if (bn > 2u) O[(b0 + 2u) * P.rows + r] = a2;\n"
  "        if (bn > 3u) O[(b0 + 3u) * P.rows + r] = a3;\n"
  "        if (bn > 4u) O[(b0 + 4u) * P.rows + r] = a4;\n"
  "        if (bn > 5u) O[(b0 + 5u) * P.rows + r] = a5;\n"
  "        if (bn > 6u) O[(b0 + 6u) * P.rows + r] = a6;\n"
  "        if (bn > 7u) O[(b0 + 7u) * P.rows + r] = a7;\n"
  "    }\n"
  "}\n"
  "\n"
  "// 8b. Fused Hardware MMA for DeltaNet wA + wB at prefill B >= 16 (reads XT ONCE for both wA and wB!)\n"
  "//     Grid: (ceil(B/16), ceil(rows/16), 1), 128 threads (4 SGs), 6 KB shmem!\n"
  "kernel void gemm_f32_ab_mma(\n"
  "    device const float *WA [[buffer(0)]],\n"
  "    device const float *WB [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],\n"
  "    device float       *OA [[buffer(3)]],\n"
  "    device float       *OB [[buffer(4)]],\n"
  "    constant SmallP    &P [[buffer(5)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup half sW[32 * 64]; // 4096 B (rows 0..15 = WA, rows 16..31 = WB)\n"
  "    threadgroup half sX[64 * 16]; // 2048 B\n"
  "    uint b0 = gid.x * 16u;\n"
  "    uint r0 = gid.y * 16u;\n"
  "    uint st = P.stride;\n"
  "    uint isB = sg >> 1;\n"
  "    uint bOff = (sg & 1u) * 8u;\n"
  "    uint rOff = isB * 16u;\n"
  "\n"
  "    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "\n"
  "    for (uint k0 = 0u; k0 < P.cols; k0 += 64u) {\n"
  "        for (uint i = tid; i < 256u; i += 128u) {\n"
  "            uint rr = i >> 4, k4 = (i & 15u) * 4u;\n"
  "            uint r = r0 + rr, k = k0 + k4;\n"
  "            bool ok = (r < P.rows) && ((k + 3u) < P.cols);\n"
  "            ((threadgroup half4 *)sW)[i] = ok\n"
  "                ? half4(((device const float4 *)(WA + (ulong)r * P.cols + k))[0])\n"
  "                : half4(0.0h);\n"
  "            ((threadgroup half4 *)sW)[256u + i] = ok\n"
  "                ? half4(((device const float4 *)(WB + (ulong)r * P.cols + k))[0])\n"
  "                : half4(0.0h);\n"
  "        }\n"
  "        for (uint i = tid; i < 256u; i += 128u) {\n"
  "            uint kk = i >> 2, b4 = (i & 3u) * 4u;\n"
  "            uint k = k0 + kk, b = b0 + b4;\n"
  "            ((threadgroup half4 *)sX)[i] = (k < P.cols && (b + 3u) < P.B)\n"
  "                ? ((device const half4 *)(XT + (ulong)k * st + b))[0]\n"
  "                : half4(\n"
  "                    (k < P.cols && b + 0u < P.B) ? XT[(ulong)k * st + b + 0u] : 0.0h,\n"
  "                    (k < P.cols && b + 1u < P.B) ? XT[(ulong)k * st + b + 1u] : 0.0h,\n"
  "                    (k < P.cols && b + 2u < P.B) ? XT[(ulong)k * st + b + 2u] : 0.0h,\n"
  "                    (k < P.cols && b + 3u < P.B) ? XT[(ulong)k * st + b + 3u] : 0.0h);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        #pragma unroll\n"
  "        for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "            simdgroup_half8x8 a0, a1, bm;\n"
  "            simdgroup_load(a0, sW + (rOff + 0u) * 64u + kk, 64);\n"
  "            simdgroup_load(a1, sW + (rOff + 8u) * 64u + kk, 64);\n"
  "            simdgroup_load(bm, sX + kk * 16u + bOff, 16);\n"
  "            simdgroup_multiply_accumulate(acc0, a0, bm, acc0);\n"
  "            simdgroup_multiply_accumulate(acc1, a1, bm, acc1);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    threadgroup float *sO = (threadgroup float *)sW; // 512 floats = 2048 B fits inside sW\n"
  "    simdgroup_store(acc0, sO + (rOff + 0u) * 16u + bOff, 16);\n"
  "    simdgroup_store(acc1, sO + (rOff + 8u) * 16u + bOff, 16);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    for (uint i = tid; i < 256u; i += 128u) {\n"
  "        uint bb = i >> 4, rr = i & 15u;\n"
  "        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {\n"
  "            OA[(ulong)(b0 + bb) * P.rows + (r0 + rr)] = sO[rr * 16u + bb];\n"
  "            OB[(ulong)(b0 + bb) * P.rows + (r0 + rr)] = sO[(16u + rr) * 16u + bb];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 8b. Fused Batched FP32 GEMM for DeltaNet wA + wB reading each W row ONCE across all B tokens!\n"
  "//     Grid = (rows=48, 2, 1), TG = (128, 1, 1). y=0 -> wA/outA, y=1 -> wB/outB.\n"
  "kernel void gemv_f32_ab_fused_xt(\n"
  "    device const float4 *wA   [[buffer(0)]],\n"
  "    device const float4 *wB   [[buffer(1)]],\n"
  "    device const half   *XT   [[buffer(2)]], // [cols, stride]\n"
  "    device float        *outA [[buffer(3)]], // [B, rows]\n"
  "    device float        *outB [[buffer(4)]], // [B, rows]\n"
  "    constant SmallP     &P    [[buffer(5)]],\n"
  "    uint3 gid  [[threadgroup_position_in_grid]],\n"
  "    uint  tid  [[thread_index_in_threadgroup]],\n"
  "    uint  lane [[thread_index_in_simdgroup]],\n"
  "    uint  sg   [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sRed[4][16];\n"
  "    uint r     = gid.x;\n"
  "    uint which = gid.y;\n"
  "    uint b0    = gid.z * 16u;\n"
  "    if (r >= P.rows || b0 >= P.B) return;\n"
  "    uint cols4 = P.cols >> 2;\n"
  "    uint st = P.stride;\n"
  "    uint bn = min(16u, P.B - b0);\n"
  "    device const float4 *wr = ((which == 0u) ? wA : wB) + (ulong)r * cols4;\n"
  "\n"
  "    if (st == 1u) {\n"
  "        float a0 = 0.0f;\n"
  "        for (uint c = tid; c < cols4; c += 128u) {\n"
  "            float4 wv = wr[c];\n"
  "            float4 xv = float4(((device const half4 *)XT)[c]);\n"
  "            a0 += dot(wv, xv);\n"
  "        }\n"
  "        float s = simd_sum(a0);\n"
  "        if (lane == 0u) sRed[sg][0] = s;\n"
  "    } else if (st == 4u) {\n"
  "        float4 a0 = float4(0.0f);\n"
  "        device const half4 *xh = (device const half4 *)XT;\n"
  "        for (uint c = tid; c < cols4; c += 128u) {\n"
  "            float4 wv = wr[c];\n"
  "            uint k0 = c * 4u;\n"
  "            a0 += wv.x * float4(xh[k0]) + wv.y * float4(xh[k0 + 1u]) + wv.z * float4(xh[k0 + 2u]) + wv.w * float4(xh[k0 + 3u]);\n"
  "        }\n"
  "        float s0 = simd_sum(a0.x), s1 = simd_sum(a0.y), s2 = simd_sum(a0.z), s3 = simd_sum(a0.w);\n"
  "        if (lane == 0u) { sRed[sg][0] = s0; sRed[sg][1] = s1; sRed[sg][2] = s2; sRed[sg][3] = s3; }\n"
  "    } else if (st == 8u) {\n"
  "        float4 a0 = float4(0.0f), a1 = float4(0.0f);\n"
  "        device const half4 *xh = (device const half4 *)XT;\n"
  "        for (uint c = tid; c < cols4; c += 128u) {\n"
  "            float4 wv = wr[c];\n"
  "            uint k0 = c * 8u;\n"
  "            a0 += wv.x * float4(xh[k0])      + wv.y * float4(xh[k0 + 2u]) + wv.z * float4(xh[k0 + 4u]) + wv.w * float4(xh[k0 + 6u]);\n"
  "            a1 += wv.x * float4(xh[k0 + 1u]) + wv.y * float4(xh[k0 + 3u]) + wv.z * float4(xh[k0 + 5u]) + wv.w * float4(xh[k0 + 7u]);\n"
  "        }\n"
  "        float4 s0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));\n"
  "        float4 s1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));\n"
  "        if (lane == 0u) {\n"
  "            sRed[sg][0] = s0.x; sRed[sg][1] = s0.y; sRed[sg][2] = s0.z; sRed[sg][3] = s0.w;\n"
  "            sRed[sg][4] = s1.x; sRed[sg][5] = s1.y; sRed[sg][6] = s1.z; sRed[sg][7] = s1.w;\n"
  "        }\n"
  "    } else {\n"
  "        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);\n"
  "        uint st4 = st >> 2;\n"
  "        uint b04 = b0 >> 2;\n"
  "        device const half4 *xh = (device const half4 *)XT;\n"
  "        if (bn > 8u) {\n"
  "            for (uint c = tid; c < cols4; c += 128u) {\n"
  "                float4 wv = wr[c];\n"
  "                ulong k0 = (ulong)(c * 4u) * st4 + b04;\n"
  "                a0 += wv.x * float4(xh[k0])      + wv.y * float4(xh[k0 + st4])      + wv.z * float4(xh[k0 + 2ul * st4])      + wv.w * float4(xh[k0 + 3ul * st4]);\n"
  "                a1 += wv.x * float4(xh[k0 + 1u]) + wv.y * float4(xh[k0 + st4 + 1u]) + wv.z * float4(xh[k0 + 2ul * st4 + 1u]) + wv.w * float4(xh[k0 + 3ul * st4 + 1u]);\n"
  "                a2 += wv.x * float4(xh[k0 + 2u]) + wv.y * float4(xh[k0 + st4 + 2u]) + wv.z * float4(xh[k0 + 2ul * st4 + 2u]) + wv.w * float4(xh[k0 + 3ul * st4 + 2u]);\n"
  "                a3 += wv.x * float4(xh[k0 + 3u]) + wv.y * float4(xh[k0 + st4 + 3u]) + wv.z * float4(xh[k0 + 2ul * st4 + 3u]) + wv.w * float4(xh[k0 + 3ul * st4 + 3u]);\n"
  "            }\n"
  "        } else {\n"
  "            for (uint c = tid; c < cols4; c += 128u) {\n"
  "                float4 wv = wr[c];\n"
  "                ulong k0 = (ulong)(c * 4u) * st4 + b04;\n"
  "                a0 += wv.x * float4(xh[k0])      + wv.y * float4(xh[k0 + st4])      + wv.z * float4(xh[k0 + 2ul * st4])      + wv.w * float4(xh[k0 + 3ul * st4]);\n"
  "                a1 += wv.x * float4(xh[k0 + 1u]) + wv.y * float4(xh[k0 + st4 + 1u]) + wv.z * float4(xh[k0 + 2ul * st4 + 1u]) + wv.w * float4(xh[k0 + 3ul * st4 + 1u]);\n"
  "            }\n"
  "        }\n"
  "        float4 s0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));\n"
  "        float4 s1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));\n"
  "        float4 s2 = float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w));\n"
  "        float4 s3 = float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w));\n"
  "        if (lane == 0u) {\n"
  "            sRed[sg][0]  = s0.x; sRed[sg][1]  = s0.y; sRed[sg][2]  = s0.z; sRed[sg][3]  = s0.w;\n"
  "            sRed[sg][4]  = s1.x; sRed[sg][5]  = s1.y; sRed[sg][6]  = s1.z; sRed[sg][7]  = s1.w;\n"
  "            sRed[sg][8]  = s2.x; sRed[sg][9]  = s2.y; sRed[sg][10] = s2.z; sRed[sg][11] = s2.w;\n"
  "            sRed[sg][12] = s3.x; sRed[sg][13] = s3.y; sRed[sg][14] = s3.z; sRed[sg][15] = s3.w;\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid < bn) {\n"
  "        float tot = (sRed[0][tid] + sRed[1][tid]) + (sRed[2][tid] + sRed[3][tid]);\n"
  "        device float *dst = (which == 0u) ? outA : outB;\n"
  "        dst[(ulong)(b0 + tid) * P.rows + r] = tot;\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// Model-Agnostic Algebraic Experiment Kernels for Metal:\n"
  "//   - Front 3 (ENABLE_HORIZONTAL_FUSION): 0-ULP Bit-Exact Horizontal Super-Matrix\n"
  "//     fusing [wQkv, wZ] (2-way) and [wQ, wK, wV] (3-way) sharing XT input.\n"
  "//   - Front 1 (ENABLE_CROSS_LAYER_COLLAPSE): Dense FP16 & Low-Rank U*V^T\n"
  "//     Calibrated Cross-Layer Collapse kernels (CLW1 format, shared with CUDA).\n"
  "// =========================================================================\n"
  "\n"
  "#if M_ENABLE_HORIZONTAL_FUSION\n"
  "\n"
  "struct HSuper2P {\n"
  "    uint rows0, rows1, cols, B;\n"
  "    uint nSB, tg0, pad0, pad1;\n"
  "};\n"
  "\n"
  "struct HSuper3P {\n"
  "    uint rows0, rows1, rows2, cols;\n"
  "    uint B, nSB, tg0, tg01;\n"
  "};\n"
  "\n"
  "inline void sb512_hsuper_k1_body(\n"
  "    device const uint4 *SB,\n"
  "    constant half      *CB16,\n"
  "    device const half  *X,\n"
  "    device float       *O,\n"
  "    uint rows, uint nSB, uint localTg, uint sg, uint lane\n"
  ") {\n"
  "    uint r = localTg * 4u + sg;\n"
  "    if (r >= rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    device const uint4 *rowSB = SB + (ulong)r * nSB * 17u;\n"
  "    float acc = 0.0f;\n"
  "    for (uint sb = 0u; sb < nSB; sb++) {\n"
  "        device const uint4 *p = rowSB + sb * 17u;\n"
  "        half sc = ((device const half *)p)[grp];\n"
  "        uint2 pk = ((device const uint2 *)(p + 1u))[lane];\n"
  "        device const half4 *xp = (device const half4 *)(X + sb * 512u + lane * 16u);\n"
  "        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];\n"
  "        half h = 0.0h;\n"
  "        h = fma(CB16[(pk.x >>  0u) & 15u], x0.x, h);\n"
  "        h = fma(CB16[(pk.x >>  4u) & 15u], x0.y, h);\n"
  "        h = fma(CB16[(pk.x >>  8u) & 15u], x0.z, h);\n"
  "        h = fma(CB16[(pk.x >> 12u) & 15u], x0.w, h);\n"
  "        h = fma(CB16[(pk.x >> 16u) & 15u], x1.x, h);\n"
  "        h = fma(CB16[(pk.x >> 20u) & 15u], x1.y, h);\n"
  "        h = fma(CB16[(pk.x >> 24u) & 15u], x1.z, h);\n"
  "        h = fma(CB16[(pk.x >> 28u) & 15u], x1.w, h);\n"
  "        h = fma(CB16[(pk.y >>  0u) & 15u], x2.x, h);\n"
  "        h = fma(CB16[(pk.y >>  4u) & 15u], x2.y, h);\n"
  "        h = fma(CB16[(pk.y >>  8u) & 15u], x2.z, h);\n"
  "        h = fma(CB16[(pk.y >> 12u) & 15u], x2.w, h);\n"
  "        h = fma(CB16[(pk.y >> 16u) & 15u], x3.x, h);\n"
  "        h = fma(CB16[(pk.y >> 20u) & 15u], x3.y, h);\n"
  "        h = fma(CB16[(pk.y >> 24u) & 15u], x3.z, h);\n"
  "        h = fma(CB16[(pk.y >> 28u) & 15u], x3.w, h);\n"
  "        acc += float(h) * float(sc);\n"
  "    }\n"
  "    acc = simd_sum(acc);\n"
  "    if (lane == 0u) O[r] = acc;\n"
  "}\n"
  "\n"
  "inline void sb512_hsuper_b4_body(\n"
  "    device const uint4 *SB,\n"
  "    constant half      *CB16,\n"
  "    device const half4 *XT,\n"
  "    device float       *O,\n"
  "    uint rows, uint B, uint nSB, uint localTg, uint sg, uint lane\n"
  ") {\n"
  "    uint r0 = (localTg * 4u + sg) * 4u;\n"
  "    if (r0 >= rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    for (uint sb = 0u; sb < nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u;\n"
  "        device const uint4 *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u;\n"
  "        device const uint4 *p3 = row3 + sb * 17u;\n"
  "        float f0 = float(((device const half *)p0)[grp]);\n"
  "        float f1 = float(((device const half *)p1)[grp]);\n"
  "        float f2 = float(((device const half *)p2)[grp]);\n"
  "        float f3 = float(((device const half *)p3)[grp]);\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];\n"
  "        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];\n"
  "        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + sb * 512u + lane * 16u;\n"
  "        half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv = xp[i];\n"
  "            h0 = fma(CB16[(pk0.x >> (i * 4u)) & 15u], xv, h0);\n"
  "            h1 = fma(CB16[(pk1.x >> (i * 4u)) & 15u], xv, h1);\n"
  "            h2 = fma(CB16[(pk2.x >> (i * 4u)) & 15u], xv, h2);\n"
  "            h3 = fma(CB16[(pk3.x >> (i * 4u)) & 15u], xv, h3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv = xp[i + 8u];\n"
  "            h0 = fma(CB16[(pk0.y >> (i * 4u)) & 15u], xv, h0);\n"
  "            h1 = fma(CB16[(pk1.y >> (i * 4u)) & 15u], xv, h1);\n"
  "            h2 = fma(CB16[(pk2.y >> (i * 4u)) & 15u], xv, h2);\n"
  "            h3 = fma(CB16[(pk3.y >> (i * 4u)) & 15u], xv, h3);\n"
  "        }\n"
  "        a0 += float4(h0) * f0; a1 += float4(h1) * f1;\n"
  "        a2 += float4(h2) * f2; a3 += float4(h3) * f3;\n"
  "    }\n"
  "    float4 s[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < rows) {\n"
  "            if (B > 0u) O[r0 + rr] = s[rr].x;\n"
  "            if (B > 1u) O[rows + r0 + rr] = s[rr].y;\n"
  "            if (B > 2u) O[2u * rows + r0 + rr] = s[rr].z;\n"
  "            if (B > 3u) O[3u * rows + r0 + rr] = s[rr].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "inline void sb512_hsuper_b6_body(\n"
  "    device const uint4 *SB,\n"
  "    constant half      *CB16,\n"
  "    device const half4 *XT,\n"
  "    device float       *O,\n"
  "    uint rows, uint B, uint nSB, uint localTg, uint sg, uint lane\n"
  ") {\n"
  "    uint r0 = (localTg * 4u + sg) * 4u;\n"
  "    if (r0 >= rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    float2 b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n"
  "    for (uint sb = 0u; sb < nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u;\n"
  "        device const uint4 *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u;\n"
  "        device const uint4 *p3 = row3 + sb * 17u;\n"
  "        float f0 = float(((device const half *)p0)[grp]);\n"
  "        float f1 = float(((device const half *)p1)[grp]);\n"
  "        float f2 = float(((device const half *)p2)[grp]);\n"
  "        float f3 = float(((device const half *)p3)[grp]);\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];\n"
  "        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];\n"
  "        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;\n"
  "        half2 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u];\n"
  "            half2 xv1 = xp[i * 2u + 1u].xy;\n"
  "            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.x >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.x >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u];\n"
  "            half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;\n"
  "            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.y >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.y >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        a0 += float4(ha0) * f0; b0 += float2(hb0) * f0;\n"
  "        a1 += float4(ha1) * f1; b1 += float2(hb1) * f1;\n"
  "        a2 += float4(ha2) * f2; b2 += float2(hb2) * f2;\n"
  "        a3 += float4(ha3) * f3; b3 += float2(hb3) * f3;\n"
  "    }\n"
  "    float4 sa[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    float2 sb2[4] = {\n"
  "        float2(simd_sum(b0.x), simd_sum(b0.y)),\n"
  "        float2(simd_sum(b1.x), simd_sum(b1.y)),\n"
  "        float2(simd_sum(b2.x), simd_sum(b2.y)),\n"
  "        float2(simd_sum(b3.x), simd_sum(b3.y))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < rows) {\n"
  "            if (B > 0u) O[r0 + rr] = sa[rr].x;\n"
  "            if (B > 1u) O[rows + r0 + rr] = sa[rr].y;\n"
  "            if (B > 2u) O[2u * rows + r0 + rr] = sa[rr].z;\n"
  "            if (B > 3u) O[3u * rows + r0 + rr] = sa[rr].w;\n"
  "            if (B > 4u) O[4u * rows + r0 + rr] = sb2[rr].x;\n"
  "            if (B > 5u) O[5u * rows + r0 + rr] = sb2[rr].y;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "inline void sb512_hsuper_b8_body(\n"
  "    device const uint4 *SB,\n"
  "    constant half      *CB16,\n"
  "    device const half4 *XT,\n"
  "    device float       *O,\n"
  "    uint rows, uint B, uint nSB, uint localTg, uint sg, uint lane\n"
  ") {\n"
  "    uint r0 = (localTg * 4u + sg) * 4u;\n"
  "    if (r0 >= rows) return;\n"
  "    uint grp = lane >> 2;\n"
  "    ulong rs = (ulong)nSB * 17u;\n"
  "    device const uint4 *row0 = SB + (ulong)r0 * rs;\n"
  "    device const uint4 *row1 = row0 + rs;\n"
  "    device const uint4 *row2 = row1 + rs;\n"
  "    device const uint4 *row3 = row2 + rs;\n"
  "    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
  "    float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;\n"
  "    for (uint sb = 0u; sb < nSB; sb++) {\n"
  "        device const uint4 *p0 = row0 + sb * 17u;\n"
  "        device const uint4 *p1 = row1 + sb * 17u;\n"
  "        device const uint4 *p2 = row2 + sb * 17u;\n"
  "        device const uint4 *p3 = row3 + sb * 17u;\n"
  "        float f0 = float(((device const half *)p0)[grp]);\n"
  "        float f1 = float(((device const half *)p1)[grp]);\n"
  "        float f2 = float(((device const half *)p2)[grp]);\n"
  "        float f3 = float(((device const half *)p3)[grp]);\n"
  "        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];\n"
  "        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];\n"
  "        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];\n"
  "        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];\n"
  "        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;\n"
  "        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;\n"
  "        half4 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];\n"
  "            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.x >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.x >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        #pragma unroll\n"
  "        for (uint i = 0; i < 8u; i++) {\n"
  "            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];\n"
  "            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u];\n"
  "            half w1 = CB16[(pk1.y >> (i * 4u)) & 15u];\n"
  "            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u];\n"
  "            half w3 = CB16[(pk3.y >> (i * 4u)) & 15u];\n"
  "            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);\n"
  "            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);\n"
  "            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);\n"
  "            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);\n"
  "        }\n"
  "        a0 += float4(ha0) * f0; b0 += float4(hb0) * f0;\n"
  "        a1 += float4(ha1) * f1; b1 += float4(hb1) * f1;\n"
  "        a2 += float4(ha2) * f2; b2 += float4(hb2) * f2;\n"
  "        a3 += float4(ha3) * f3; b3 += float4(hb3) * f3;\n"
  "    }\n"
  "    float4 sa[4] = {\n"
  "        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),\n"
  "        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),\n"
  "        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),\n"
  "        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))\n"
  "    };\n"
  "    float4 sb4[4] = {\n"
  "        float4(simd_sum(b0.x), simd_sum(b0.y), simd_sum(b0.z), simd_sum(b0.w)),\n"
  "        float4(simd_sum(b1.x), simd_sum(b1.y), simd_sum(b1.z), simd_sum(b1.w)),\n"
  "        float4(simd_sum(b2.x), simd_sum(b2.y), simd_sum(b2.z), simd_sum(b2.w)),\n"
  "        float4(simd_sum(b3.x), simd_sum(b3.y), simd_sum(b3.z), simd_sum(b3.w))\n"
  "    };\n"
  "    if (lane == 0u) {\n"
  "        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < rows) {\n"
  "            if (B > 0u) O[r0 + rr] = sa[rr].x;\n"
  "            if (B > 1u) O[rows + r0 + rr] = sa[rr].y;\n"
  "            if (B > 2u) O[2u * rows + r0 + rr] = sa[rr].z;\n"
  "            if (B > 3u) O[3u * rows + r0 + rr] = sa[rr].w;\n"
  "            if (B > 4u) O[4u * rows + r0 + rr] = sb4[rr].x;\n"
  "            if (B > 5u) O[5u * rows + r0 + rr] = sb4[rr].y;\n"
  "            if (B > 6u) O[6u * rows + r0 + rr] = sb4[rr].z;\n"
  "            if (B > 7u) O[7u * rows + r0 + rr] = sb4[rr].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper2_k1(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const half  *X   [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0) sb512_hsuper_k1_body(SB0, CB0, X, O0, P.rows0, P.nSB, tg, sg, lane);\n"
  "    else            sb512_hsuper_k1_body(SB1, CB1, X, O1, P.rows1, P.nSB, tg - P.tg0, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper2_b4(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const half4 *XT  [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0) sb512_hsuper_b4_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);\n"
  "    else            sb512_hsuper_b4_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper2_b6(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const half4 *XT  [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0) sb512_hsuper_b6_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);\n"
  "    else            sb512_hsuper_b6_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper2_b8(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const half4 *XT  [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0) sb512_hsuper_b8_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);\n"
  "    else            sb512_hsuper_b8_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper3_k1(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],\n"
  "    device const half  *X   [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0)       sb512_hsuper_k1_body(SB0, CB0, X, O0, P.rows0, P.nSB, tg, sg, lane);\n"
  "    else if (tg < P.tg01) sb512_hsuper_k1_body(SB1, CB1, X, O1, P.rows1, P.nSB, tg - P.tg0, sg, lane);\n"
  "    else                  sb512_hsuper_k1_body(SB2, CB2, X, O2, P.rows2, P.nSB, tg - P.tg01, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper3_b4(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],\n"
  "    device const half4 *XT  [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0)       sb512_hsuper_b4_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);\n"
  "    else if (tg < P.tg01) sb512_hsuper_b4_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);\n"
  "    else                  sb512_hsuper_b4_body(SB2, CB2, XT, O2, P.rows2, P.B, P.nSB, tg - P.tg01, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper3_b6(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],\n"
  "    device const half4 *XT  [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0)       sb512_hsuper_b6_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);\n"
  "    else if (tg < P.tg01) sb512_hsuper_b6_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);\n"
  "    else                  sb512_hsuper_b6_body(SB2, CB2, XT, O2, P.rows2, P.B, P.nSB, tg - P.tg01, sg, lane);\n"
  "}\n"
  "\n"
  "kernel void sb512_hsuper3_b8(\n"
  "    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],\n"
  "    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],\n"
  "    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],\n"
  "    device const half4 *XT  [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],\n"
  "    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (tg < P.tg0)       sb512_hsuper_b8_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);\n"
  "    else if (tg < P.tg01) sb512_hsuper_b8_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);\n"
  "    else                  sb512_hsuper_b8_body(SB2, CB2, XT, O2, P.rows2, P.B, P.nSB, tg - P.tg01, sg, lane);\n"
  "}\n"
  "\n"
  "#endif // M_ENABLE_HORIZONTAL_FUSION\n"
  "\n"
  "#if M_ENABLE_CROSS_LAYER_COLLAPSE\n"
  "\n"
  "struct CollapseP {\n"
  "    uint rows;\n"
  "    uint cols;\n"
  "    uint B;\n"
  "    uint stride;\n"
  "    uint addRes;\n"
  "    uint hasBias;\n"
  "    uint pad0;\n"
  "    uint pad1;\n"
  "};\n"
  "\n"
  "// Dense FP16 GEMM/GEMV for collapsed pair: H_io[b, r] = (addRes ? H_io[b, r] : 0) + Bias[r] + sum_k W[r, k] * XT[k, b]\n"
  "// Reads W once per <=8 tokens. Handles arbitrary B (decode B=1..8 and prefill B>=16).\n"
  "kernel void collapse_f16_xt(\n"
  "    device const half  *W    [[buffer(0)]],\n"
  "    device const half  *XT   [[buffer(1)]],\n"
  "    device const float *Bias [[buffer(2)]],\n"
  "    device float       *Out  [[buffer(3)]],\n"
  "    constant CollapseP &P    [[buffer(4)]],\n"
  "    uint tg   [[threadgroup_position_in_grid]],\n"
  "    uint sg   [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r = tg * 4u + sg;\n"
  "    if (r >= P.rows) return;\n"
  "    device const half *wRow = W + (ulong)r * P.cols;\n"
  "    float bVal = P.hasBias ? Bias[r] : 0.0f;\n"
  "\n"
  "    for (uint b0 = 0u; b0 < P.B; b0 += 8u) {\n"
  "        uint nb = min(8u, P.B - b0);\n"
  "        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };\n"
  "        for (uint k = lane * 4u; k + 3u < P.cols; k += 128u) {\n"
  "            half4 wv = *((device const half4 *)(wRow + k));\n"
  "            float4 wf = float4(wv);\n"
  "            device const half *x0 = XT + (ulong)(k + 0u) * P.stride + b0;\n"
  "            device const half *x1 = XT + (ulong)(k + 1u) * P.stride + b0;\n"
  "            device const half *x2 = XT + (ulong)(k + 2u) * P.stride + b0;\n"
  "            device const half *x3 = XT + (ulong)(k + 3u) * P.stride + b0;\n"
  "            for (uint bb = 0u; bb < nb; bb++) {\n"
  "                acc[bb] += wf.x * float(x0[bb]) + wf.y * float(x1[bb])\n"
  "                         + wf.z * float(x2[bb]) + wf.w * float(x3[bb]);\n"
  "            }\n"
  "        }\n"
  "        for (uint bb = 0u; bb < nb; bb++) {\n"
  "            float tot = simd_sum(acc[bb]);\n"
  "            if (lane == 0u) {\n"
  "                ulong idx = (ulong)(b0 + bb) * P.rows + r;\n"
  "                Out[idx] = (P.addRes ? Out[idx] : 0.0f) + tot + bVal;\n"
  "            }\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// Low-rank stage 1: MidXT[r, b] = half(sum_k Vt[r, k] * XT[k, b])\n"
  "kernel void collapse_lr_stage1(\n"
  "    device const half  *Vt    [[buffer(0)]],\n"
  "    device const half  *XT    [[buffer(1)]],\n"
  "    device half        *MidXT [[buffer(2)]],\n"
  "    constant CollapseP &P     [[buffer(3)]],\n"
  "    uint tg   [[threadgroup_position_in_grid]],\n"
  "    uint sg   [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint r = tg * 4u + sg;\n"
  "    if (r >= P.rows) return;\n"
  "    device const half *wRow = Vt + (ulong)r * P.cols;\n"
  "\n"
  "    for (uint b0 = 0u; b0 < P.B; b0 += 8u) {\n"
  "        uint nb = min(8u, P.B - b0);\n"
  "        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };\n"
  "        for (uint k = lane * 4u; k + 3u < P.cols; k += 128u) {\n"
  "            half4 wv = *((device const half4 *)(wRow + k));\n"
  "            float4 wf = float4(wv);\n"
  "            device const half *x0 = XT + (ulong)(k + 0u) * P.stride + b0;\n"
  "            device const half *x1 = XT + (ulong)(k + 1u) * P.stride + b0;\n"
  "            device const half *x2 = XT + (ulong)(k + 2u) * P.stride + b0;\n"
  "            device const half *x3 = XT + (ulong)(k + 3u) * P.stride + b0;\n"
  "            for (uint bb = 0u; bb < nb; bb++) {\n"
  "                acc[bb] += wf.x * float(x0[bb]) + wf.y * float(x1[bb])\n"
  "                         + wf.z * float(x2[bb]) + wf.w * float(x3[bb]);\n"
  "            }\n"
  "        }\n"
  "        for (uint bb = 0u; bb < nb; bb++) {\n"
  "            float tot = simd_sum(acc[bb]);\n"
  "            if (lane == 0u) {\n"
  "                MidXT[(ulong)r * P.stride + (b0 + bb)] = half(tot);\n"
  "            }\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "#endif // M_ENABLE_CROSS_LAYER_COLLAPSE\n"
  "\n"
  "// =========================================================================\n"
  "// 9. FUSED BATCH & TREE DELTANET (3 dispatches total per layer regardless of B=1..8!)\n"
  "// =========================================================================\n"
  "struct TreeMeta {\n"
  "    uint B;\n"
  "    uint activeSlot;\n"
  "    uint stride;\n"
  "    uint useM4;\n"
  "    uint mActiveSlot;\n"
  "    uint mScratchSlot;\n"
  "    uint mSaveNode0;\n"
  "    uint mSaveLast;\n"
  "    uint isPrefill;    // 1 = linear causal prefill (B up to 512, save final conv to workSlot[0], skip replay)\n"
  "    uint mSaveTargetPlus1;\n"
  "    uint pad1;\n"
  "    uint pad2;\n"
  "    int  parent[8];    // parent[0] = -1, parent[b] in [0..b-1]\n"
  "    uint workSlot[8];  // ring slot for conv per node b\n"
  "};\n"
  "struct CommitMeta {\n"
  "    uint mActiveSlot;\n"
  "    uint mScratchSlot;\n"
  "    uint pathLen;\n"
  "    uint useM4;\n"
  "    uint path[8];\n"
  "};\n"
  "\n"
  "// 9a. Fused Conv1d + SiLU across ALL B tree nodes in 1 dispatch!\n"
  "kernel void deltanet_conv_tree(\n"
  "    device const float *qkvRaw [[buffer(0)]],   // [B, 10240]\n"
  "    device const float *convW [[buffer(1)]],    // [10240, 4]\n"
  "    device float       *convSlots [[buffer(2)]],// [RING_SLOTS, 10240, 4]\n"
  "    device float       *mixed [[buffer(3)]],    // [B, 10240]\n"
  "    constant TreeMeta  &T [[buffer(4)]],\n"
  "    uint ch [[thread_position_in_grid]]\n"
  ") {\n"
  "    if (ch >= M_DELTA_QKV) return;\n"
  "    uint base = ch * 4u;\n"
  "    ulong slotF = M_DELTA_QKV * 4u;\n"
  "    float w0 = convW[base], w1 = convW[base + 1u], w2 = convW[base + 2u], w3 = convW[base + 3u];\n"
  "    device float *pAct = convSlots + (ulong)T.activeSlot * slotF + base;\n"
  "    float h0 = pAct[0], h1 = pAct[1], h2 = pAct[2], h3 = pAct[3];\n"
  "\n"
  "    if (T.isPrefill != 0u) {\n"
  "        for (uint b = 0u; b < T.B; b++) {\n"
  "            float n0 = h1, n1 = h2, n2 = h3, n3 = qkvRaw[(ulong)b * M_DELTA_QKV + ch];\n"
  "            mixed[(ulong)b * M_DELTA_QKV + ch] = fast_silu(w0 * n0 + w1 * n1 + w2 * n2 + w3 * n3, T.useM4);\n"
  "            h0 = n0; h1 = n1; h2 = n2; h3 = n3;\n"
  "        }\n"
  "        device float *dst = convSlots + (ulong)T.workSlot[0] * slotF + base;\n"
  "        dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;\n"
  "        return;\n"
  "    }\n"
  "    for (uint b = 0u; b < T.B; b++) {\n"
  "        if (b > 0u && T.parent[b] != int(b - 1u)) {\n"
  "            uint ps = T.workSlot[T.parent[b]];\n"
  "            device float *pp = convSlots + (ulong)ps * slotF + base;\n"
  "            h0 = pp[0]; h1 = pp[1]; h2 = pp[2]; h3 = pp[3];\n"
  "        }\n"
  "        float n0 = h1, n1 = h2, n2 = h3, n3 = qkvRaw[(ulong)b * M_DELTA_QKV + ch];\n"
  "        device float *dst = convSlots + (ulong)T.workSlot[b] * slotF + base;\n"
  "        dst[0] = n0; dst[1] = n1; dst[2] = n2; dst[3] = n3;\n"
  "        mixed[(ulong)b * M_DELTA_QKV + ch] = fast_silu(w0 * n0 + w1 * n1 + w2 * n2 + w3 * n3, T.useM4);\n"
  "        h0 = n0; h1 = n1; h2 = n2; h3 = n3;\n"
  "    }\n"
  "}\n"
  "\n"
  "// 9b. Batched Q/K L2 Norm for ALL B nodes in 1 dispatch (grid = (16, B, 1), tg = 32)!\n"
  "kernel void deltanet_qk_l2norm_batch(\n"
  "    device const float *mixed [[buffer(0)]],   // [B, 10240]\n"
  "    device float       *qNormed [[buffer(1)]], // [B, 2048]\n"
  "    device float       *kNormed [[buffer(2)]], // [B, 2048]\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = kh (0..15), y = b\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    uint kh = gid.x, b = gid.y;\n"
  "    device const float *mb = mixed + (ulong)b * M_DELTA_QKV;\n"
  "    device float *qb = qNormed + (ulong)b * M_DELTA_KS;\n"
  "    device float *kb = kNormed + (ulong)b * M_DELTA_KS;\n"
  "    uint qBase = kh * 128u;\n"
  "    uint kBase = M_DELTA_KS + qBase;\n"
  "    float qss = 0.0f, kss = 0.0f;\n"
  "    for (uint d = lane; d < 128u; d += 32u) {\n"
  "        float qv = mb[qBase + d], kv = mb[kBase + d];\n"
  "        qss += qv * qv; kss += kv * kv;\n"
  "    }\n"
  "    qss = simd_sum(qss); kss = simd_sum(kss);\n"
  "    float qInv = rsqrt(128.0f) * rsqrt(qss + M_L2_EPS);\n"
  "    float kInv = rsqrt(kss + M_L2_EPS);\n"
  "    for (uint d = lane; d < 128u; d += 32u) {\n"
  "        qb[qBase + d] = mb[qBase + d] * qInv;\n"
  "        kb[qBase + d] = mb[kBase + d] * kInv;\n"
  "    }\n"
  "}\n"
  "\n"
  "// 9c. FUSED REGISTER-RESIDENT TREE DELTANET RECURRENCE!\n"
  "//     48 threadgroups x 512 threads (128 cols x 4 row-quarters = 32 floats/thread in registers!)\n"
  "//     Reads M[activeSlot] ONCE from DRAM! Zero DRAM read-back between passes!\n"
  "//     Writes M[workSlot[b]] ONCE per node b! Reloads ONLY on tree branch split (at most 1x)!\n"
  "//     Writes output directly to XT[6144, stride]!\n"
  "kernel void deltanet_recurrence_tree(\n"
  "    device const float *qNormed [[buffer(0)]],  // [B, 2048]\n"
  "    device const float *kNormed [[buffer(1)]],  // [B, 2048]\n"
  "    device const float *mixed [[buffer(2)]],    // [B, 10240]\n"
  "    device const float *zAll [[buffer(3)]],     // [B, 6144]\n"
  "    device const float *aAll [[buffer(4)]],     // [B, 48]\n"
  "    device const float *bAll [[buffer(5)]],     // [B, 48]\n"
  "    device const float *aLog [[buffer(6)]],     // [48]\n"
  "    device const float *dtBias [[buffer(7)]],   // [48]\n"
  "    device const float *headNorm [[buffer(8)]], // [128]\n"
  "    device float       *MSlots [[buffer(9)]],   // [2, 48, 128, 128] (ONLY 2 SLOTS = 302 MB total!)\n"
  "    device half        *outXT [[buffer(10)]],   // XT[6144, stride]\n"
  "    constant TreeMeta  &T [[buffer(11)]],\n"
  "    device float       *repK [[buffer(12)]],    // [8, 2048]\n"
  "    device float       *repV [[buffer(13)]],    // [8, 6144]\n"
  "    device float       *repA [[buffer(14)]],    // [8, 48]\n"
  "    device float       *repB [[buffer(15)]],    // [8, 48]\n"
  "    uint hd [[threadgroup_position_in_grid]],   // 0..47\n"
  "    uint tid [[thread_index_in_threadgroup]],   // 0..511\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sK[128], sQ[128];\n"
  "    threadgroup float sRedR[4][128], sRedC[4][128]; // 2+2 KB (zero reuse race!)\n"
  "    threadgroup float sCss[4];\n"
  "\n"
  "    uint c = tid & 127u;      // column 0..127\n"
  "    uint q = tid >> 7;        // quarter 0..3 -> rows [q*32 .. q*32+31]\n"
  "    uint r0 = q * 32u;\n"
  "    uint kh = hd / M_DELTA_V_PER_K;\n"
  "    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;\n"
  "    ulong hdOff  = (ulong)hd * 16384ul;\n"
  "\n"
  "    float aLogV = precise::exp(aLog[hd]);\n"
  "    float dtB   = dtBias[hd];\n"
  "    float hnC   = headNorm[c];\n"
  "\n"
  "    // Load M[mActiveSlot] ONCE into 32 registers!\n"
  "    float mReg[32];\n"
  "    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 32u; i++) mReg[i] = mSrc[(r0 + i) * 128u + c];\n"
  "    device float *mScr = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;\n"
  "\n"
  "    for (uint b = 0u; b < T.B; b++) {\n"
  "        if (T.isPrefill == 0u && b > 0u && T.parent[b] != int(b - 1u)) {\n"
  "            // Tree branch split (parent == 0): reload M[node 0] from mScratchSlot!\n"
  "            #pragma unroll\n"
  "            for (uint i = 0u; i < 32u; i++) mReg[i] = mScr[(r0 + i) * 128u + c];\n"
  "        }\n"
  "        float aV = aAll[b * M_DELTA_VH + hd];\n"
  "        float bV = bAll[b * M_DELTA_VH + hd];\n"
  "        float v_c = mixed[(ulong)b * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];\n"
  "        if (q == 0u) {\n"
  "            float kv = kNormed[(ulong)b * M_DELTA_KS + kh * 128u + c];\n"
  "            sK[c] = kv;\n"
  "            sQ[c] = qNormed[(ulong)b * M_DELTA_KS + kh * 128u + c];\n"
  "            if (T.isPrefill == 0u && T.B > 1u) {\n"
  "                repV[(ulong)b * M_DELTA_VS + hd * 128u + c] = v_c;\n"
  "                if (hd == kh * M_DELTA_V_PER_K) repK[(ulong)b * M_DELTA_KS + kh * 128u + c] = kv;\n"
  "                if (c == 0u) { repA[b * M_DELTA_VH + hd] = aV; repB[b * M_DELTA_VH + hd] = bV; }\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float decay = deltanet_decay(aLogV, aV + dtB);\n"
  "        float beta  = precise_sigmoid(bV);\n"
  "\n"
  "        // Pass 1 in registers: decay + read_q\n"
  "        float read_q = 0.0f;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 32u; i++) {\n"
  "            float u = mReg[i] * decay;\n"
  "            mReg[i] = u;\n"
  "            read_q += u * sK[r0 + i];\n"
  "        }\n"
  "        sRedR[q][c] = read_q;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float read_c = (sRedR[0][c] + sRedR[1][c]) + (sRedR[2][c] + sRedR[3][c]);\n"
  "        float corr_c = (v_c - read_c) * beta;\n"
  "\n"
  "        // Pass 2 in registers! Write to DRAM ONLY ONCE per step (saveNode0 or saveLast)!\n"
  "        bool doWrite = (b == 0u && T.mSaveNode0 != 0u) || (b == T.B - 1u && T.mSaveLast != 0u);\n"
  "        float ctx_q = 0.0f;\n"
  "        if (doWrite) {\n"
  "            #pragma unroll\n"
  "            for (uint i = 0u; i < 32u; i++) {\n"
  "                float u = mReg[i] + sK[r0 + i] * corr_c;\n"
  "                mReg[i] = u;\n"
  "                mScr[(r0 + i) * 128u + c] = u;\n"
  "                ctx_q += u * sQ[r0 + i];\n"
  "            }\n"
  "        } else {\n"
  "            #pragma unroll\n"
  "            for (uint i = 0u; i < 32u; i++) {\n"
  "                float u = mReg[i] + sK[r0 + i] * corr_c;\n"
  "                mReg[i] = u;\n"
  "                ctx_q += u * sQ[r0 + i];\n"
  "            }\n"
  "        }\n"
  "        sRedC[q][c] = ctx_q;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float ctx_c = 0.0f;\n"
  "        if (q == 0u) {\n"
  "            ctx_c = (sRedC[0][c] + sRedC[1][c]) + (sRedC[2][c] + sRedC[3][c]);\n"
  "            float ss = simd_sum(ctx_c * ctx_c);\n"
  "            if (lane == 0u) sCss[sg] = ss;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        if (q == 0u) {\n"
  "            float tot = (sCss[0] + sCss[1]) + (sCss[2] + sCss[3]);\n"
  "            float cInv = rsqrt(tot / 128.0f + M_L2_EPS);\n"
  "            float zVal = zAll[(ulong)b * M_DELTA_VS + hd * 128u + c];\n"
  "            outXT[(ulong)(hd * 128u + c) * T.stride + b] = half(ctx_c * cInv * hnC * fast_silu(zVal, T.useM4));\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "}\n"
  "\n"
  "// 9c2. ZERO-BARRIER ZERO-SHMEM SIMD-ROW-PARALLEL DELTANET PREFILL (8 cols/SG, 192 TGs/layer)!\n"
  "//      Grid: (48 heads, 4 colBlocks of 32, 1), 128 threads (4 SGs), 0 B shmem, 0 barriers!\n"
  "//      Each SG owns 8 state columns (128x8 = 32 floats/lane as float4 m[8] in registers).\n"
  "//      Computes decay/beta 32 tokens at a time via simd_broadcast, writes oRaw[B, 6144] to dead bQkv!\n"
  "//      Dispatched ONLY for linear causal prefill with B >= 16; decode B <= 8 keeps deltanet_recurrence_tree untouched!\n"
  "kernel void deltanet_prefill_chunk(\n"
  "    device const float *qNormed [[buffer(0)]],  // [B, 2048]\n"
  "    device const float *kNormed [[buffer(1)]],  // [B, 2048]\n"
  "    device const float *mixed [[buffer(2)]],    // [B, 10240]\n"
  "    device const float *aAll [[buffer(3)]],     // [B, 48]\n"
  "    device const float *bAll [[buffer(4)]],     // [B, 48]\n"
  "    device const float *aLog [[buffer(5)]],     // [48]\n"
  "    device const float *dtBias [[buffer(6)]],   // [48]\n"
  "    device float       *MSlots [[buffer(7)]],   // [2, 48, 128, 128]\n"
  "    device float       *oRaw [[buffer(8)]],     // [B, 6144] (reuses dead bQkv!)\n"
  "    constant TreeMeta  &T [[buffer(9)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = hd (0..47), y = colBlock (0..3)\n"
  "    uint sg [[simdgroup_index_in_threadgroup]], // 0..3\n"
  "    uint lane [[thread_index_in_simdgroup]]     // 0..31 -> rows [lane*4 .. lane*4+3]\n"
  ") {\n"
  "    uint hd = gid.x;\n"
  "    uint col0 = gid.y * 32u + sg * 8u;\n"
  "    uint kh = hd / M_DELTA_V_PER_K;\n"
  "    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;\n"
  "    ulong hdOff  = (ulong)hd * 16384ul;\n"
  "\n"
  "    float aLogV = precise::exp(aLog[hd]);\n"
  "    float dtB   = dtBias[hd];\n"
  "\n"
  "    // Load 128 x 8 state slice ONCE into registers (float4 m[8] per lane)\n"
  "    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;\n"
  "    uint r0 = lane * 4u;\n"
  "    float4 m[8];\n"
  "    #pragma unroll\n"
  "    for (uint j = 0u; j < 8u; j++) {\n"
  "        m[j] = float4(\n"
  "            mSrc[(r0 + 0u) * 128u + col0 + j],\n"
  "            mSrc[(r0 + 1u) * 128u + col0 + j],\n"
  "            mSrc[(r0 + 2u) * 128u + col0 + j],\n"
  "            mSrc[(r0 + 3u) * 128u + col0 + j]\n"
  "        );\n"
  "    }\n"
  "\n"
  "    for (uint b0 = 0u; b0 < T.B; b0 += 32u) {\n"
  "        uint blk = min(32u, T.B - b0);\n"
  "        float myD = (lane < blk)\n"
  "            ? deltanet_decay(aLogV, aAll[(b0 + lane) * M_DELTA_VH + hd] + dtB)\n"
  "            : 1.0f;\n"
  "        float myB = (lane < blk)\n"
  "            ? precise_sigmoid(bAll[(b0 + lane) * M_DELTA_VH + hd])\n"
  "            : 0.0f;\n"
  "\n"
  "        for (uint step = 0u; step < blk; step++) {\n"
  "            uint b = b0 + step;\n"
  "            float decay = simd_broadcast(myD, step);\n"
  "            float beta  = simd_broadcast(myB, step);\n"
  "            float4 kv = ((device const float4 *)(kNormed + (ulong)b * M_DELTA_KS + kh * 128u))[lane];\n"
  "            float4 qv = ((device const float4 *)(qNormed + (ulong)b * M_DELTA_KS + kh * 128u))[lane];\n"
  "            device const float4 *vp = (device const float4 *)(mixed + (ulong)b * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + col0);\n"
  "            float4 va = vp[0], vb = vp[1];\n"
  "\n"
  "            #pragma unroll\n"
  "            for (uint j = 0u; j < 8u; j++) m[j] *= decay;\n"
  "\n"
  "            float ra0 = simd_sum(dot(m[0], kv)), ra1 = simd_sum(dot(m[1], kv));\n"
  "            float ra2 = simd_sum(dot(m[2], kv)), ra3 = simd_sum(dot(m[3], kv));\n"
  "            float rb0 = simd_sum(dot(m[4], kv)), rb1 = simd_sum(dot(m[5], kv));\n"
  "            float rb2 = simd_sum(dot(m[6], kv)), rb3 = simd_sum(dot(m[7], kv));\n"
  "\n"
  "            float4 ca = (va - float4(ra0, ra1, ra2, ra3)) * beta;\n"
  "            float4 cb = (vb - float4(rb0, rb1, rb2, rb3)) * beta;\n"
  "\n"
  "            m[0] = fma(kv, ca.x, m[0]); m[1] = fma(kv, ca.y, m[1]);\n"
  "            m[2] = fma(kv, ca.z, m[2]); m[3] = fma(kv, ca.w, m[3]);\n"
  "            m[4] = fma(kv, cb.x, m[4]); m[5] = fma(kv, cb.y, m[5]);\n"
  "            m[6] = fma(kv, cb.z, m[6]); m[7] = fma(kv, cb.w, m[7]);\n"
  "\n"
  "            float oa0 = simd_sum(dot(m[0], qv)), oa1 = simd_sum(dot(m[1], qv));\n"
  "            float oa2 = simd_sum(dot(m[2], qv)), oa3 = simd_sum(dot(m[3], qv));\n"
  "            float ob0 = simd_sum(dot(m[4], qv)), ob1 = simd_sum(dot(m[5], qv));\n"
  "            float ob2 = simd_sum(dot(m[6], qv)), ob3 = simd_sum(dot(m[7], qv));\n"
  "\n"
  "            if (lane == 0u) {\n"
  "                device float4 *op = (device float4 *)(oRaw + (ulong)b * M_DELTA_VS + hd * 128u + col0);\n"
  "                op[0] = float4(oa0, oa1, oa2, oa3);\n"
  "                op[1] = float4(ob0, ob1, ob2, ob3);\n"
  "            }\n"
  "        }\n"
  "    }\n"
  "\n"
  "    if (T.mSaveLast != 0u) {\n"
  "        device float *mDst = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 8u; j++) {\n"
  "            mDst[(r0 + 0u) * 128u + col0 + j] = m[j].x;\n"
  "            mDst[(r0 + 1u) * 128u + col0 + j] = m[j].y;\n"
  "            mDst[(r0 + 2u) * 128u + col0 + j] = m[j].z;\n"
  "            mDst[(r0 + 3u) * 128u + col0 + j] = m[j].w;\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 9c3. Tiled coalesced per-head RMSNorm + SiLU-gate epilogue for DeltaNet prefill!\n"
  "//      Grid: (48 heads, ceil(B/32), 1), tg = 128 (4 SGs), stages [128][33] half tile for 64B coalesced outXT writes!\n"
  "kernel void deltanet_chunk_norm_gate(\n"
  "    device const float *oRaw [[buffer(0)]],     // [B, 6144]\n"
  "    device const float *zAll [[buffer(1)]],     // [B, 6144]\n"
  "    device const float *headNorm [[buffer(2)]], // [128]\n"
  "    device half        *outXT [[buffer(3)]],    // XT[6144, stride]\n"
  "    constant TreeMeta  &T [[buffer(4)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = hd (0..47), y = bBlock (0..ceil(B/32)-1)\n"
  "    uint sg [[simdgroup_index_in_threadgroup]], // 0..3\n"
  "    uint lane [[thread_index_in_simdgroup]]     // 0..31\n"
  ") {\n"
  "    threadgroup half sTile[128][33];\n"
  "    uint hd = gid.x;\n"
  "    uint b0 = gid.y * 32u;\n"
  "    uint blk = min(32u, T.B - b0);\n"
  "    float4 hn = ((device const float4 *)headNorm)[lane];\n"
  "    uint c0 = lane * 4u;\n"
  "\n"
  "    for (uint m = sg; m < blk; m += 4u) {\n"
  "        ulong off = (ulong)(b0 + m) * M_DELTA_VS + hd * 128u;\n"
  "        float4 ov = ((device const float4 *)(oRaw + off))[lane];\n"
  "        float4 zv = ((device const float4 *)(zAll + off))[lane];\n"
  "        float ss = simd_sum(dot(ov, ov));\n"
  "        float cInv = rsqrt(ss / 128.0f + M_L2_EPS);\n"
  "        sTile[c0 + 0u][m] = half(ov.x * cInv * hn.x * fast_silu(zv.x, T.useM4));\n"
  "        sTile[c0 + 1u][m] = half(ov.y * cInv * hn.y * fast_silu(zv.y, T.useM4));\n"
  "        sTile[c0 + 2u][m] = half(ov.z * cInv * hn.z * fast_silu(zv.z, T.useM4));\n"
  "        sTile[c0 + 3u][m] = half(ov.w * cInv * hn.w * fast_silu(zv.w, T.useM4));\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    if (lane < blk) {\n"
  "        uint st = T.stride;\n"
  "        uint rowBase = hd * 128u;\n"
  "        for (uint c = sg; c < 128u; c += 4u) {\n"
  "            outXT[(ulong)(rowBase + c) * st + (b0 + lane)] = sTile[c][lane];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 9d. Tiny register-resident DeltaNet M commit replay (ONLY on partial accept or tree accept > 1!)\n"
  "kernel void deltanet_commit_path(\n"
  "    device const float *repK [[buffer(0)]],     // [8, 2048]\n"
  "    device const float *repV [[buffer(1)]],     // [8, 6144]\n"
  "    device const float *repA [[buffer(2)]],     // [8, 48]\n"
  "    device const float *repB [[buffer(3)]],     // [8, 48]\n"
  "    device const float *aLog [[buffer(4)]],     // [48]\n"
  "    device const float *dtBias [[buffer(5)]],   // [48]\n"
  "    device float       *MSlots [[buffer(6)]],   // [2, 48, 128, 128]\n"
  "    constant CommitMeta &C [[buffer(7)]],\n"
  "    uint hd [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sK[128];\n"
  "    threadgroup float sRed[4][128];\n"
  "    uint c = tid & 127u;\n"
  "    uint q = tid >> 7;\n"
  "    uint r0 = q * 32u;\n"
  "    uint kh = hd / M_DELTA_V_PER_K;\n"
  "    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;\n"
  "    ulong hdOff  = (ulong)hd * 16384ul;\n"
  "\n"
  "    float aLogV = precise::exp(aLog[hd]);\n"
  "    float dtB   = dtBias[hd];\n"
  "\n"
  "    float mReg[32];\n"
  "    device const float *mSrc = MSlots + (ulong)C.mActiveSlot * mSlotF + hdOff;\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 32u; i++) mReg[i] = mSrc[(r0 + i) * 128u + c];\n"
  "\n"
  "    for (uint pi = 0u; pi < C.pathLen; pi++) {\n"
  "        uint b = C.path[pi];\n"
  "        if (q == 0u) sK[c] = repK[(ulong)b * M_DELTA_KS + kh * 128u + c];\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float decay = deltanet_decay(aLogV, repA[b * M_DELTA_VH + hd] + dtB);\n"
  "        float beta  = precise_sigmoid(repB[b * M_DELTA_VH + hd]);\n"
  "\n"
  "        float read_q = 0.0f;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 32u; i++) {\n"
  "            float u = mReg[i] * decay;\n"
  "            mReg[i] = u;\n"
  "            read_q += u * sK[r0 + i];\n"
  "        }\n"
  "        sRed[q][c] = read_q;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float read_c = (sRed[0][c] + sRed[1][c]) + (sRed[2][c] + sRed[3][c]);\n"
  "        float corr_c = (repV[(ulong)b * M_DELTA_VS + hd * 128u + c] - read_c) * beta;\n"
  "        #pragma unroll\n"
  "        for (uint i = 0u; i < 32u; i++) mReg[i] += sK[r0 + i] * corr_c;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "    device float *mDst = MSlots + (ulong)C.mScratchSlot * mSlotF + hdOff;\n"
  "    #pragma unroll\n"
  "    for (uint i = 0u; i < 32u; i++) mDst[(r0 + i) * 128u + c] = mReg[i];\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 9e. CHUNKWISE / WY (UT) DELTANET RECURRENCE (B <= 8: Linear + Arbitrary Trees!)\n"
  "//     Exact algebraic equivalence to deltanet_recurrence_tree:\n"
  "//       - Direct DP computes G_root[i] and G_rel[i,j] (exact product of d_u along tree path,\n"
  "//         zero log/exp/div, zero underflow NaN even when d_t == 0!).\n"
  "//       - Hardware FP32 MMA (simdgroup_float8x8) computes KK^T, QK^T, R_K = K*M_init,\n"
  "//         R_Q = Q*M_init, C = T*Y, ctx = diag(G_root)*R_Q + P*C, and M_target update!\n"
  "//       - Reads M[mActiveSlot] ONCE into registers and writes M[mScratchSlot] ONCE!\n"
  "//       - ZERO reload of M[node 0] on tree6/tree8 branch splits!\n"
  "// =========================================================================\n"
  "kernel void deltanet_chunkwise_wy_b8(\n"
  "    device const float *qNormed  [[buffer(0)]],  // [B, 2048]\n"
  "    device const float *kNormed  [[buffer(1)]],  // [B, 2048]\n"
  "    device const float *mixed    [[buffer(2)]],  // [B, 10240]\n"
  "    device const float *zAll     [[buffer(3)]],  // [B, 6144]\n"
  "    device const float *aAll     [[buffer(4)]],  // [B, 48]\n"
  "    device const float *bAll     [[buffer(5)]],  // [B, 48]\n"
  "    device const float *aLog     [[buffer(6)]],  // [48]\n"
  "    device const float *dtBias   [[buffer(7)]],  // [48]\n"
  "    device const float *headNorm [[buffer(8)]],  // [128]\n"
  "    device float       *MSlots   [[buffer(9)]],  // [2, 48, 128, 128]\n"
  "    device half        *outXT    [[buffer(10)]], // XT[6144, stride]\n"
  "    constant TreeMeta  &T        [[buffer(11)]],\n"
  "    device float       *repK     [[buffer(12)]], // [8, 2048]\n"
  "    device float       *repV     [[buffer(13)]], // [8, 6144]\n"
  "    device float       *repA     [[buffer(14)]], // [8, 48]\n"
  "    device float       *repB     [[buffer(15)]], // [8, 48]\n"
  "    uint hd   [[threadgroup_position_in_grid]],  // 0..47\n"
  "    uint tid  [[thread_index_in_threadgroup]],   // 0..511\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg   [[simdgroup_index_in_threadgroup]] // 0..15\n"
  ") {\n"
  "    threadgroup float sK[8 * 128];\n"
  "    threadgroup float sQ[8 * 128];\n"
  "    threadgroup float sKup[128 * 8];\n"
  "    threadgroup float sScratch[16 * 64];\n"
  "    threadgroup float sA[64], sT[64], sP[64], sGrel[64];\n"
  "    threadgroup float sDiagGroot[64], sDiagTarget[64];\n"
  "    threadgroup float sDecay[8], sBeta[8], sGroot[8];\n"
  "    threadgroup float sCss[8][16];\n"
  "\n"
  "    uint B  = T.B;\n"
  "    uint kh = hd / M_DELTA_V_PER_K;\n"
  "    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;\n"
  "    ulong hdOff  = (ulong)hd * 16384ul;\n"
  "    float aLogV = aLog[hd]; // AOT 0-ULP precomputed exp(aLog)\n"
  "    float dtB   = dtBias[hd];\n"
  "\n"
  "    for (uint idx = tid; idx < 1024u; idx += 512u) {\n"
  "        uint b = idx >> 7;\n"
  "        uint r = idx & 127u;\n"
  "        if (b < B) {\n"
  "            float kv = kNormed[(ulong)b * M_DELTA_KS + kh * 128u + r];\n"
  "            float qv = qNormed[(ulong)b * M_DELTA_KS + kh * 128u + r];\n"
  "            sK[idx] = kv;\n"
  "            sQ[idx] = qv;\n"
  "            if (T.isPrefill == 0u && B > 1u) {\n"
  "                repV[(ulong)b * M_DELTA_VS + hd * 128u + r] = mixed[(ulong)b * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + r];\n"
  "                if (hd == kh * M_DELTA_V_PER_K) repK[(ulong)b * M_DELTA_KS + kh * 128u + r] = kv;\n"
  "            }\n"
  "        } else {\n"
  "            sK[idx] = 0.0f; sQ[idx] = 0.0f;\n"
  "        }\n"
  "    }\n"
  "    if (tid < 64u) {\n"
  "        sGrel[tid] = 0.0f; sDiagGroot[tid] = 0.0f; sDiagTarget[tid] = 0.0f;\n"
  "    }\n"
  "    if (tid < 8u) {\n"
  "        if (tid < B) {\n"
  "            float aV = aAll[tid * M_DELTA_VH + hd];\n"
  "            float bV = bAll[tid * M_DELTA_VH + hd];\n"
  "            sDecay[tid] = deltanet_decay(aLogV, aV + dtB);\n"
  "            sBeta[tid]  = precise_sigmoid(bV);\n"
  "            if (T.isPrefill == 0u && B > 1u) { repA[tid * M_DELTA_VH + hd] = aV; repB[tid * M_DELTA_VH + hd] = bV; }\n"
  "        } else {\n"
  "            sDecay[tid] = 0.0f; sBeta[tid] = 0.0f; sGroot[tid] = 0.0f;\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Parallel setup: sg 0 -> KK^T (MMA), sg 1 -> QK^T (MMA), sg 2 -> tree G_root/G_rel DP\n"
  "    if (sg == 0u) {\n"
  "        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        #pragma unroll\n"
  "        for (uint rr = 0u; rr < 16u; rr++) {\n"
  "            simdgroup_float8x8 aT, bT;\n"
  "            simdgroup_load(aT, sK + rr * 8u, 128u);\n"
  "            simdgroup_load(bT, sK + rr * 8u, 128u, ulong2(0, 0), true);\n"
  "            simdgroup_multiply_accumulate(acc, aT, bT, acc);\n"
  "        }\n"
  "        simdgroup_store(acc, sA, 8u);\n"
  "    } else if (sg == 1u) {\n"
  "        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        #pragma unroll\n"
  "        for (uint rr = 0u; rr < 16u; rr++) {\n"
  "            simdgroup_float8x8 aT, bT;\n"
  "            simdgroup_load(aT, sQ + rr * 8u, 128u);\n"
  "            simdgroup_load(bT, sK + rr * 8u, 128u, ulong2(0, 0), true);\n"
  "            simdgroup_multiply_accumulate(acc, aT, bT, acc);\n"
  "        }\n"
  "        simdgroup_store(acc, sP, 8u);\n"
  "    } else if (sg == 2u && lane == 0u) {\n"
  "        for (uint i = 0u; i < B; i++) {\n"
  "            int p = (i == 0u) ? -1 : ((T.isPrefill != 0u) ? int(i - 1u) : T.parent[i]);\n"
  "            sGrel[i * 8u + i] = 1.0f;\n"
  "            if (p < 0) sGroot[i] = sDecay[i];\n"
  "            else {\n"
  "                float di = sDecay[i];\n"
  "                sGroot[i] = di * sGroot[p];\n"
  "                for (uint j = 0u; j < i; j++) sGrel[i * 8u + j] = di * sGrel[(uint)p * 8u + j];\n"
  "            }\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    if (tid < 64u) {\n"
  "        uint i = tid >> 3, j = tid & 7u;\n"
  "        float gr = (i < B && j <= i) ? sGrel[tid] : 0.0f;\n"
  "        sP[tid] = gr * sP[tid];\n"
  "        sA[tid] = (j < i) ? (sBeta[i] * gr * sA[tid]) : 0.0f;\n"
  "    }\n"
  "    uint target = (T.mSaveTargetPlus1 > 0u && T.mSaveTargetPlus1 <= B) ? (T.mSaveTargetPlus1 - 1u) : ((T.mSaveNode0 != 0u) ? 0u : (B - 1u));\n"
  "    for (uint idx = tid; idx < 1024u; idx += 512u) {\n"
  "        uint r = idx >> 3, j = idx & 7u;\n"
  "        float gr = (j <= target) ? sGrel[target * 8u + j] : 0.0f;\n"
  "        sKup[idx] = (gr != 0.0f) ? (gr * sK[j * 128u + r]) : 0.0f;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Parallel column-wise unit lower-triangular inverse T = (I + A)^{-1}\n"
  "    if (sg == 0u && lane < 8u) {\n"
  "        uint j = lane;\n"
  "        for (uint i = 0u; i < 8u; i++) sT[i * 8u + j] = (i == j) ? 1.0f : 0.0f;\n"
  "        if (j < B) {\n"
  "            for (uint i = j + 1u; i < B; i++) {\n"
  "                float acc = 0.0f;\n"
  "                for (uint m = j; m < i; m++) acc += sA[i * 8u + m] * sT[m * 8u + j];\n"
  "                sT[i * 8u + j] = -acc;\n"
  "            }\n"
  "        }\n"
  "        sDiagGroot[j * 8u + j]  = sGroot[j];\n"
  "        sDiagTarget[j * 8u + j] = sGroot[target];\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Phase 1: Stream M_init ONCE into 16 MMA tiles & compute R_K = K*M_init, R_Q = Q*M_init\n"
  "    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;\n"
  "    device float       *mScr = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;\n"
  "    uint c0 = sg * 8u;\n"
  "\n"
  "    simdgroup_float8x8 mTile[16];\n"
  "    simdgroup_float8x8 accRK = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 accRQ = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    #pragma unroll\n"
  "    for (uint rr = 0u; rr < 16u; rr++) {\n"
  "        simdgroup_load(mTile[rr], mSrc + (rr * 8u) * 128u + c0, 128u);\n"
  "        simdgroup_float8x8 kT, qT;\n"
  "        simdgroup_load(kT, sK + rr * 8u, 128u);\n"
  "        simdgroup_load(qT, sQ + rr * 8u, 128u);\n"
  "        simdgroup_multiply_accumulate(accRK, kT, mTile[rr], accRK);\n"
  "        simdgroup_multiply_accumulate(accRQ, qT, mTile[rr], accRQ);\n"
  "    }\n"
  "\n"
  "    // Phase 2: Y = diag(beta)*(V - diag(G_root)*R_K), C = T*Y, ctx = diag(G_root)*R_Q + P*C\n"
  "    threadgroup float *sSg = sScratch + sg * 64u;\n"
  "    simdgroup_store(accRK, sSg, 8u);\n"
  "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint b0 = lane >> 3, b1 = b0 + 4u, lc = lane & 7u, c = c0 + lc;\n"
  "    if (b0 < B) {\n"
  "        float v0 = mixed[(ulong)b0 * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];\n"
  "        sSg[b0 * 8u + lc] = sBeta[b0] * (v0 - sGroot[b0] * sSg[b0 * 8u + lc]);\n"
  "    } else sSg[b0 * 8u + lc] = 0.0f;\n"
  "    if (b1 < B) {\n"
  "        float v1 = mixed[(ulong)b1 * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];\n"
  "        sSg[b1 * 8u + lc] = sBeta[b1] * (v1 - sGroot[b1] * sSg[b1 * 8u + lc]);\n"
  "    } else sSg[b1 * 8u + lc] = 0.0f;\n"
  "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    simdgroup_float8x8 yTile, tTile, cTile, gTile, pTile, ctxTile;\n"
  "    simdgroup_load(yTile, sSg, 8u);\n"
  "    simdgroup_load(tTile, sT, 8u);\n"
  "    simdgroup_multiply(cTile, tTile, yTile);\n"
  "\n"
  "    simdgroup_load(gTile, sDiagGroot, 8u);\n"
  "    simdgroup_load(pTile, sP, 8u);\n"
  "    simdgroup_multiply(ctxTile, gTile, accRQ);\n"
  "    simdgroup_multiply_accumulate(ctxTile, pTile, cTile, ctxTile);\n"
  "\n"
  "    simdgroup_store(ctxTile, sSg, 8u);\n"
  "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Fused RMSNorm + SiLU gate -> outXT\n"
  "    float ctx0 = (b0 < B) ? sSg[b0 * 8u + lc] : 0.0f;\n"
  "    float ctx1 = (b1 < B) ? sSg[b1 * 8u + lc] : 0.0f;\n"
  "    float ss0 = ctx0 * ctx0;\n"
  "    ss0 += simd_shuffle_xor(ss0, 1u); ss0 += simd_shuffle_xor(ss0, 2u); ss0 += simd_shuffle_xor(ss0, 4u);\n"
  "    float ss1 = ctx1 * ctx1;\n"
  "    ss1 += simd_shuffle_xor(ss1, 1u); ss1 += simd_shuffle_xor(ss1, 2u); ss1 += simd_shuffle_xor(ss1, 4u);\n"
  "    if (lc == 0u) { sCss[b0][sg] = ss0; sCss[b1][sg] = ss1; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    float hnC = headNorm[c];\n"
  "    uint st = T.stride;\n"
  "    if (b0 < B) {\n"
  "        float tot0 = 0.0f;\n"
  "        #pragma unroll\n"
  "        for (uint s = 0u; s < 16u; s++) tot0 += sCss[b0][s];\n"
  "        float cInv0 = rsqrt(tot0 / 128.0f + M_L2_EPS);\n"
  "        float z0 = zAll[(ulong)b0 * M_DELTA_VS + hd * 128u + c];\n"
  "        outXT[(ulong)(hd * 128u + c) * st + b0] = half(ctx0 * cInv0 * hnC * fast_silu(z0, T.useM4));\n"
  "    }\n"
  "    if (b1 < B) {\n"
  "        float tot1 = 0.0f;\n"
  "        #pragma unroll\n"
  "        for (uint s = 0u; s < 16u; s++) tot1 += sCss[b1][s];\n"
  "        float cInv1 = rsqrt(tot1 / 128.0f + M_L2_EPS);\n"
  "        float z1 = zAll[(ulong)b1 * M_DELTA_VS + hd * 128u + c];\n"
  "        outXT[(ulong)(hd * 128u + c) * st + b1] = half(ctx1 * cInv1 * hnC * fast_silu(z1, T.useM4));\n"
  "    }\n"
  "\n"
  "    // Phase 3: Update M_target = G_root[target]*M_init + Kup^T*C and write mScr ONCE!\n"
  "    if (T.mSaveNode0 != 0u || T.mSaveLast != 0u) {\n"
  "        simdgroup_float8x8 dTarget;\n"
  "        simdgroup_load(dTarget, sDiagTarget, 8u);\n"
  "        #pragma unroll\n"
  "        for (uint rr = 0u; rr < 16u; rr++) {\n"
  "            simdgroup_float8x8 mOut, kuT;\n"
  "            simdgroup_load(kuT, sKup + (rr * 8u) * 8u, 8u);\n"
  "            simdgroup_multiply(mOut, dTarget, mTile[rr]);\n"
  "            simdgroup_multiply_accumulate(mOut, kuT, cTile, mOut);\n"
  "            simdgroup_store(mOut, mScr + (rr * 8u) * 128u + c0, 128u);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 9f. CHUNKWISE / WY (UT) DELTANET RECURRENCE (B <= 16: Batched Prefill!)\n"
  "//     - Hardware MMA for 3 lower-tri tiles of KK^T (sg 0..2) & QK^T (sg 3..5)\n"
  "//     - Block 2x2 Schur/MMA inversion of 16x16 (I+A)^{-1}\n"
  "//     - Streaming M tiles (low register pressure -> zero spills!)\n"
  "// =========================================================================\n"
  "kernel void deltanet_chunkwise_wy_b16(\n"
  "    device const float *qNormed  [[buffer(0)]],\n"
  "    device const float *kNormed  [[buffer(1)]],\n"
  "    device const float *mixed    [[buffer(2)]],\n"
  "    device const float *zAll     [[buffer(3)]],\n"
  "    device const float *aAll     [[buffer(4)]],\n"
  "    device const float *bAll     [[buffer(5)]],\n"
  "    device const float *aLog     [[buffer(6)]],\n"
  "    device const float *dtBias   [[buffer(7)]],\n"
  "    device const float *headNorm [[buffer(8)]],\n"
  "    device float       *MSlots   [[buffer(9)]],\n"
  "    device half        *outXT    [[buffer(10)]],\n"
  "    constant TreeMeta  &T        [[buffer(11)]],\n"
  "    device float       *repK     [[buffer(12)]],\n"
  "    device float       *repV     [[buffer(13)]],\n"
  "    device float       *repA     [[buffer(14)]],\n"
  "    device float       *repB     [[buffer(15)]],\n"
  "    uint hd   [[threadgroup_position_in_grid]],\n"
  "    uint tid  [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg   [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sK[16 * 128];\n"
  "    threadgroup float sQ[16 * 128]; // Reused as sKup[128, 16] after Phase 1!\n"
  "    threadgroup float sScratch[16 * 128];\n"
  "    threadgroup float sA[256], sT[256], sP[256], sGrel[256];\n"
  "    threadgroup float sDiagG0[64], sDiagG1[64], sDiagTarget[64];\n"
  "    threadgroup float sDecay[16], sBeta[16], sGroot[16];\n"
  "    threadgroup float sCss[16][16];\n"
  "\n"
  "    uint totalB = T.B;\n"
  "    uint kh = hd / M_DELTA_V_PER_K;\n"
  "    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;\n"
  "    ulong hdOff  = (ulong)hd * 16384ul;\n"
  "    float aLogV = aLog[hd]; // AOT 0-ULP precomputed exp(aLog)\n"
  "    float dtB   = dtBias[hd];\n"
  "    float hnC   = headNorm[sg * 8u + (lane & 7u)];\n"
  "    uint st     = T.stride;\n"
  "    uint c0     = sg * 8u;\n"
  "    uint lc     = lane & 7u;\n"
  "    uint c      = c0 + lc;\n"
  "    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;\n"
  "    device float       *mScr = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;\n"
  "\n"
  "    for (uint bOff = 0u; bOff < totalB; bOff += 16u) {\n"
  "        uint cB = min(16u, totalB - bOff);\n"
  "        bool isFirst = (bOff == 0u);\n"
  "        bool isLast  = (bOff + 16u >= totalB);\n"
  "        device const float *mIn = isFirst ? mSrc : mScr;\n"
  "\n"
  "        for (uint idx = tid; idx < 2048u; idx += 512u) {\n"
  "            uint b = idx >> 7, r = idx & 127u;\n"
  "            if (b < cB) {\n"
  "                uint gb = bOff + b;\n"
  "                float kv = kNormed[(ulong)gb * M_DELTA_KS + kh * 128u + r];\n"
  "                float qv = qNormed[(ulong)gb * M_DELTA_KS + kh * 128u + r];\n"
  "                sK[idx] = kv; sQ[idx] = qv;\n"
  "                if (T.isPrefill == 0u && totalB > 1u) {\n"
  "                    repV[(ulong)gb * M_DELTA_VS + hd * 128u + r] = mixed[(ulong)gb * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + r];\n"
  "                    if (hd == kh * M_DELTA_V_PER_K) repK[(ulong)gb * M_DELTA_KS + kh * 128u + r] = kv;\n"
  "                }\n"
  "            } else { sK[idx] = 0.0f; sQ[idx] = 0.0f; }\n"
  "        }\n"
  "        if (tid < 256u) { sA[tid] = 0.0f; sP[tid] = 0.0f; sT[tid] = 0.0f; sGrel[tid] = 0.0f; }\n"
  "        if (tid < 64u)  { sDiagG0[tid] = 0.0f; sDiagG1[tid] = 0.0f; sDiagTarget[tid] = 0.0f; }\n"
  "        if (tid < 16u) {\n"
  "            if (tid < cB) {\n"
  "                uint gb = bOff + tid;\n"
  "                float aV = aAll[(ulong)gb * M_DELTA_VH + hd];\n"
  "                float bV = bAll[(ulong)gb * M_DELTA_VH + hd];\n"
  "                sDecay[tid] = deltanet_decay(aLogV, aV + dtB);\n"
  "                sBeta[tid]  = precise_sigmoid(bV);\n"
  "                if (T.isPrefill == 0u && totalB > 1u) { repA[(ulong)gb * M_DELTA_VH + hd] = aV; repB[(ulong)gb * M_DELTA_VH + hd] = bV; }\n"
  "            } else { sDecay[tid] = 0.0f; sBeta[tid] = 0.0f; sGroot[tid] = 0.0f; }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        if (sg < 6u) {\n"
  "            uint isQ = (sg >= 3u) ? 1u : 0u;\n"
  "            uint blk = isQ ? (sg - 3u) : sg;\n"
  "            uint rBlk = (blk == 0u) ? 0u : 8u;\n"
  "            uint cBlk = (blk == 2u) ? 8u : 0u;\n"
  "            threadgroup float *srcA = isQ ? (sQ + rBlk * 128u) : (sK + rBlk * 128u);\n"
  "            threadgroup float *srcB = sK + cBlk * 128u;\n"
  "            threadgroup float *dstM = (isQ ? sP : sA) + rBlk * 16u + cBlk;\n"
  "            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "            #pragma unroll\n"
  "            for (uint rr = 0u; rr < 16u; rr++) {\n"
  "                simdgroup_float8x8 aT, bT;\n"
  "                simdgroup_load(aT, srcA + rr * 8u, 128u);\n"
  "                simdgroup_load(bT, srcB + rr * 8u, 128u, ulong2(0, 0), true);\n"
  "                simdgroup_multiply_accumulate(acc, aT, bT, acc);\n"
  "            }\n"
  "            simdgroup_store(acc, dstM, 16u);\n"
  "        } else if (sg == 6u && lane == 0u) {\n"
  "            for (uint i = 0u; i < cB; i++) {\n"
  "                int p = (i == 0u) ? -1 : ((T.isPrefill != 0u) ? int(i - 1u) : T.parent[i]);\n"
  "                sGrel[i * 16u + i] = 1.0f;\n"
  "                if (p < 0) sGroot[i] = sDecay[i];\n"
  "                else {\n"
  "                    float di = sDecay[i];\n"
  "                    sGroot[i] = di * sGroot[p];\n"
  "                    for (uint j = 0u; j < i; j++) sGrel[i * 16u + j] = di * sGrel[(uint)p * 16u + j];\n"
  "                }\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        if (tid < 256u) {\n"
  "            uint i = tid >> 4, j = tid & 15u;\n"
  "            float gr = (i < cB && j <= i) ? sGrel[tid] : 0.0f;\n"
  "            sP[tid] = gr * sP[tid];\n"
  "            sA[tid] = (j < i) ? (sBeta[i] * gr * sA[tid]) : 0.0f;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        uint target = (isFirst && totalB <= 16u && T.mSaveTargetPlus1 > 0u && T.mSaveTargetPlus1 <= cB) ? (T.mSaveTargetPlus1 - 1u) : ((isFirst && T.mSaveNode0 != 0u) ? 0u : (cB - 1u));\n"
  "        if (sg == 0u && lane < 8u) {\n"
  "            uint j = lane;\n"
  "            for (uint i = 0u; i < 8u; i++) sT[i * 16u + j] = (i == j) ? 1.0f : 0.0f;\n"
  "            for (uint i = j + 1u; i < 8u; i++) {\n"
  "                float acc = 0.0f;\n"
  "                for (uint m = j; m < i; m++) acc += sA[i * 16u + m] * sT[m * 16u + j];\n"
  "                sT[i * 16u + j] = -acc;\n"
  "            }\n"
  "            sDiagG0[j * 8u + j]     = sGroot[j];\n"
  "            sDiagG1[j * 8u + j]     = sGroot[j + 8u];\n"
  "            sDiagTarget[j * 8u + j] = sGroot[target];\n"
  "        } else if (sg == 1u && lane < 8u) {\n"
  "            uint j = lane;\n"
  "            for (uint i = 0u; i < 8u; i++) sT[(i + 8u) * 16u + (j + 8u)] = (i == j) ? 1.0f : 0.0f;\n"
  "            for (uint i = j + 1u; i < 8u; i++) {\n"
  "                float acc = 0.0f;\n"
  "                for (uint m = j; m < i; m++) acc += sA[(i + 8u) * 16u + (m + 8u)] * sT[(m + 8u) * 16u + (j + 8u)];\n"
  "                sT[(i + 8u) * 16u + (j + 8u)] = -acc;\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        // Block 2x2 Schur complement: T10 = -T11 * A10 * T00 in 2 hardware MMAs!\n"
  "        if (sg == 0u) {\n"
  "            uint r0 = lane >> 3, r1 = r0 + 4u, cL = lane & 7u;\n"
  "            sScratch[r0 * 8u + cL] = -sA[(r0 + 8u) * 16u + cL];\n"
  "            sScratch[r1 * 8u + cL] = -sA[(r1 + 8u) * 16u + cL];\n"
  "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "            simdgroup_float8x8 mA10, mT00, mT11, tmp, mT10;\n"
  "            simdgroup_load(mA10, sScratch, 8u);\n"
  "            simdgroup_load(mT00, sT, 16u);\n"
  "            simdgroup_load(mT11, sT + 8u * 16u + 8u, 16u);\n"
  "            simdgroup_multiply(tmp, mA10, mT00);\n"
  "            simdgroup_multiply(mT10, mT11, tmp);\n"
  "            simdgroup_store(mT10, sT + 8u * 16u, 16u);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        simdgroup_float8x8 accRK0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        simdgroup_float8x8 accRK1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        simdgroup_float8x8 accRQ0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        simdgroup_float8x8 accRQ1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        for (uint rr = 0u; rr < 16u; rr++) {\n"
  "            simdgroup_float8x8 mT, tmp;\n"
  "            simdgroup_load(mT, mIn + (rr * 8u) * 128u + c0, 128u);\n"
  "            simdgroup_load(tmp, sK + rr * 8u, 128u);\n"
  "            simdgroup_multiply_accumulate(accRK0, tmp, mT, accRK0);\n"
  "            simdgroup_load(tmp, sK + 8u * 128u + rr * 8u, 128u);\n"
  "            simdgroup_multiply_accumulate(accRK1, tmp, mT, accRK1);\n"
  "            simdgroup_load(tmp, sQ + rr * 8u, 128u);\n"
  "            simdgroup_multiply_accumulate(accRQ0, tmp, mT, accRQ0);\n"
  "            simdgroup_load(tmp, sQ + 8u * 128u + rr * 8u, 128u);\n"
  "            simdgroup_multiply_accumulate(accRQ1, tmp, mT, accRQ1);\n"
  "        }\n"
  "\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        for (uint idx = tid; idx < 2048u; idx += 512u) {\n"
  "            uint r = idx >> 4, j = idx & 15u;\n"
  "            float gr = (j <= target) ? sGrel[target * 16u + j] : 0.0f;\n"
  "            sQ[idx] = (gr != 0.0f) ? (gr * sK[j * 128u + r]) : 0.0f;\n"
  "        }\n"
  "\n"
  "        threadgroup float *sSg = sScratch + sg * 128u;\n"
  "        simdgroup_store(accRK0, sSg, 8u);\n"
  "        simdgroup_store(accRK1, sSg + 64u, 8u);\n"
  "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        for (uint b = (lane >> 3); b < 16u; b += 4u) {\n"
  "            if (b < cB) {\n"
  "                uint gb = bOff + b;\n"
  "                float vb = mixed[(ulong)gb * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];\n"
  "                sSg[b * 8u + lc] = sBeta[b] * (vb - sGroot[b] * sSg[b * 8u + lc]);\n"
  "            } else sSg[b * 8u + lc] = 0.0f;\n"
  "        }\n"
  "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        simdgroup_float8x8 y0, y1, t0, cT0, cT1;\n"
  "        simdgroup_load(y0, sSg, 8u);\n"
  "        simdgroup_load(y1, sSg + 64u, 8u);\n"
  "        simdgroup_load(t0, sT, 16u);\n"
  "        simdgroup_multiply(cT0, t0, y0);\n"
  "        simdgroup_load(t0, sT + 8u * 16u, 16u);\n"
  "        simdgroup_multiply(cT1, t0, y0);\n"
  "        simdgroup_load(t0, sT + 8u * 16u + 8u, 16u);\n"
  "        simdgroup_multiply_accumulate(cT1, t0, y1, cT1);\n"
  "\n"
  "        simdgroup_float8x8 ctx0, ctx1;\n"
  "        simdgroup_load(t0, sDiagG0, 8u);\n"
  "        simdgroup_multiply(ctx0, t0, accRQ0);\n"
  "        simdgroup_load(t0, sP, 16u);\n"
  "        simdgroup_multiply_accumulate(ctx0, t0, cT0, ctx0);\n"
  "\n"
  "        simdgroup_load(t0, sDiagG1, 8u);\n"
  "        simdgroup_multiply(ctx1, t0, accRQ1);\n"
  "        simdgroup_load(t0, sP + 8u * 16u, 16u);\n"
  "        simdgroup_multiply_accumulate(ctx1, t0, cT0, ctx1);\n"
  "        simdgroup_load(t0, sP + 8u * 16u + 8u, 16u);\n"
  "        simdgroup_multiply_accumulate(ctx1, t0, cT1, ctx1);\n"
  "\n"
  "        simdgroup_store(ctx0, sSg, 8u);\n"
  "        simdgroup_store(ctx1, sSg + 64u, 8u);\n"
  "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        for (uint b = (lane >> 3); b < 16u; b += 4u) {\n"
  "            float cv = (b < cB) ? sSg[b * 8u + lc] : 0.0f;\n"
  "            float ss = cv * cv;\n"
  "            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 4u);\n"
  "            if (lc == 0u) sCss[b][sg] = ss;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        for (uint b = (lane >> 3); b < 16u; b += 4u) {\n"
  "            if (b < cB) {\n"
  "                uint gb = bOff + b;\n"
  "                float tot = 0.0f;\n"
  "                #pragma unroll\n"
  "                for (uint s = 0u; s < 16u; s++) tot += sCss[b][s];\n"
  "                float cInv = rsqrt(tot / 128.0f + M_L2_EPS);\n"
  "                float zVal = zAll[(ulong)gb * M_DELTA_VS + hd * 128u + c];\n"
  "                outXT[(ulong)(hd * 128u + c) * st + gb] = half(sSg[b * 8u + lc] * cInv * hnC * fast_silu(zVal, T.useM4));\n"
  "            }\n"
  "        }\n"
  "\n"
  "        if (!isLast || T.mSaveNode0 != 0u || T.mSaveLast != 0u) {\n"
  "            simdgroup_float8x8 dTarget;\n"
  "            simdgroup_load(dTarget, sDiagTarget, 8u);\n"
  "            for (uint rr = 0u; rr < 16u; rr++) {\n"
  "                simdgroup_float8x8 mT, mOut, ku;\n"
  "                simdgroup_load(mT, mIn + (rr * 8u) * 128u + c0, 128u);\n"
  "                simdgroup_multiply(mOut, dTarget, mT);\n"
  "                simdgroup_load(ku, sQ + (rr * 8u) * 16u, 16u);\n"
  "                simdgroup_multiply_accumulate(mOut, ku, cT0, mOut);\n"
  "                simdgroup_load(ku, sQ + (rr * 8u) * 16u + 8u, 16u);\n"
  "                simdgroup_multiply_accumulate(mOut, ku, cT1, mOut);\n"
  "                simdgroup_store(mOut, mScr + (rr * 8u) * 128u + c0, 128u);\n"
  "            }\n"
  "        }\n"
  "        if (!isLast) {\n"
  "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 9g. CHUNKWISE / WY DELTANET COMMIT PATH (pathLen = 1..8)\n"
  "// =========================================================================\n"
  "kernel void deltanet_commit_wy(\n"
  "    device const float *repK   [[buffer(0)]],\n"
  "    device const float *repV   [[buffer(1)]],\n"
  "    device const float *repA   [[buffer(2)]],\n"
  "    device const float *repB   [[buffer(3)]],\n"
  "    device const float *aLog   [[buffer(4)]],\n"
  "    device const float *dtBias [[buffer(5)]],\n"
  "    device float       *MSlots [[buffer(6)]],\n"
  "    constant CommitMeta &C     [[buffer(7)]],\n"
  "    uint hd   [[threadgroup_position_in_grid]],\n"
  "    uint tid  [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg   [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sK[8 * 128];\n"
  "    threadgroup float sKup[128 * 8];\n"
  "    threadgroup float sScratch[16 * 64];\n"
  "    threadgroup float sA[64], sT[64], sGrel[64], sDiagTarget[64];\n"
  "    threadgroup float sDecay[8], sBeta[8], sGroot[8];\n"
  "\n"
  "    uint L  = C.pathLen;\n"
  "    uint kh = hd / M_DELTA_V_PER_K;\n"
  "    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;\n"
  "    ulong hdOff  = (ulong)hd * 16384ul;\n"
  "    float aLogV = aLog[hd]; // AOT 0-ULP precomputed exp(aLog)\n"
  "    float dtB   = dtBias[hd];\n"
  "\n"
  "    for (uint idx = tid; idx < 1024u; idx += 512u) {\n"
  "        uint pi = idx >> 7, r = idx & 127u;\n"
  "        sK[idx] = (pi < L) ? repK[(ulong)C.path[pi] * M_DELTA_KS + kh * 128u + r] : 0.0f;\n"
  "    }\n"
  "    if (tid < 64u) { sGrel[tid] = 0.0f; sDiagTarget[tid] = 0.0f; }\n"
  "    if (tid < 8u) {\n"
  "        if (tid < L) {\n"
  "            uint b = C.path[tid];\n"
  "            sDecay[tid] = deltanet_decay(aLogV, repA[b * M_DELTA_VH + hd] + dtB);\n"
  "            sBeta[tid]  = precise_sigmoid(repB[b * M_DELTA_VH + hd]);\n"
  "        } else { sDecay[tid] = 0.0f; sBeta[tid] = 0.0f; sGroot[tid] = 0.0f; }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    if (sg == 0u) {\n"
  "        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        #pragma unroll\n"
  "        for (uint rr = 0u; rr < 16u; rr++) {\n"
  "            simdgroup_float8x8 aT, bT;\n"
  "            simdgroup_load(aT, sK + rr * 8u, 128u);\n"
  "            simdgroup_load(bT, sK + rr * 8u, 128u, ulong2(0, 0), true);\n"
  "            simdgroup_multiply_accumulate(acc, aT, bT, acc);\n"
  "        }\n"
  "        simdgroup_store(acc, sA, 8u);\n"
  "    } else if (sg == 1u && lane == 0u) {\n"
  "        for (uint i = 0u; i < L; i++) {\n"
  "            sGrel[i * 8u + i] = 1.0f;\n"
  "            if (i == 0u) sGroot[0] = sDecay[0];\n"
  "            else {\n"
  "                float di = sDecay[i];\n"
  "                sGroot[i] = di * sGroot[i - 1u];\n"
  "                for (uint j = 0u; j < i; j++) sGrel[i * 8u + j] = di * sGrel[(i - 1u) * 8u + j];\n"
  "            }\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    if (tid < 64u) {\n"
  "        uint i = tid >> 3, j = tid & 7u;\n"
  "        sA[tid] = (i < L && j < i) ? (sBeta[i] * sGrel[tid] * sA[tid]) : 0.0f;\n"
  "    }\n"
  "    uint target = L - 1u;\n"
  "    for (uint idx = tid; idx < 1024u; idx += 512u) {\n"
  "        uint r = idx >> 3, j = idx & 7u;\n"
  "        float gr = (j <= target) ? sGrel[target * 8u + j] : 0.0f;\n"
  "        sKup[idx] = (gr != 0.0f) ? (gr * sK[j * 128u + r]) : 0.0f;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    if (sg == 0u && lane < 8u) {\n"
  "        uint j = lane;\n"
  "        for (uint i = 0u; i < 8u; i++) sT[i * 8u + j] = (i == j) ? 1.0f : 0.0f;\n"
  "        if (j < L) {\n"
  "            for (uint i = j + 1u; i < L; i++) {\n"
  "                float acc = 0.0f;\n"
  "                for (uint m = j; m < i; m++) acc += sA[i * 8u + m] * sT[m * 8u + j];\n"
  "                sT[i * 8u + j] = -acc;\n"
  "            }\n"
  "        }\n"
  "        sDiagTarget[j * 8u + j] = sGroot[target];\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    device const float *mSrc = MSlots + (ulong)C.mActiveSlot * mSlotF + hdOff;\n"
  "    device float       *mDst = MSlots + (ulong)C.mScratchSlot * mSlotF + hdOff;\n"
  "    uint c0 = sg * 8u;\n"
  "\n"
  "    simdgroup_float8x8 mTile[16];\n"
  "    simdgroup_float8x8 accRK = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    #pragma unroll\n"
  "    for (uint rr = 0u; rr < 16u; rr++) {\n"
  "        simdgroup_load(mTile[rr], mSrc + (rr * 8u) * 128u + c0, 128u);\n"
  "        simdgroup_float8x8 kT;\n"
  "        simdgroup_load(kT, sK + rr * 8u, 128u);\n"
  "        simdgroup_multiply_accumulate(accRK, kT, mTile[rr], accRK);\n"
  "    }\n"
  "\n"
  "    threadgroup float *sSg = sScratch + sg * 64u;\n"
  "    simdgroup_store(accRK, sSg, 8u);\n"
  "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint b0 = lane >> 3, b1 = b0 + 4u, lc = lane & 7u, c = c0 + lc;\n"
  "    if (b0 < L) {\n"
  "        float v0 = repV[(ulong)C.path[b0] * M_DELTA_VS + hd * 128u + c];\n"
  "        sSg[b0 * 8u + lc] = sBeta[b0] * (v0 - sGroot[b0] * sSg[b0 * 8u + lc]);\n"
  "    } else sSg[b0 * 8u + lc] = 0.0f;\n"
  "    if (b1 < L) {\n"
  "        float v1 = repV[(ulong)C.path[b1] * M_DELTA_VS + hd * 128u + c];\n"
  "        sSg[b1 * 8u + lc] = sBeta[b1] * (v1 - sGroot[b1] * sSg[b1 * 8u + lc]);\n"
  "    } else sSg[b1 * 8u + lc] = 0.0f;\n"
  "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    simdgroup_float8x8 yTile, tTile, cTile, dTarget;\n"
  "    simdgroup_load(yTile, sSg, 8u);\n"
  "    simdgroup_load(tTile, sT, 8u);\n"
  "    simdgroup_multiply(cTile, tTile, yTile);\n"
  "    simdgroup_load(dTarget, sDiagTarget, 8u);\n"
  "\n"
  "    #pragma unroll\n"
  "    for (uint rr = 0u; rr < 16u; rr++) {\n"
  "        simdgroup_float8x8 mOut, kuT;\n"
  "        simdgroup_load(kuT, sKup + (rr * 8u) * 8u, 8u);\n"
  "        simdgroup_multiply(mOut, dTarget, mTile[rr]);\n"
  "        simdgroup_multiply_accumulate(mOut, kuT, cTile, mOut);\n"
  "        simdgroup_store(mOut, mDst + (rr * 8u) * 128u + c0, 128u);\n"
  "    }\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 10. FUSED BATCH & TREE FLASH-ATTENTION (2 dispatches per layer for ALL B=1..8!)\n"
  "// =========================================================================\n"
  "/* Qwen packs the attention output gate next to each head; Llama has Q only. */\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "#define ATTN_Q_HEAD_STRIDE 512u\n"
  "#else\n"
  "#define ATTN_Q_HEAD_STRIDE 256u\n"
  "#endif\n"
  "\n"
  "/* F6-T05: live KV element type. INT8 builds store one byte plus a per-(kv head, position)\n"
  " * float scale in KScale/VScale; FP16 builds ignore the scale pointers. */\n"
  "#if M_KV_INT8\n"
  "typedef char kv_t;\n"
  "#define KV_LD(base, off, sc) (float((base)[off]) * (sc))\n"
  "#define KV_SC(scale, khv, pv, maxc) ((scale)[(ulong)(khv) * (maxc) + (pv)])\n"
  "#define KV_ST(base, off, sc, val) ((base)[off] = (kv_t)max(-127.0f, min(127.0f, rint((val) / (sc)))))\n"
  "#else\n"
  "typedef half kv_t;\n"
  "#define KV_LD(base, off, sc) float((base)[off])\n"
  "#define KV_SC(scale, khv, pv, maxc) 1.0f\n"
  "#define KV_ST(base, off, sc, val) ((base)[off] = half(val))\n"
  "#endif\n"
  "\n"
  "struct AttnTreeP {\n"
  "    uint basePos;\n"
  "    uint maxCtx;\n"
  "    uint B;\n"
  "    uint stride;\n"
  "    uint useM4;\n"
  "    uint splitPos;     // for MTP alt-branch KV (0 = single cache)\n"
  "    uint linearCausal; // 1 = linear causal prefill (depth=b, allowed p<=basePos+b, B up to 512!)\n"
  "    uint pad0;\n"
  "    uint depth[8];     // RoPE pos = basePos + depth[b]\n"
  "    uint ancMask[8];   // bit j (0..7) set iff node j is ancestor of b or j == b!\n"
  "};\n"
  "\n"
  "kernel void attn_prep_kv_tree(\n"
  "    device const float *Kraw [[buffer(0)]],   // [B, 1024]\n"
  "    device const float *Vraw [[buffer(1)]],   // [B, 1024]\n"
  "    device const float *kNorm [[buffer(2)]],\n"
  "    constant float     *invFreq [[buffer(3)]],\n"
  "    device kv_t        *Kcache [[buffer(4)]],\n"
  "    device kv_t        *Vcache [[buffer(5)]],\n"
  "    constant AttnTreeP &P [[buffer(6)]],\n"
  "    device const float *ropeTab [[buffer(7)]],\n"
  "    device float       *KScale [[buffer(8)]],\n"
  "    device float       *VScale [[buffer(9)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = kh (0..3), y = b\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[256], sSum[8];\n"
  "    threadgroup float sAmaxK[8], sAmaxV[8], sScale[2];\n"
  "    uint kh = gid.x, b = gid.y;\n"
  "    device const float *ks = Kraw + (ulong)b * M_ATTN_KVS + kh * 256u;\n"
  "    device const float *vs = Vraw + (ulong)b * M_ATTN_KVS + kh * 256u;\n"
  "    float v = ks[tid];\n"
  "    float ss = simd_sum(v * v);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);\n"
  "    sBuf[tid] = v * inv * kNorm[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);\n"
  "    uint kvSlot  = P.basePos + b;\n"
  "    ulong dstOff = ((ulong)kh * P.maxCtx + kvSlot) * 256u;\n"
  "#if M_KV_INT8\n"
  "    float kf;\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = ropePos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(ropePos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        kf = sBuf[tid] * c - sBuf[tid + 32u] * sn;\n"
  "    } else if (tid < 64u) {\n"
  "        uint d = tid - 32u;\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = ropePos * 32u + d;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(ropePos) * invFreq[d];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        kf = sBuf[tid] * c + sBuf[tid - 32u] * sn;\n"
  "    } else {\n"
  "        kf = sBuf[tid];\n"
  "    }\n"
  "    float vf = vs[tid];\n"
  "    float ak = simd_max(fabs(kf));\n"
  "    float av = simd_max(fabs(vf));\n"
  "    if (lane == 0u) { sAmaxK[sg] = ak; sAmaxV[sg] = av; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float mk = 0.0f, mv = 0.0f;\n"
  "        for (uint k = 0u; k < 8u; k++) {\n"
  "            if (sAmaxK[k] > mk) mk = sAmaxK[k];\n"
  "            if (sAmaxV[k] > mv) mv = sAmaxV[k];\n"
  "        }\n"
  "        sScale[0] = max(mk / 127.0f, 1e-9f);\n"
  "        sScale[1] = max(mv / 127.0f, 1e-9f);\n"
  "        KScale[(ulong)kh * P.maxCtx + kvSlot] = sScale[0];\n"
  "        VScale[(ulong)kh * P.maxCtx + kvSlot] = sScale[1];\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    KV_ST(Kcache, dstOff + tid, sScale[0], kf);\n"
  "    KV_ST(Vcache, dstOff + tid, sScale[1], vf);\n"
  "#else\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = ropePos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(ropePos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L = sBuf[tid], R = sBuf[tid + 32u];\n"
  "        Kcache[dstOff + tid]       = half(L * c - R * sn);\n"
  "        Kcache[dstOff + tid + 32u] = half(R * c + L * sn);\n"
  "    } else if (tid >= 64u) {\n"
  "        Kcache[dstOff + tid] = half(sBuf[tid]);\n"
  "    }\n"
  "    Vcache[dstOff + tid] = half(vs[tid]);\n"
  "    (void)sAmaxK; (void)sAmaxV; (void)sScale;\n"
  "#endif\n"
  "}\n"
  "\n"
  "kernel void attn_flash_tree(\n"
  "    device const float *Qpacked [[buffer(0)]], // [B, 12288]\n"
  "    device const float *qNorm [[buffer(1)]],\n"
  "    constant float     *invFreq [[buffer(2)]],\n"
  "    device const kv_t  *Kcache [[buffer(3)]],\n"
  "    device const kv_t  *Vcache [[buffer(4)]],\n"
  "    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]\n"
  "    constant AttnTreeP &P [[buffer(6)]],\n"
  "    device const float *ropeTab [[buffer(7)]],\n"
  "    device const float *KScale [[buffer(8)]],\n"
  "    device const float *VScale [[buffer(9)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = b\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sQ[256], sSum[8], sMax[8];\n"
  "    threadgroup float sTileScores[64];\n"
  "    uint qh = gid.x, b = gid.y;\n"
  "    uint kh = qh / M_ATTN_GRP;\n"
  "    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    device const float *gSrc = qSrc + 256u;\n"
  "#endif\n"
  "\n"
  "    float qv = qSrc[tid];\n"
  "    float ss = simd_sum(qv * qv);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);\n"
  "    sQ[tid] = qv * inv * qNorm[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = ropePos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(ropePos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L = sQ[tid], R = sQ[tid + 32u];\n"
  "        sQ[tid] = L * c - R * sn;\n"
  "        sQ[tid + 32u] = R * c + L * sn;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Iterate the node's logical sequence (prefix, then its ancestors by depth) so the\n"
  "    // tiling, and therefore the summation order, matches a B=1 step at the same position.\n"
  "    uint nodeDepth = P.linearCausal ? b : P.depth[b];\n"
  "    uint totalSpan = P.basePos + nodeDepth + 1u;\n"
  "    uint physOf[8];\n"
  "    for (uint k = 0u; k < 8u; k++) physOf[k] = k;\n"
  "    if (P.linearCausal == 0u) {\n"
  "        uint mask = P.ancMask[b];\n"
  "        for (uint j = 0u; j < P.B; j++) {\n"
  "            if (((mask >> j) & 1u) != 0u) physOf[P.depth[j] & 7u] = j;\n"
  "        }\n"
  "    }\n"
  "    ulong kvBase = (ulong)kh * P.maxCtx * 256u;\n"
  "    const float scale = M_ATTN_INV_SQRT_HD;\n"
  "\n"
  "    float runMax = -1e30f;\n"
  "    float runSum = 0.0f;\n"
  "    float acc = 0.0f;\n"
  "\n"
  "    for (uint p0 = 0u; p0 < totalSpan; p0 += 64u) {\n"
  "        uint tLen = min(64u, totalSpan - p0);\n"
  "        float localMax = -1e30f;\n"
  "        for (uint j = sg; j < tLen; j += 8u) {\n"
  "            uint p = p0 + j;\n"
  "            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];\n"
  "            device const kv_t *kp = Kcache + kvBase + (ulong)p * 256u;\n"
  "            float ksc = KV_SC(KScale, kh, p, P.maxCtx);\n"
  "            float dotv = 0.0f;\n"
  "            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);\n"
  "            dotv = simd_sum(dotv) * scale;\n"
  "            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }\n"
  "        }\n"
  "        if (lane == 0u) sMax[sg] = localMax;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        float tileMax = -1e30f;\n"
  "        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];\n"
  "\n"
  "        float newMax = max(runMax, tileMax);\n"
  "        // fast_exp_m4(0) != 1, so an unchanged max must not rescale.\n"
  "        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;\n"
  "        acc *= rescale;\n"
  "        runSum *= rescale;\n"
  "        runMax = newMax;\n"
  "\n"
  "        if (tid < tLen) {\n"
  "            float sc = sTileScores[tid];\n"
  "            sTileScores[tid] = (sc > -1e20f) ? fast_exp_m4(sc - runMax, P.useM4) : 0.0f;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float tileSum = 0.0f;\n"
  "        for (uint j = 0u; j < tLen; j++) {\n"
  "            float w = sTileScores[j];\n"
  "            uint p = p0 + j;\n"
  "            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];\n"
  "            tileSum += w;\n"
  "            if (w > 0.0f) acc += w * KV_LD(Vcache, kvBase + (ulong)p * 256u + tid, KV_SC(VScale, kh, p, P.maxCtx));\n"
  "        }\n"
  "        runSum += tileSum;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));\n"
  "#else\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);\n"
  "#endif\n"
  "}\n"
  "\n"
  "kernel void attn_flash_tree_aot(\n"
  "    device const float *Qpacked [[buffer(0)]], // [B, 12288]\n"
  "    device const float *qNorm [[buffer(1)]],\n"
  "    constant float     *invFreq [[buffer(2)]],\n"
  "    device const kv_t  *Kcache [[buffer(3)]],\n"
  "    device const kv_t  *Vcache [[buffer(4)]],\n"
  "    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]\n"
  "    constant AttnTreeP &P [[buffer(6)]],\n"
  "    device const float *ropeTab [[buffer(7)]],\n"
  "    device const float *KScale [[buffer(8)]],\n"
  "    device const float *VScale [[buffer(9)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = b\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sQ[256], sSum[8], sMax[8];\n"
  "    threadgroup float sTileScores[64];\n"
  "    uint qh = gid.x, b = gid.y;\n"
  "    uint kh = qh / M_ATTN_GRP;\n"
  "    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    device const float *gSrc = qSrc + 256u;\n"
  "#endif\n"
  "\n"
  "    float qv = qSrc[tid];\n"
  "    float ss = simd_sum(qv * qv);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);\n"
  "    sQ[tid] = qv * inv * qNorm[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = ropePos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(ropePos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L = sQ[tid], R = sQ[tid + 32u];\n"
  "        sQ[tid] = L * c - R * sn;\n"
  "        sQ[tid + 32u] = R * c + L * sn;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Iterate the node's logical sequence (prefix, then its ancestors by depth) so the\n"
  "    // tiling, and therefore the summation order, matches a B=1 step at the same position.\n"
  "    uint nodeDepth = P.linearCausal ? b : P.depth[b];\n"
  "    uint totalSpan = P.basePos + nodeDepth + 1u;\n"
  "    uint physOf[8];\n"
  "    for (uint k = 0u; k < 8u; k++) physOf[k] = k;\n"
  "    if (P.linearCausal == 0u) {\n"
  "        uint mask = P.ancMask[b];\n"
  "        for (uint j = 0u; j < P.B; j++) {\n"
  "            if (((mask >> j) & 1u) != 0u) physOf[P.depth[j] & 7u] = j;\n"
  "        }\n"
  "    }\n"
  "    ulong kvBase = (ulong)kh * P.maxCtx * 256u;\n"
  "\n"
  "    float runMax = -1e30f;\n"
  "    float runSum = 0.0f;\n"
  "    float acc = 0.0f;\n"
  "\n"
  "    for (uint p0 = 0u; p0 < totalSpan; p0 += 64u) {\n"
  "        uint tLen = min(64u, totalSpan - p0);\n"
  "        float localMax = -1e30f;\n"
  "        for (uint j = sg; j < tLen; j += 8u) {\n"
  "            uint p = p0 + j;\n"
  "            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];\n"
  "            device const kv_t *kp = Kcache + kvBase + (ulong)p * 256u;\n"
  "            float ksc = KV_SC(KScale, kh, p, P.maxCtx);\n"
  "            float dotv = 0.0f;\n"
  "            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);\n"
  "            dotv = simd_sum(dotv); // AOT 0-ULP: qNorm pre-scaled by inv_sqrt(headDim)\n"
  "            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }\n"
  "        }\n"
  "        if (lane == 0u) sMax[sg] = localMax;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        float tileMax = -1e30f;\n"
  "        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];\n"
  "\n"
  "        float newMax = max(runMax, tileMax);\n"
  "        // fast_exp_m4(0) != 1, so an unchanged max must not rescale.\n"
  "        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;\n"
  "        acc *= rescale;\n"
  "        runSum *= rescale;\n"
  "        runMax = newMax;\n"
  "\n"
  "        if (tid < tLen) {\n"
  "            float sc = sTileScores[tid];\n"
  "            sTileScores[tid] = (sc > -1e20f) ? fast_exp_m4(sc - runMax, P.useM4) : 0.0f;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float tileSum = 0.0f;\n"
  "        for (uint j = 0u; j < tLen; j++) {\n"
  "            float w = sTileScores[j];\n"
  "            uint p = p0 + j;\n"
  "            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];\n"
  "            tileSum += w;\n"
  "            if (w > 0.0f) acc += w * KV_LD(Vcache, kvBase + (ulong)p * 256u + tid, KV_SC(VScale, kh, p, P.maxCtx));\n"
  "        }\n"
  "        runSum += tileSum;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));\n"
  "#else\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);\n"
  "#endif\n"
  "}\n"
  "\n"
  "\n"
  "// 10a. Hardware MMA-Tiled Causal FlashAttention Prefill (BM=16, BN=32, D=256, 128 threads = 4 SGs)!\n"
  "//      Dispatched ONLY for linearCausal prefill with B >= 16; decode B <= 8 keeps attn_flash_tree untouched!\n"
  "kernel void attn_flash_prefill_mma(\n"
  "    device const float *Qpacked [[buffer(0)]], // [B, 12288]\n"
  "    device const float *qNorm [[buffer(1)]],\n"
  "    constant float     *invFreq [[buffer(2)]],\n"
  "    device const kv_t  *Kcache [[buffer(3)]],\n"
  "    device const kv_t  *Vcache [[buffer(4)]],\n"
  "    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]\n"
  "    constant AttnTreeP &P [[buffer(6)]],\n"
  "    device const float *ropeTab [[buffer(7)]],\n"
  "    device const float *KScale [[buffer(8)]],\n"
  "    device const float *VScale [[buffer(9)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = qTile (0..ceil(B/16)-1)\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup half  sQ[16 * 256];      //  8,192 B (RMSNorm + RoPE + *0.0625f)\n"
  "    threadgroup float sKVf[16 * 256];    // 16,384 B (sKV[32*256] half during loop, sO[16*256] float in epilogue)\n"
  "    threadgroup float sS[16 * 32];       //  2,048 B\n"
  "    threadgroup half  sP[16 * 32];       //  1,024 B\n"
  "    threadgroup float sD[2][64];         //    512 B (diagonal 8x8 rescale matrices)\n"
  "    threadgroup float sInvSum[16];       //     64 B\n"
  "\n"
  "    threadgroup half  *sKV  = (threadgroup half *)sKVf;\n"
  "    threadgroup uint4 *sKV4 = (threadgroup uint4 *)sKVf;\n"
  "\n"
  "    uint qh = gid.x;\n"
  "    uint q0 = gid.y * 16u;\n"
  "    uint kh = qh / M_ATTN_GRP;\n"
  "    ulong kvBase = (ulong)kh * P.maxCtx * 256u;\n"
  "\n"
  "    // Zero diagonal rescale buffers once (128 threads -> 128 floats)\n"
  "    ((threadgroup float *)sD)[tid] = 0.0f;\n"
  "\n"
  "    // Prepare 16 query rows: 4 rows per SG, 0 threadgroup barriers!\n"
  "    float qn[8];\n"
  "    #pragma unroll\n"
  "    for (uint k = 0u; k < 8u; k++) qn[k] = qNorm[lane + k * 32u];\n"
  "    float invF = invFreq[lane];\n"
  "\n"
  "    for (uint r = 0u; r < 4u; r++) {\n"
  "        uint m = sg * 4u + r;\n"
  "        uint b = q0 + m;\n"
  "        if (b < P.B) {\n"
  "            device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;\n"
  "            float v[8];\n"
  "            float ss = 0.0f;\n"
  "            #pragma unroll\n"
  "            for (uint k = 0u; k < 8u; k++) {\n"
  "                float x = qSrc[lane + k * 32u];\n"
  "                v[k] = x;\n"
  "                ss += x * x;\n"
  "            }\n"
  "            ss = simd_sum(ss);\n"
  "            float inv = rsqrt(ss / 256.0f + M_RMS_EPS);\n"
  "            float L = v[0] * inv * qn[0];\n"
  "            float R = v[1] * inv * qn[1];\n"
  "            float c, sn;\n"
  "            if (P.pad0 != 0u) {\n"
  "                uint to = (P.basePos + b) * 32u + lane;\n"
  "                c = ropeTab[to];\n"
  "                sn = ropeTab[P.maxCtx * 32u + to];\n"
  "            } else {\n"
  "                float ang = float(P.basePos + b) * invF;\n"
  "                c = cos(ang); sn = sin(ang);\n"
  "            }\n"
  "            sQ[m * 256u + lane]       = half((L * c - R * sn) * M_ATTN_INV_SQRT_HD);\n"
  "            sQ[m * 256u + lane + 32u] = half((R * c + L * sn) * M_ATTN_INV_SQRT_HD);\n"
  "            #pragma unroll\n"
  "            for (uint k = 2u; k < 8u; k++) {\n"
  "                sQ[m * 256u + lane + k * 32u] = half(v[k] * inv * qn[k] * M_ATTN_INV_SQRT_HD);\n"
  "            }\n"
  "        } else {\n"
  "            #pragma unroll\n"
  "            for (uint k = 0u; k < 8u; k++) sQ[m * 256u + lane + k * 32u] = half(0.0h);\n"
  "        }\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    simdgroup_float8x8 oAcc0[8], oAcc1[8];\n"
  "    #pragma unroll\n"
  "    for (uint c = 0u; c < 8u; c++) {\n"
  "        oAcc0[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        oAcc1[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    }\n"
  "    float runMax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };\n"
  "    float runSum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };\n"
  "\n"
  "    uint maxB = (q0 + 15u < P.B) ? (q0 + 15u) : (P.B - 1u);\n"
  "    uint totalSpan = P.basePos + maxB + 1u;\n"
  "    uint nOff = sg * 8u;\n"
  "    uint dOff = sg * 64u;\n"
  "\n"
  "    for (uint p0 = 0u; p0 < totalSpan; p0 += 32u) {\n"
  "        uint tLen = min(32u, totalSpan - p0);\n"
  "\n"
  "        // Phase A1: Coalesced load K[p0..p0+31, 0..255] -> sKV (8 uint4s/thread)\n"
  "#if M_KV_INT8\n"
  "        #pragma unroll\n"
  "        for (uint t = 0u; t < 4u; t++) {\n"
  "            uint idx = tid + t * 128u;\n"
  "            uint j = idx >> 4;\n"
  "            uint d16 = idx & 15u;\n"
  "            uint4 pk = (j < tLen)\n"
  "                ? ((device const uint4 *)(Kcache + kvBase + (ulong)(p0 + j) * 256u))[d16]\n"
  "                : uint4(0u);\n"
  "            half hsc = half((j < tLen) ? KV_SC(KScale, kh, p0 + j, P.maxCtx) : 0.0f);\n"
  "            threadgroup half4 *dst = (threadgroup half4 *)(sKV + (ulong)j * 256u + d16 * 16u);\n"
  "            dst[0] = half4(as_type<char4>(pk.x)) * hsc;\n"
  "            dst[1] = half4(as_type<char4>(pk.y)) * hsc;\n"
  "            dst[2] = half4(as_type<char4>(pk.z)) * hsc;\n"
  "            dst[3] = half4(as_type<char4>(pk.w)) * hsc;\n"
  "        }\n"
  "#else\n"
  "        #pragma unroll\n"
  "        for (uint t = 0u; t < 8u; t++) {\n"
  "            uint idx = tid + t * 128u;\n"
  "            uint j = idx >> 5;\n"
  "            uint d8 = idx & 31u;\n"
  "            sKV4[idx] = (j < tLen)\n"
  "                ? ((device const uint4 *)(Kcache + kvBase + (ulong)(p0 + j) * 256u))[d8]\n"
  "                : uint4(0u);\n"
  "        }\n"
  "#endif\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        // Phase A2: S[16, 32] = sQ[16, 256] @ sKV[32, 256]^T via hardware MMA\n"
  "        simdgroup_float8x8 sAcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        simdgroup_float8x8 sAcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "        #pragma unroll\n"
  "        for (uint d = 0u; d < 256u; d += 8u) {\n"
  "            simdgroup_half8x8 q0m, q1m, km;\n"
  "            simdgroup_load(q0m, sQ + d, 256);\n"
  "            simdgroup_load(q1m, sQ + 8u * 256u + d, 256);\n"
  "            simdgroup_load(km,  sKV + nOff * 256u + d, 256, ulong2(0, 0), true);\n"
  "            simdgroup_multiply_accumulate(sAcc0, q0m, km, sAcc0);\n"
  "            simdgroup_multiply_accumulate(sAcc1, q1m, km, sAcc1);\n"
  "        }\n"
  "        simdgroup_store(sAcc0, sS + nOff, 32);\n"
  "        simdgroup_store(sAcc1, sS + 8u * 32u + nOff, 32);\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        // Phase B: Causal mask + online softmax (4 rows/SG, 32 lanes = 32 keys)\n"
  "        #pragma unroll\n"
  "        for (uint r = 0u; r < 4u; r++) {\n"
  "            uint m = sg * 4u + r;\n"
  "            uint b = q0 + m;\n"
  "            bool valid = (b < P.B) && (lane < tLen) && ((p0 + lane) <= (P.basePos + b));\n"
  "            float sc = valid ? sS[m * 32u + lane] : -1e30f;\n"
  "            float tileMax = simd_max(sc);\n"
  "            float newMax = max(runMax[r], tileMax);\n"
  "            float rescale = (runSum[r] > 0.0f)\n"
  "                ? ((newMax == runMax[r]) ? 1.0f : fast_exp_m4(runMax[r] - newMax, P.useM4))\n"
  "                : 0.0f;\n"
  "            float w = (valid && sc > -1e20f) ? fast_exp_m4(sc - newMax, P.useM4) : 0.0f;\n"
  "            float tileSum = simd_sum(w);\n"
  "            runSum[r] = runSum[r] * rescale + tileSum;\n"
  "            runMax[r] = newMax;\n"
  "            sP[m * 32u + lane] = half(w);\n"
  "            if (lane == 0u) {\n"
  "                uint hIdx = m >> 3;\n"
  "                uint lRow = m & 7u;\n"
  "                sD[hIdx][lRow * 8u + lRow] = rescale;\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        // Phase C: Load V[p0..p0+31, 0..255] -> sKV while rescaling oAcc\n"
  "#if M_KV_INT8\n"
  "        #pragma unroll\n"
  "        for (uint t = 0u; t < 4u; t++) {\n"
  "            uint idx = tid + t * 128u;\n"
  "            uint j = idx >> 4;\n"
  "            uint d16 = idx & 15u;\n"
  "            uint4 pv = (j < tLen)\n"
  "                ? ((device const uint4 *)(Vcache + kvBase + (ulong)(p0 + j) * 256u))[d16]\n"
  "                : uint4(0u);\n"
  "            half hsc = half((j < tLen) ? KV_SC(VScale, kh, p0 + j, P.maxCtx) : 0.0f);\n"
  "            threadgroup half4 *dst = (threadgroup half4 *)(sKV + (ulong)j * 256u + d16 * 16u);\n"
  "            dst[0] = half4(as_type<char4>(pv.x)) * hsc;\n"
  "            dst[1] = half4(as_type<char4>(pv.y)) * hsc;\n"
  "            dst[2] = half4(as_type<char4>(pv.z)) * hsc;\n"
  "            dst[3] = half4(as_type<char4>(pv.w)) * hsc;\n"
  "        }\n"
  "#else\n"
  "        #pragma unroll\n"
  "        for (uint t = 0u; t < 8u; t++) {\n"
  "            uint idx = tid + t * 128u;\n"
  "            uint j = idx >> 5;\n"
  "            uint d8 = idx & 31u;\n"
  "            sKV4[idx] = (j < tLen)\n"
  "                ? ((device const uint4 *)(Vcache + kvBase + (ulong)(p0 + j) * 256u))[d8]\n"
  "                : uint4(0u);\n"
  "        }\n"
  "#endif\n"
  "        if (p0 > 0u) {\n"
  "            simdgroup_float8x8 d0, d1;\n"
  "            simdgroup_load(d0, sD[0], 8);\n"
  "            simdgroup_load(d1, sD[1], 8);\n"
  "            #pragma unroll\n"
  "            for (uint c = 0u; c < 8u; c++) {\n"
  "                simdgroup_multiply(oAcc0[c], d0, oAcc0[c]);\n"
  "                simdgroup_multiply(oAcc1[c], d1, oAcc1[c]);\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        // oAcc += sP[16, 32] @ sKV[32, 256] via hardware MMA\n"
  "        #pragma unroll\n"
  "        for (uint j = 0u; j < 32u; j += 8u) {\n"
  "            simdgroup_half8x8 p0m, p1m;\n"
  "            simdgroup_load(p0m, sP + j, 32);\n"
  "            simdgroup_load(p1m, sP + 8u * 32u + j, 32);\n"
  "            #pragma unroll\n"
  "            for (uint c = 0u; c < 8u; c++) {\n"
  "                simdgroup_half8x8 vm;\n"
  "                simdgroup_load(vm, sKV + j * 256u + dOff + c * 8u, 256);\n"
  "                simdgroup_multiply_accumulate(oAcc0[c], p0m, vm, oAcc0[c]);\n"
  "                simdgroup_multiply_accumulate(oAcc1[c], p1m, vm, oAcc1[c]);\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    // Epilogue: store sInvSum + oAcc -> sKVf (float sO[16*256]) and apply SiLU-sigmoid gate\n"
  "    if (lane == 0u) {\n"
  "        #pragma unroll\n"
  "        for (uint r = 0u; r < 4u; r++) {\n"
  "            uint m = sg * 4u + r;\n"
  "            sInvSum[m] = (runSum[r] > 0.0f) ? (1.0f / runSum[r]) : 0.0f;\n"
  "        }\n"
  "    }\n"
  "    #pragma unroll\n"
  "    for (uint c = 0u; c < 8u; c++) {\n"
  "        simdgroup_store(oAcc0[c], sKVf + dOff + c * 8u, 256);\n"
  "        simdgroup_store(oAcc1[c], sKVf + 8u * 256u + dOff + c * 8u, 256);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    // Coalesced write to Oxt[(qh * 256 + d) * stride + b]\n"
  "    uint m = tid & 15u;\n"
  "    uint dStep = tid >> 4;\n"
  "    uint b = q0 + m;\n"
  "    if (b < P.B) {\n"
  "        float invS = sInvSum[m];\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "        device const float *gSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE + 256u;\n"
  "#endif\n"
  "        for (uint dBase = 0u; dBase < 256u; dBase += 8u) {\n"
  "            uint d = dBase + dStep;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "            Oxt[(ulong)(qh * 256u + d) * P.stride + b] =\n"
  "                half((sKVf[m * 256u + d] * invS) * fast_sig(gSrc[d], P.useM4));\n"
  "#else\n"
  "            Oxt[(ulong)(qh * 256u + d) * P.stride + b] = half(sKVf[m * 256u + d] * invS);\n"
  "#endif\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 10c. GQA-fused + FlashDecoding split-K decode attention (F5-T03 prototype).\n"
  "//      One TG handles two query heads that share a KV head, plus one contiguous slice of the\n"
  "//      logical key span. Partial online-softmax states go to Partials and are merged by\n"
  "//      attn_flash_merge_gqa2. Requires M_ATTN_GRP even (checked on the host).\n"
  "struct AttnSplitP {\n"
  "    uint basePos, maxCtx, B, stride;\n"
  "    uint useM4, splitPos, linearCausal, pad0;\n"
  "    uint depth[8];\n"
  "    uint ancMask[8];\n"
  "    uint split;   // number of splits (1..8)\n"
  "    uint flags;   // bit0 = AOT qNorm (pre-scaled by inv_sqrt(headDim))\n"
  "};\n"
  "\n"
  "#define ATTN_SPLIT_STRIDE 516u /* m0, l0, m1, l1, o0[256], o1[256] */\n"
  "\n"
  "kernel void attn_flash_tree_gqa2_split(\n"
  "    device const float *Qpacked [[buffer(0)]],\n"
  "    device const float *qNorm [[buffer(1)]],\n"
  "    constant float     *invFreq [[buffer(2)]],\n"
  "    device const kv_t  *Kcache [[buffer(3)]],\n"
  "    device const kv_t  *Vcache [[buffer(4)]],\n"
  "    device float       *Partials [[buffer(5)]],\n"
  "    constant AttnSplitP &P [[buffer(6)]],\n"
  "    device const float *ropeTab [[buffer(7)]],\n"
  "    device const float *KScale [[buffer(8)]],\n"
  "    device const float *VScale [[buffer(9)]],\n"
  "    uint3 gid [[threadgroup_position_in_grid]], // x = pair, y = b, z = split\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sQ0[256], sQ1[256], sQn[256];\n"
  "    threadgroup float sSum[16], sMax0[8], sMax1[8];\n"
  "    threadgroup float sSc0[64], sSc1[64];\n"
  "    uint pair = gid.x, b = gid.y, sp = gid.z;\n"
  "    uint qh0 = pair * 2u;\n"
  "    uint kh = qh0 / M_ATTN_GRP;\n"
  "    device const float *qSrc0 = Qpacked + (ulong)b * M_ATTN_QPACK + qh0 * ATTN_Q_HEAD_STRIDE;\n"
  "    device const float *qSrc1 = qSrc0 + ATTN_Q_HEAD_STRIDE;\n"
  "\n"
  "    sQn[tid] = qNorm[tid];\n"
  "    float qv0 = qSrc0[tid], qv1 = qSrc1[tid];\n"
  "    float ss0 = simd_sum(qv0 * qv0), ss1 = simd_sum(qv1 * qv1);\n"
  "    if (lane == 0u) { sSum[sg] = ss0; sSum[8u + sg] = ss1; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot0 = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float tot1 = sSum[8]+sSum[9]+sSum[10]+sSum[11]+sSum[12]+sSum[13]+sSum[14]+sSum[15];\n"
  "    float inv0 = rsqrt(tot0 / 256.0f + M_RMS_EPS);\n"
  "    float inv1 = rsqrt(tot1 / 256.0f + M_RMS_EPS);\n"
  "    sQ0[tid] = qv0 * inv0 * sQn[tid];\n"
  "    sQ1[tid] = qv1 * inv1 * sQn[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = ropePos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(ropePos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L0 = sQ0[tid], R0 = sQ0[tid + 32u];\n"
  "        sQ0[tid] = L0 * c - R0 * sn;\n"
  "        sQ0[tid + 32u] = R0 * c + L0 * sn;\n"
  "        float L1 = sQ1[tid], R1 = sQ1[tid + 32u];\n"
  "        sQ1[tid] = L1 * c - R1 * sn;\n"
  "        sQ1[tid + 32u] = R1 * c + L1 * sn;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint nodeDepth = P.linearCausal ? b : P.depth[b];\n"
  "    uint totalSpan = P.basePos + nodeDepth + 1u;\n"
  "    uint physOf[8];\n"
  "    for (uint k = 0u; k < 8u; k++) physOf[k] = k;\n"
  "    if (P.linearCausal == 0u) {\n"
  "        uint mask = P.ancMask[b];\n"
  "        for (uint j = 0u; j < P.B; j++) {\n"
  "            if (((mask >> j) & 1u) != 0u) physOf[P.depth[j] & 7u] = j;\n"
  "        }\n"
  "    }\n"
  "    ulong kvBase = (ulong)kh * P.maxCtx * 256u;\n"
  "    const bool aot = (P.flags & 1u) != 0u;\n"
  "\n"
  "    // Split the tile range; empty splits still publish a neutral state for the merge.\n"
  "    uint tileCount = (totalSpan + 63u) / 64u;\n"
  "    uint tilesPer = (tileCount + P.split - 1u) / P.split;\n"
  "    uint t0 = sp * tilesPer;\n"
  "    uint t1 = min(tileCount, t0 + tilesPer);\n"
  "\n"
  "    float runMax0 = -1e30f, runMax1 = -1e30f;\n"
  "    float runSum0 = 0.0f, runSum1 = 0.0f;\n"
  "    float acc0 = 0.0f, acc1 = 0.0f;\n"
  "\n"
  "    for (uint t = t0; t < t1; t++) {\n"
  "        uint p0 = t * 64u;\n"
  "        uint tLen = min(64u, totalSpan - p0);\n"
  "        float localMax0 = -1e30f, localMax1 = -1e30f;\n"
  "        for (uint j = sg; j < tLen; j += 8u) {\n"
  "            uint p = p0 + j;\n"
  "            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];\n"
  "            device const kv_t *kp = Kcache + kvBase + (ulong)p * 256u;\n"
  "            float ksc = KV_SC(KScale, kh, p, P.maxCtx);\n"
  "            float d0 = 0.0f, d1 = 0.0f;\n"
  "            for (uint d = lane; d < 256u; d += 32u) {\n"
  "                float kv = KV_LD(kp, d, ksc);\n"
  "                d0 += sQ0[d] * kv;\n"
  "                d1 += sQ1[d] * kv;\n"
  "            }\n"
  "            d0 = simd_sum(d0);\n"
  "            d1 = simd_sum(d1);\n"
  "            if (!aot) { d0 *= M_ATTN_INV_SQRT_HD; d1 *= M_ATTN_INV_SQRT_HD; }\n"
  "            if (lane == 0u) {\n"
  "                sSc0[j] = d0; sSc1[j] = d1;\n"
  "                if (d0 > localMax0) localMax0 = d0;\n"
  "                if (d1 > localMax1) localMax1 = d1;\n"
  "            }\n"
  "        }\n"
  "        if (lane == 0u) { sMax0[sg] = localMax0; sMax1[sg] = localMax1; }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        float tileMax0 = -1e30f, tileMax1 = -1e30f;\n"
  "        for (uint k = 0u; k < 8u; k++) {\n"
  "            if (sMax0[k] > tileMax0) tileMax0 = sMax0[k];\n"
  "            if (sMax1[k] > tileMax1) tileMax1 = sMax1[k];\n"
  "        }\n"
  "\n"
  "        float newMax0 = max(runMax0, tileMax0);\n"
  "        float newMax1 = max(runMax1, tileMax1);\n"
  "        float rescale0 = (runSum0 > 0.0f) ? ((newMax0 == runMax0) ? 1.0f : fast_exp_m4(runMax0 - newMax0, P.useM4)) : 0.0f;\n"
  "        float rescale1 = (runSum1 > 0.0f) ? ((newMax1 == runMax1) ? 1.0f : fast_exp_m4(runMax1 - newMax1, P.useM4)) : 0.0f;\n"
  "        acc0 *= rescale0; runSum0 *= rescale0; runMax0 = newMax0;\n"
  "        acc1 *= rescale1; runSum1 *= rescale1; runMax1 = newMax1;\n"
  "\n"
  "        if (tid < tLen) {\n"
  "            float sc0 = sSc0[tid], sc1 = sSc1[tid];\n"
  "            sSc0[tid] = (sc0 > -1e20f) ? fast_exp_m4(sc0 - runMax0, P.useM4) : 0.0f;\n"
  "            sSc1[tid] = (sc1 > -1e20f) ? fast_exp_m4(sc1 - runMax1, P.useM4) : 0.0f;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float tileSum0 = 0.0f, tileSum1 = 0.0f;\n"
  "        for (uint j = 0u; j < tLen; j++) {\n"
  "            float w0 = sSc0[j], w1 = sSc1[j];\n"
  "            uint p = p0 + j;\n"
  "            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];\n"
  "            tileSum0 += w0; tileSum1 += w1;\n"
  "            if (w0 > 0.0f || w1 > 0.0f) {\n"
  "                float v = KV_LD(Vcache, kvBase + (ulong)p * 256u + tid, KV_SC(VScale, kh, p, P.maxCtx));\n"
  "                if (w0 > 0.0f) acc0 += w0 * v;\n"
  "                if (w1 > 0.0f) acc1 += w1 * v;\n"
  "            }\n"
  "        }\n"
  "        runSum0 += tileSum0;\n"
  "        runSum1 += tileSum1;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    device float *dst = Partials + (((ulong)pair * P.B + b) * P.split + sp) * ATTN_SPLIT_STRIDE;\n"
  "    if (tid == 0u) { dst[0] = runMax0; dst[1] = runSum0; dst[2] = runMax1; dst[3] = runSum1; }\n"
  "    dst[4u + tid] = acc0;\n"
  "    dst[4u + 256u + tid] = acc1;\n"
  "}\n"
  "\n"
  "kernel void attn_flash_merge_gqa2(\n"
  "    device const float *Qpacked [[buffer(0)]],\n"
  "    device const float *Partials [[buffer(1)]],\n"
  "    device half        *Oxt [[buffer(2)]],\n"
  "    constant AttnSplitP &P [[buffer(3)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]], // x = pair, y = b\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    uint pair = gid.x, b = gid.y;\n"
  "    uint qh0 = pair * 2u;\n"
  "    device const float *base = Partials + (((ulong)pair * P.B + b) * P.split) * ATTN_SPLIT_STRIDE;\n"
  "    uint best0 = 0u, best1 = 0u;\n"
  "    float m0 = -1e30f, m1 = -1e30f;\n"
  "    for (uint s = 0u; s < P.split; s++) {\n"
  "        device const float *p = base + s * ATTN_SPLIT_STRIDE;\n"
  "        if (p[0] > m0) { m0 = p[0]; best0 = s; }\n"
  "        if (p[2] > m1) { m1 = p[2]; best1 = s; }\n"
  "    }\n"
  "    float l0 = 0.0f, l1 = 0.0f, o0 = 0.0f, o1 = 0.0f;\n"
  "    for (uint s = 0u; s < P.split; s++) {\n"
  "        device const float *p = base + s * ATTN_SPLIT_STRIDE;\n"
  "        float w0 = (s == best0) ? 1.0f : fast_exp_m4(p[0] - m0, P.useM4);\n"
  "        float w1 = (s == best1) ? 1.0f : fast_exp_m4(p[2] - m1, P.useM4);\n"
  "        if (p[1] > 0.0f) { l0 += p[1] * w0; o0 += p[4u + tid] * w0; }\n"
  "        if (p[3] > 0.0f) { l1 += p[3] * w1; o1 += p[4u + 256u + tid] * w1; }\n"
  "    }\n"
  "    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;\n"
  "    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    device const float *g0 = Qpacked + (ulong)b * M_ATTN_QPACK + qh0 * ATTN_Q_HEAD_STRIDE + 256u;\n"
  "    device const float *g1 = g0 + ATTN_Q_HEAD_STRIDE;\n"
  "    Oxt[(ulong)(qh0 * 256u + tid) * P.stride + b] = half((o0 * inv0) * fast_sig(g0[tid], P.useM4));\n"
  "    Oxt[(ulong)((qh0 + 1u) * 256u + tid) * P.stride + b] = half((o1 * inv1) * fast_sig(g1[tid], P.useM4));\n"
  "#else\n"
  "    Oxt[(ulong)(qh0 * 256u + tid) * P.stride + b] = half(o0 * inv0);\n"
  "    Oxt[(ulong)((qh0 + 1u) * 256u + tid) * P.stride + b] = half(o1 * inv1);\n"
  "#endif\n"
  "}\n"
  "\n"
  "\n"
  "// 10b. MTP Dual-Track KV Prep & Flash (b=0 -> KcacheMain, b=1 -> KcacheAlt reading prefix < splitPos from Main!)\n"
  "kernel void attn_prep_kv_mtp2(\n"
  "    device const float *Kraw [[buffer(0)]],\n"
  "    device const float *Vraw [[buffer(1)]],\n"
  "    device const float *kNorm [[buffer(2)]],\n"
  "    constant float     *invFreq [[buffer(3)]],\n"
  "    device kv_t        *Kmain [[buffer(4)]],\n"
  "    device kv_t        *Vmain [[buffer(5)]],\n"
  "    device kv_t        *Kalt [[buffer(6)]],\n"
  "    device kv_t        *Valt [[buffer(7)]],\n"
  "    constant AttnTreeP &P [[buffer(8)]],\n"
  "    device const float *ropeTab [[buffer(9)]],\n"
  "    device float       *KScaleMain [[buffer(10)]],\n"
  "    device float       *VScaleMain [[buffer(11)]],\n"
  "    device float       *KScaleAlt [[buffer(12)]],\n"
  "    device float       *VScaleAlt [[buffer(13)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[256], sSum[8];\n"
  "    threadgroup float sAmaxK[8], sAmaxV[8], sScale[2];\n"
  "    uint kh = gid.x, b = gid.y;\n"
  "    device const float *ks = Kraw + (ulong)b * M_ATTN_KVS + kh * 256u;\n"
  "    device const float *vs = Vraw + (ulong)b * M_ATTN_KVS + kh * 256u;\n"
  "    float v = ks[tid];\n"
  "    float ss = simd_sum(v * v);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);\n"
  "    sBuf[tid] = v * inv * kNorm[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint pos = P.basePos;\n"
  "    device kv_t *Kc = (b == 0u) ? Kmain : Kalt;\n"
  "    device kv_t *Vc = (b == 0u) ? Vmain : Valt;\n"
  "    ulong dstOff = ((ulong)kh * P.maxCtx + pos) * 256u;\n"
  "#if M_KV_INT8\n"
  "    float kf;\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = pos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(pos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        kf = sBuf[tid] * c - sBuf[tid + 32u] * sn;\n"
  "    } else if (tid < 64u) {\n"
  "        uint d = tid - 32u;\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = pos * 32u + d;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(pos) * invFreq[d];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        kf = sBuf[tid] * c + sBuf[tid - 32u] * sn;\n"
  "    } else {\n"
  "        kf = sBuf[tid];\n"
  "    }\n"
  "    float vf = vs[tid];\n"
  "    float ak = simd_max(fabs(kf));\n"
  "    float av = simd_max(fabs(vf));\n"
  "    if (lane == 0u) { sAmaxK[sg] = ak; sAmaxV[sg] = av; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float mk = 0.0f, mv = 0.0f;\n"
  "        for (uint k = 0u; k < 8u; k++) {\n"
  "            if (sAmaxK[k] > mk) mk = sAmaxK[k];\n"
  "            if (sAmaxV[k] > mv) mv = sAmaxV[k];\n"
  "        }\n"
  "        sScale[0] = max(mk / 127.0f, 1e-9f);\n"
  "        sScale[1] = max(mv / 127.0f, 1e-9f);\n"
  "        device float *ksc = (b == 0u) ? KScaleMain : KScaleAlt;\n"
  "        device float *vsc = (b == 0u) ? VScaleMain : VScaleAlt;\n"
  "        ksc[(ulong)kh * P.maxCtx + pos] = sScale[0];\n"
  "        vsc[(ulong)kh * P.maxCtx + pos] = sScale[1];\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    KV_ST(Kc, dstOff + tid, sScale[0], kf);\n"
  "    KV_ST(Vc, dstOff + tid, sScale[1], vf);\n"
  "#else\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = pos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(pos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L = sBuf[tid], R = sBuf[tid + 32u];\n"
  "        Kc[dstOff + tid]       = half(L * c - R * sn);\n"
  "        Kc[dstOff + tid + 32u] = half(R * c + L * sn);\n"
  "    } else if (tid >= 64u) {\n"
  "        Kc[dstOff + tid] = half(sBuf[tid]);\n"
  "    }\n"
  "    Vc[dstOff + tid] = half(vs[tid]);\n"
  "    (void)sAmaxK; (void)sAmaxV; (void)sScale;\n"
  "#endif\n"
  "}\n"
  "\n"
  "kernel void attn_flash_mtp2(\n"
  "    device const float *Qpacked [[buffer(0)]],\n"
  "    device const float *qNorm [[buffer(1)]],\n"
  "    constant float     *invFreq [[buffer(2)]],\n"
  "    device const kv_t  *Kmain [[buffer(3)]],\n"
  "    device const kv_t  *Vmain [[buffer(4)]],\n"
  "    device const kv_t  *Kalt [[buffer(5)]],\n"
  "    device const kv_t  *Valt [[buffer(6)]],\n"
  "    device half        *Oxt [[buffer(7)]],\n"
  "    constant AttnTreeP &P [[buffer(8)]],\n"
  "    device const float *ropeTab [[buffer(9)]],\n"
  "    device const float *KScaleMain [[buffer(10)]],\n"
  "    device const float *VScaleMain [[buffer(11)]],\n"
  "    device const float *KScaleAlt [[buffer(12)]],\n"
  "    device const float *VScaleAlt [[buffer(13)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sQ[256], sSum[8], sMax[8];\n"
  "    threadgroup float sTileScores[64];\n"
  "    uint qh = gid.x, b = gid.y;\n"
  "    uint kh = qh / M_ATTN_GRP;\n"
  "    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    device const float *gSrc = qSrc + 256u;\n"
  "#endif\n"
  "\n"
  "    float qv = qSrc[tid];\n"
  "    float ss = simd_sum(qv * qv);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);\n"
  "    sQ[tid] = qv * inv * qNorm[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint pos = P.basePos;\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = pos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(pos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L = sQ[tid], R = sQ[tid + 32u];\n"
  "        sQ[tid] = L * c - R * sn;\n"
  "        sQ[tid + 32u] = R * c + L * sn;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint seqLen = pos + 1u;\n"
  "    ulong kvBase = (ulong)kh * P.maxCtx * 256u;\n"
  "    const float scale = M_ATTN_INV_SQRT_HD;\n"
  "\n"
  "    float runMax = -1e30f;\n"
  "    float runSum = 0.0f;\n"
  "    float acc = 0.0f;\n"
  "\n"
  "    for (uint p0 = 0u; p0 < seqLen; p0 += 64u) {\n"
  "        uint tLen = min(64u, seqLen - p0);\n"
  "        float localMax = -1e30f;\n"
  "        for (uint j = sg; j < tLen; j += 8u) {\n"
  "            uint p = p0 + j;\n"
  "            bool alt = (b == 1u && p >= P.splitPos);\n"
  "            device const kv_t *Kc = alt ? Kalt : Kmain;\n"
  "            device const kv_t *kp = Kc + kvBase + (ulong)p * 256u;\n"
  "            float ksc = alt ? KV_SC(KScaleAlt, kh, p, P.maxCtx) : KV_SC(KScaleMain, kh, p, P.maxCtx);\n"
  "            float dotv = 0.0f;\n"
  "            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);\n"
  "            dotv = simd_sum(dotv) * scale;\n"
  "            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }\n"
  "        }\n"
  "        if (lane == 0u) sMax[sg] = localMax;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        float tileMax = -1e30f;\n"
  "        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];\n"
  "\n"
  "        float newMax = max(runMax, tileMax);\n"
  "        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;\n"
  "        acc *= rescale;\n"
  "        runSum *= rescale;\n"
  "        runMax = newMax;\n"
  "\n"
  "        if (tid < tLen) {\n"
  "            sTileScores[tid] = fast_exp_m4(sTileScores[tid] - runMax, P.useM4);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float tileSum = 0.0f;\n"
  "        for (uint j = 0u; j < tLen; j++) {\n"
  "            uint p = p0 + j;\n"
  "            float w = sTileScores[j];\n"
  "            tileSum += w;\n"
  "            bool altv = (b == 1u && p >= P.splitPos);\n"
  "            device const kv_t *Vc = altv ? Valt : Vmain;\n"
  "            acc += w * KV_LD(Vc, kvBase + (ulong)p * 256u + tid,\n"
  "                             altv ? KV_SC(VScaleAlt, kh, p, P.maxCtx) : KV_SC(VScaleMain, kh, p, P.maxCtx));\n"
  "        }\n"
  "        runSum += tileSum;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));\n"
  "#else\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);\n"
  "#endif\n"
  "}\n"
  "\n"
  "kernel void attn_flash_mtp2_aot(\n"
  "    device const float *Qpacked [[buffer(0)]],\n"
  "    device const float *qNorm [[buffer(1)]],\n"
  "    constant float     *invFreq [[buffer(2)]],\n"
  "    device const kv_t  *Kmain [[buffer(3)]],\n"
  "    device const kv_t  *Vmain [[buffer(4)]],\n"
  "    device const kv_t  *Kalt [[buffer(5)]],\n"
  "    device const kv_t  *Valt [[buffer(6)]],\n"
  "    device half        *Oxt [[buffer(7)]],\n"
  "    constant AttnTreeP &P [[buffer(8)]],\n"
  "    device const float *ropeTab [[buffer(9)]],\n"
  "    device const float *KScaleMain [[buffer(10)]],\n"
  "    device const float *VScaleMain [[buffer(11)]],\n"
  "    device const float *KScaleAlt [[buffer(12)]],\n"
  "    device const float *VScaleAlt [[buffer(13)]],\n"
  "    uint2 gid [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sQ[256], sSum[8], sMax[8];\n"
  "    threadgroup float sTileScores[64];\n"
  "    uint qh = gid.x, b = gid.y;\n"
  "    uint kh = qh / M_ATTN_GRP;\n"
  "    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    device const float *gSrc = qSrc + 256u;\n"
  "#endif\n"
  "\n"
  "    float qv = qSrc[tid];\n"
  "    float ss = simd_sum(qv * qv);\n"
  "    if (lane == 0u) sSum[sg] = ss;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];\n"
  "    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);\n"
  "    sQ[tid] = qv * inv * qNorm[tid];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint pos = P.basePos;\n"
  "    if (tid < 32u) {\n"
  "        float c, sn;\n"
  "        if (P.pad0 != 0u) {\n"
  "            uint to = pos * 32u + tid;\n"
  "            c = ropeTab[to];\n"
  "            sn = ropeTab[P.maxCtx * 32u + to];\n"
  "        } else {\n"
  "            float ang = float(pos) * invFreq[tid];\n"
  "            c = cos(ang); sn = sin(ang);\n"
  "        }\n"
  "        float L = sQ[tid], R = sQ[tid + 32u];\n"
  "        sQ[tid] = L * c - R * sn;\n"
  "        sQ[tid + 32u] = R * c + L * sn;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "    uint seqLen = pos + 1u;\n"
  "    ulong kvBase = (ulong)kh * P.maxCtx * 256u;\n"
  "\n"
  "    float runMax = -1e30f;\n"
  "    float runSum = 0.0f;\n"
  "    float acc = 0.0f;\n"
  "\n"
  "    for (uint p0 = 0u; p0 < seqLen; p0 += 64u) {\n"
  "        uint tLen = min(64u, seqLen - p0);\n"
  "        float localMax = -1e30f;\n"
  "        for (uint j = sg; j < tLen; j += 8u) {\n"
  "            uint p = p0 + j;\n"
  "            bool alt = (b == 1u && p >= P.splitPos);\n"
  "            device const kv_t *Kc = alt ? Kalt : Kmain;\n"
  "            device const kv_t *kp = Kc + kvBase + (ulong)p * 256u;\n"
  "            float ksc = alt ? KV_SC(KScaleAlt, kh, p, P.maxCtx) : KV_SC(KScaleMain, kh, p, P.maxCtx);\n"
  "            float dotv = 0.0f;\n"
  "            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);\n"
  "            dotv = simd_sum(dotv); // AOT 0-ULP: qNorm pre-scaled by inv_sqrt(headDim)\n"
  "            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }\n"
  "        }\n"
  "        if (lane == 0u) sMax[sg] = localMax;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        float tileMax = -1e30f;\n"
  "        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];\n"
  "\n"
  "        float newMax = max(runMax, tileMax);\n"
  "        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;\n"
  "        acc *= rescale;\n"
  "        runSum *= rescale;\n"
  "        runMax = newMax;\n"
  "\n"
  "        if (tid < tLen) {\n"
  "            sTileScores[tid] = fast_exp_m4(sTileScores[tid] - runMax, P.useM4);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        float tileSum = 0.0f;\n"
  "        for (uint j = 0u; j < tLen; j++) {\n"
  "            uint p = p0 + j;\n"
  "            float w = sTileScores[j];\n"
  "            tileSum += w;\n"
  "            bool altv = (b == 1u && p >= P.splitPos);\n"
  "            device const kv_t *Vc = altv ? Valt : Vmain;\n"
  "            acc += w * KV_LD(Vc, kvBase + (ulong)p * 256u + tid,\n"
  "                             altv ? KV_SC(VScaleAlt, kh, p, P.maxCtx) : KV_SC(VScaleMain, kh, p, P.maxCtx));\n"
  "        }\n"
  "        runSum += tileSum;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "\n"
  "    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;\n"
  "#if M_ATTN_OUTPUT_GATE\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));\n"
  "#else\n"
  "    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);\n"
  "#endif\n"
  "}\n"
  "\n"
  "// =========================================================================\n"
  "// 11. EXACT INT8 lm_head (1.27 GB, ZERO cluster miss!) + SHARED MIPS K=16..64!\n"
  "// =========================================================================\n"
  "// Ordering used by every reduction below: higher score first, ties go to the lower index\n"
  "// (or token id), so the winner does not depend on thread layout or batch size.\n"
  "inline bool ranks_before(float v, uint i, float bv, uint bi) {\n"
  "    return v > bv || (v == bv && i < bi);\n"
  "}\n"
  "\n"
  "// 11a. Exact INT8 lm_head, 8x8 MMA, for B=1..8 reading XT[5120, stride]. B=1 uses this kernel too, so\n"
  "//      every batch size shares one accumulation order.\n"
  "struct LmP { uint B; uint stride; };\n"
  "kernel void exact_lmhead_i8_mma_xt(\n"
  "    device const uint4 *W   [[buffer(0)]],\n"
  "    device const float *Sc  [[buffer(1)]],\n"
  "    device const half  *XT  [[buffer(2)]], // [M_HIDDEN, stride]\n"
  "    device float       *Out [[buffer(3)]], // [B, M_VOCAB]\n"
  "    constant LmP       &P   [[buffer(4)]],\n"
  "    uint tg  [[threadgroup_position_in_grid]],\n"
  "    uint sg  [[simdgroup_index_in_threadgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    // 9 KB shmem (3 TGs/core): sW[64*64]=8KB + sX[64*8]=1KB; sW reused as sO[64*8]=2KB\n"
  "    threadgroup float sBuf[2304];\n"
  "    threadgroup half  *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "\n"
  "    uint rBase = tg * 64u;\n"
  "    uint wr = tid >> 1;\n"
  "    uint wc = tid & 1u;\n"
  "    bool validR = (rBase + wr) < M_VOCAB;\n"
  "    device const uint4 *rowW = W + (ulong)(rBase + wr) * (M_HIDDEN / 16u) + wc * 2u;\n"
  "    uint st = P.stride;\n"
  "\n"
  "    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "\n"
  "    uint4 pk0 = validR ? rowW[0] : uint4(0u);\n"
  "    uint4 pk1 = validR ? rowW[1] : uint4(0u);\n"
  "\n"
  "    for (uint k0 = 0u; k0 < M_HIDDEN; k0 += 64u) {\n"
  "        threadgroup half4 *dst = (threadgroup half4 *)(sW + wr * 64u + wc * 32u);\n"
  "        dst[0] = half4(as_type<char4>(pk0.x));\n"
  "        dst[1] = half4(as_type<char4>(pk0.y));\n"
  "        dst[2] = half4(as_type<char4>(pk0.z));\n"
  "        dst[3] = half4(as_type<char4>(pk0.w));\n"
  "        dst[4] = half4(as_type<char4>(pk1.x));\n"
  "        dst[5] = half4(as_type<char4>(pk1.y));\n"
  "        dst[6] = half4(as_type<char4>(pk1.z));\n"
  "        dst[7] = half4(as_type<char4>(pk1.w));\n"
  "\n"
  "        if (st == 4u) {\n"
  "            uint kLocal = tid >> 1;\n"
  "            uint halfSide = tid & 1u;\n"
  "            half4 xv = (halfSide == 0u)\n"
  "                ? ((device const half4 *)XT)[(ulong)(k0 + kLocal)]\n"
  "                : half4(0.0h);\n"
  "            if (halfSide == 0u && P.B < 4u) {\n"
  "                if (P.B <= 1u) xv.y = half(0.0h);\n"
  "                if (P.B <= 2u) xv.z = half(0.0h);\n"
  "                if (P.B <= 3u) xv.w = half(0.0h);\n"
  "            }\n"
  "            ((threadgroup half4 *)sX)[tid] = xv;\n"
  "        } else if (st == 8u && P.B == 8u) {\n"
  "            uint kLocal = tid >> 1;\n"
  "            uint halfSide = tid & 1u;\n"
  "            ((threadgroup half4 *)sX)[tid] = ((device const half4 *)XT)[(ulong)(k0 + kLocal) * 2u + halfSide];\n"
  "        } else {\n"
  "            #pragma unroll\n"
  "            for (uint t = 0u; t < 4u; t++) {\n"
  "                uint idx = tid + t * 128u;\n"
  "                uint kLocal = idx >> 3;\n"
  "                uint bIdx   = idx & 7u;\n"
  "                sX[idx] = (bIdx < P.B) ? XT[(ulong)(k0 + kLocal) * st + bIdx] : half(0.0h);\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "\n"
  "        uint nextK = k0 + 64u;\n"
  "        if (nextK < M_HIDDEN && validR) {\n"
  "            device const uint4 *nRow = rowW + (nextK >> 4);\n"
  "            pk0 = nRow[0];\n"
  "            pk1 = nRow[1];\n"
  "        }\n"
  "\n"
  "        #pragma unroll\n"
  "        for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "            simdgroup_half8x8 a0, a1, bMat;\n"
  "            simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);\n"
  "            simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);\n"
  "            simdgroup_load(bMat, sX + kk * 8u, 8);\n"
  "            simdgroup_multiply_accumulate(acc0, a0, bMat, acc0);\n"
  "            simdgroup_multiply_accumulate(acc1, a1, bMat, acc1);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "    simdgroup_store(acc0, sO + (sg * 16u) * 8u, 8);\n"
  "    simdgroup_store(acc1, sO + (sg * 16u + 8u) * 8u, 8);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint idx = tid; idx < 64u * 8u; idx += 128u) {\n"
  "        uint bIdx = idx >> 6;\n"
  "        uint lr   = idx & 63u;\n"
  "        if (bIdx < P.B && (rBase + lr) < M_VOCAB) {\n"
  "            Out[(ulong)bIdx * M_VOCAB + rBase + lr] = sO[lr * 8u + bIdx] * Sc[rBase + lr];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "// 11c. Batched Exact Argmax over 248320 logits (grid = (B, 1, 1), tg = 256)\n"
  "kernel void exact_argmax_batch(\n"
  "    device const float *scores [[buffer(0)]], // [B, 248320]\n"
  "    device uint        *outTok [[buffer(1)]], // [B]\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sV[256];\n"
  "    threadgroup uint  sI[256];\n"
  "    device const float *sb = scores + (ulong)b * M_VOCAB;\n"
  "    float bv = -1e30f; uint bi = 0u;\n"
  "    uint v4End = M_VOCAB & ~3u;\n"
  "    device const float4 *sb4 = (device const float4 *)sb;\n"
  "    for (uint i4 = tid; i4 < (v4End >> 2); i4 += 256u) {\n"
  "        float4 v = sb4[i4];\n"
  "        uint base = i4 << 2;\n"
  "        if (ranks_before(v.x, base,      bv, bi)) { bv = v.x; bi = base; }\n"
  "        if (ranks_before(v.y, base + 1u, bv, bi)) { bv = v.y; bi = base + 1u; }\n"
  "        if (ranks_before(v.z, base + 2u, bv, bi)) { bv = v.z; bi = base + 2u; }\n"
  "        if (ranks_before(v.w, base + 3u, bv, bi)) { bv = v.w; bi = base + 3u; }\n"
  "    }\n"
  "    for (uint i = v4End + tid; i < M_VOCAB; i += 256u) {\n"
  "        float v = sb[i];\n"
  "        if (ranks_before(v, i, bv, bi)) { bv = v; bi = i; }\n"
  "    }\n"
  "    sV[tid] = bv; sI[tid] = bi;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
  "        if (tid < s && ranks_before(sV[tid + s], sI[tid + s], sV[tid], sI[tid])) {\n"
  "            sV[tid] = sV[tid + s]; sI[tid] = sI[tid + s];\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "    if (tid == 0u) outTok[b] = sI[0];\n"
  "}\n"
  "\n"
  "// 11d. Shared-Index MIPS K=16..64 reading XT[5120, stride] + indexing directly into ExactW_INT8!\n"
  "//      ZERO extra memory! Fixed chosen[64], cStart[65]!\n"
  "struct MipsXTP { uint bIdx; uint stride; uint K; uint pad; };\n"
  "\n"
  "kernel void mips_score_fine_xt(\n"
  "    device const half4 *fineC [[buffer(0)]],\n"
  "    device const half  *XT [[buffer(1)]],\n"
  "    device float       *fScores [[buffer(2)]],\n"
  "    constant MipsXTP   &P [[buffer(3)]],\n"
  "    uint idx [[threadgroup_position_in_grid]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    device const half4 *wr = fineC + (ulong)idx * (M_HIDDEN / 4u);\n"
  "    uint st = P.stride, bi = P.bIdx;\n"
  "    float acc = 0.0f;\n"
  "    if (st == 1u) {\n"
  "        device const half4 *xh = (device const half4 *)XT;\n"
  "        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {\n"
  "            acc += dot(float4(wr[c]), float4(xh[c]));\n"
  "        }\n"
  "    } else {\n"
  "        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {\n"
  "            uint k0 = c * 4u;\n"
  "            float4 xv = float4(\n"
  "                float(XT[(ulong)k0 * st + bi]),\n"
  "                float(XT[(ulong)(k0 + 1u) * st + bi]),\n"
  "                float(XT[(ulong)(k0 + 2u) * st + bi]),\n"
  "                float(XT[(ulong)(k0 + 3u) * st + bi])\n"
  "            );\n"
  "            acc += dot(float4(wr[c]), xv);\n"
  "        }\n"
  "    }\n"
  "    acc = simd_sum(acc);\n"
  "    if (lane == 0u) fScores[idx] = acc;\n"
  "}\n"
  "\n"
  "kernel void select_top_k_64(\n"
  "    device const float *fScores [[buffer(0)]],\n"
  "    device const uint  *fineRowOffsets [[buffer(1)]],\n"
  "    device uint        *rowMap [[buffer(2)]],\n"
  "    device uint        *outRowCount [[buffer(3)]],\n"
  "    device uint        *dispatchArgs [[buffer(4)]],\n"
  "    constant uint      &K [[buffer(5)]],\n"
  "    constant uint      &rowCap [[buffer(6)]],   // rowMap capacity\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sVal[256], localSc[M_C_FINE];\n"
  "    threadgroup uint  sIdx[256], chosen[64], cStart[65];\n"
  "    for (uint i = tid; i < M_C_FINE; i += 256u) localSc[i] = fScores[i];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint k = 0; k < K; k++) {\n"
  "        float bv = -1e30f; uint bi = 0u;\n"
  "        for (uint i = tid; i < M_C_FINE; i += 256u) {\n"
  "            float v = localSc[i];\n"
  "            if (v > bv) { bv = v; bi = i; }\n"
  "        }\n"
  "        sVal[tid] = bv; sIdx[tid] = bi;\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        for (uint off = 128u; off > 0u; off >>= 1u) {\n"
  "            if (tid < off && ranks_before(sVal[tid + off], sIdx[tid + off], sVal[tid], sIdx[tid])) {\n"
  "                sVal[tid] = sVal[tid + off]; sIdx[tid] = sIdx[tid + off];\n"
  "            }\n"
  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        }\n"
  "        if (tid == 0u) { uint win = sIdx[0]; chosen[k] = win; localSc[win] = -1e30f; }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "    if (tid == 0u) {\n"
  "        uint cur = 0u;\n"
  "        for (uint k = 0; k < K; k++) {\n"
  "            cStart[k] = cur;\n"
  "            cur = min(cur + (fineRowOffsets[chosen[k] + 1u] - fineRowOffsets[chosen[k]]), rowCap);\n"
  "        }\n"
  "        cStart[K] = cur;\n"
  "        outRowCount[0] = cur;\n"
  "        dispatchArgs[0] = cur; dispatchArgs[1] = 1u; dispatchArgs[2] = 1u;\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint k = 0; k < K; k++) {\n"
  "        uint r0 = fineRowOffsets[chosen[k]], len = fineRowOffsets[chosen[k] + 1u] - r0;\n"
  "        uint dst0 = cStart[k];\n"
  "        len = min(len, cStart[k + 1u] - dst0);\n"
  "        for (uint j = tid; j < len; j += 256u) rowMap[dst0 + j] = r0 + j;\n"
  "    }\n"
  "}\n"
  "\n"
  "// Probes unique vocab rows directly inside ExactW_INT8 via tid = tokIds[rowMap[idx]]!\n"
  "kernel void mips_probe_exact_i8_xt(\n"
  "    device const char4 *ExactW [[buffer(0)]],\n"
  "    device const float *ExactSc [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],\n"
  "    device const uint  *rowMap [[buffer(3)]],\n"
  "    device const uint  *tokIds [[buffer(4)]],\n"
  "    device float       *outScores [[buffer(5)]],\n"
  "    device const uint  *nRowsBuf [[buffer(6)]],\n"
  "    constant MipsXTP   &P [[buffer(7)]],\n"
  "    uint idx [[threadgroup_position_in_grid]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (idx >= nRowsBuf[0]) return;\n"
  "    uint tok = tokIds[rowMap[idx]];\n"
  "    device const char4 *wr = ExactW + (ulong)tok * (M_HIDDEN / 4u);\n"
  "    uint st = P.stride, bi = P.bIdx;\n"
  "    float acc = 0.0f;\n"
  "    if (st == 1u) {\n"
  "        device const half4 *xh = (device const half4 *)XT;\n"
  "        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {\n"
  "            acc += dot(float4(wr[c]), float4(xh[c]));\n"
  "        }\n"
  "    } else {\n"
  "        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {\n"
  "            uint k0 = c * 4u;\n"
  "            float4 xv = float4(\n"
  "                float(XT[(ulong)k0 * st + bi]),\n"
  "                float(XT[(ulong)(k0 + 1u) * st + bi]),\n"
  "                float(XT[(ulong)(k0 + 2u) * st + bi]),\n"
  "                float(XT[(ulong)(k0 + 3u) * st + bi])\n"
  "            );\n"
  "            acc += dot(float4(wr[c]), xv);\n"
  "        }\n"
  "    }\n"
  "    acc = simd_sum(acc) * ExactSc[tok];\n"
  "    if (lane == 0u) outScores[idx] = acc;\n"
  "}\n"
  "\n"
  "// Top-2 distinct-token reduction! Outputs top1Tok, top2Tok, and margin = top1 - top2!\n"
  "struct Top2Out { uint tok1; uint tok2; float val1; float val2; };\n"
  "kernel void reduce_top2_distinct(\n"
  "    device const float *scores [[buffer(0)]],\n"
  "    device const uint  *rowMap [[buffer(1)]],\n"
  "    device const uint  *tokIds [[buffer(2)]],\n"
  "    device const uint  *nRowsBuf [[buffer(3)]],\n"
  "    device Top2Out     *outTop2 [[buffer(4)]],\n"
  "    device uint        *outTok1 [[buffer(5)]], // optional convenience write to tok slot!\n"
  "    device uint        *outTok2 [[buffer(6)]], // optional convenience write to alt slot!\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sV1[256], sV2[256];\n"
  "    threadgroup uint  sT1[256], sT2[256];\n"
  "    uint n = nRowsBuf[0];\n"
  "    float v1 = -1e30f, v2 = -1e30f;\n"
  "    uint  t1 = 0u, t2 = 1u;\n"
  "    for (uint i = tid; i < n; i += 256u) {\n"
  "        float s = scores[i];\n"
  "        uint tok = tokIds[rowMap[i]];\n"
  "        if (tok == t1) {\n"
  "            if (s > v1) v1 = s;\n"
  "        } else if (ranks_before(s, tok, v1, t1)) {\n"
  "            v2 = v1; t2 = t1;\n"
  "            v1 = s;  t1 = tok;\n"
  "        } else if (tok == t2) {\n"
  "            if (s > v2) v2 = s;\n"
  "        } else if (ranks_before(s, tok, v2, t2)) {\n"
  "            v2 = s; t2 = tok;\n"
  "        }\n"
  "    }\n"
  "    sV1[tid] = v1; sT1[tid] = t1;\n"
  "    sV2[tid] = v2; sT2[tid] = t2;\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint off = 128u; off > 0u; off >>= 1u) {\n"
  "        if (tid < off) {\n"
  "            float av1 = sV1[tid], av2 = sV2[tid]; uint at1 = sT1[tid], at2 = sT2[tid];\n"
  "            float bv1 = sV1[tid + off], bv2 = sV2[tid + off]; uint bt1 = sT1[tid + off], bt2 = sT2[tid + off];\n"
  "            // Merge (bv1, bt1)\n"
  "            if (bt1 == at1) { if (bv1 > av1) av1 = bv1; }\n"
  "            else if (ranks_before(bv1, bt1, av1, at1)) { av2 = av1; at2 = at1; av1 = bv1; at1 = bt1; }\n"
  "            else if (bt1 == at2) { if (bv1 > av2) av2 = bv1; }\n"
  "            else if (ranks_before(bv1, bt1, av2, at2)) { av2 = bv1; at2 = bt1; }\n"
  "            // Merge (bv2, bt2)\n"
  "            if (bt2 == at1) { if (bv2 > av1) av1 = bv2; }\n"
  "            else if (ranks_before(bv2, bt2, av1, at1)) { av2 = av1; at2 = at1; av1 = bv2; at1 = bt2; }\n"
  "            else if (bt2 == at2) { if (bv2 > av2) av2 = bv2; }\n"
  "            else if (ranks_before(bv2, bt2, av2, at2)) { av2 = bv2; at2 = bt2; }\n"
  "            sV1[tid] = av1; sT1[tid] = at1; sV2[tid] = av2; sT2[tid] = at2;\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "    if (tid == 0u) {\n"
  "        outTop2[0].tok1 = sT1[0]; outTop2[0].tok2 = sT2[0];\n"
  "        outTop2[0].val1 = sV1[0]; outTop2[0].val2 = sV2[0];\n"
  "        outTok1[0] = sT1[0];\n"
  "        outTok2[0] = sT2[0];\n"
  "    }\n"
  "}\n"
  "\n"
  "// QPack q6/q5/q4 decode + lm_head/embedding kernels.\n"
  "struct QpP { uint B; uint stride; uint bits; uint pad; };\n"
  "struct QpMips { uint bIdx; uint stride; uint bits; uint pad; };\n"
  "struct QpEmb { uint bits; uint rowBytes; uint levels; uint B; };\n"
  "struct MtpCatQP { uint concatHE; uint B; uint stride; uint copyH0; uint bits; uint rowBytes; uint levels; uint pad; };\n"
  "\n"
  "inline uint qp_code(device const uchar *row, uint chunk, uint bits, uint pos) {\n"
  "    uint off = 16u + chunk * bits;\n"
  "    ulong acc = 0ul;\n"
  "    for (uint b = 0u; b < bits; b++) acc |= (ulong)row[off + b] << (8u * b);\n"
  "    ulong mask = (1ul << bits) - 1ul;\n"
  "    return (uint)((acc >> (pos * bits)) & mask);\n"
  "}\n"
  "\n"
  "inline float qp_scale(device const uchar *block, uint g) {\n"
  "    ushort bits = (ushort)block[g * 2u] | ((ushort)block[g * 2u + 1u] << 8);\n"
  "    return float(as_type<half>(bits));\n"
  "}\n"
  "\n"
  "inline float qp_value(device const uchar *row, uint i, uint bits, constant half *cb) {\n"
  "    uint sb = i / 512u;\n"
  "    uint within = i % 512u;\n"
  "    uint g = within / 64u;\n"
  "    device const uchar *block = row + sb * (16u + 64u * bits);\n"
  "    uint chunk = (within % 64u) / 8u;\n"
  "    return float(cb[qp_code(block, g * 8u + chunk, bits, within % 8u)]) * qp_scale(block, g);\n"
  "}\n"
  "\n"
  "kernel void exact_lmhead_qpack_xt(\n"
  "    device const uchar *Q [[buffer(0)]],\n"
  "    constant half      *CB [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],\n"
  "    device float       *Out [[buffer(3)]],\n"
  "    constant QpP       &P [[buffer(4)]],\n"
  "    uint tg [[threadgroup_position_in_grid]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint tid [[thread_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sBuf[2304];\n"
  "    threadgroup half *sW = (threadgroup half *)sBuf;\n"
  "    threadgroup half *sX = (threadgroup half *)(sBuf + 2048);\n"
  "    threadgroup float *sO = sBuf;\n"
  "    threadgroup half sCB[64];\n"
  "    for (uint c = tid; c < 64u; c += 128u) sCB[c] = CB[c];\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    uint rBase = tg * 64u;\n"
  "    uint wr = tid >> 1;\n"
  "    uint wc = tid & 1u;\n"
  "    bool validR = (rBase + wr) < M_VOCAB;\n"
  "    device const uchar *rp =\n"
  "        Q + (ulong)(rBase + wr) * ((M_HIDDEN / 512u) * (16u + 64u * P.bits));\n"
  "    uint st = P.stride;\n"
  "    uint blockBytes = 16u + 64u * P.bits;\n"
  "    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
  "    for (uint k0 = 0u; k0 < M_HIDDEN; k0 += 64u) {\n"
  "        if (validR) {\n"
  "            uint sb = k0 / 512u;\n"
  "            uint g = (k0 % 512u) / 64u;\n"
  "            device const uchar *block = rp + sb * blockBytes;\n"
  "            float scale = qp_scale(block, g);\n"
  "            for (uint cc = 0u; cc < 4u; cc++) {\n"
  "                uint chunk = wc * 4u + cc;\n"
  "                uint off = 16u + (g * 8u + chunk) * P.bits;\n"
  "                ulong bitsv = 0ul;\n"
  "                for (uint b = 0u; b < P.bits; b++) bitsv |= (ulong)block[off + b] << (8u * b);\n"
  "                ulong mask = (1ul << P.bits) - 1ul;\n"
  "                for (uint i = 0u; i < 8u; i++) {\n"
  "                    uint code = (uint)((bitsv >> (i * P.bits)) & mask);\n"
  "                    sW[wr * 64u + wc * 32u + cc * 8u + i] = half(float(sCB[code]) * scale);\n"
  "                }\n"
  "            }\n"
  "        } else {\n"
  "            for (uint i = 0u; i < 32u; i++) sW[wr * 64u + wc * 32u + i] = half(0.0h);\n"
  "        }\n"
  "        if (st == 4u) {\n"
  "            uint kLocal = tid >> 1;\n"
  "            uint halfSide = tid & 1u;\n"
  "            half4 xv = (halfSide == 0u)\n"
  "                ? ((device const half4 *)XT)[(ulong)(k0 + kLocal)]\n"
  "                : half4(0.0h);\n"
  "            if (halfSide == 0u && P.B < 4u) {\n"
  "                if (P.B <= 1u) xv.y = half(0.0h);\n"
  "                if (P.B <= 2u) xv.z = half(0.0h);\n"
  "                if (P.B <= 3u) xv.w = half(0.0h);\n"
  "            }\n"
  "            ((threadgroup half4 *)sX)[tid] = xv;\n"
  "        } else if (st == 8u && P.B == 8u) {\n"
  "            uint kLocal = tid >> 1;\n"
  "            uint halfSide = tid & 1u;\n"
  "            ((threadgroup half4 *)sX)[tid] = ((device const half4 *)XT)[(ulong)(k0 + kLocal) * 2u + halfSide];\n"
  "        } else {\n"
  "            for (uint t = 0u; t < 4u; t++) {\n"
  "                uint idx = tid + t * 128u;\n"
  "                uint kLocal = idx >> 3;\n"
  "                uint bIdx = idx & 7u;\n"
  "                sX[idx] = (bIdx < P.B) ? XT[(ulong)(k0 + kLocal) * st + bIdx] : half(0.0h);\n"
  "            }\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "        for (uint kk = 0u; kk < 64u; kk += 8u) {\n"
  "            simdgroup_half8x8 a0, a1, bMat;\n"
  "            simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);\n"
  "            simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);\n"
  "            simdgroup_load(bMat, sX + kk * 8u, 8);\n"
  "            simdgroup_multiply_accumulate(acc0, a0, bMat, acc0);\n"
  "            simdgroup_multiply_accumulate(acc1, a1, bMat, acc1);\n"
  "        }\n"
  "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    }\n"
  "    simdgroup_store(acc0, sO + (sg * 16u) * 8u, 8);\n"
  "    simdgroup_store(acc1, sO + (sg * 16u + 8u) * 8u, 8);\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    for (uint idx = tid; idx < 64u * 8u; idx += 128u) {\n"
  "        uint bIdx = idx >> 6;\n"
  "        uint lr = idx & 63u;\n"
  "        if (bIdx < P.B && (rBase + lr) < M_VOCAB) {\n"
  "            Out[(ulong)bIdx * M_VOCAB + rBase + lr] = sO[lr * 8u + bIdx];\n"
  "        }\n"
  "    }\n"
  "}\n"
  "\n"
  "kernel void mips_probe_qpack_xt(\n"
  "    device const uchar *Q [[buffer(0)]],\n"
  "    constant half      *CB [[buffer(1)]],\n"
  "    device const half  *XT [[buffer(2)]],\n"
  "    device const uint  *rowMap [[buffer(3)]],\n"
  "    device const uint  *tokIds [[buffer(4)]],\n"
  "    device float       *outScores [[buffer(5)]],\n"
  "    device const uint  *nRowsBuf [[buffer(6)]],\n"
  "    constant QpMips    &P [[buffer(7)]],\n"
  "    uint idx [[threadgroup_position_in_grid]],\n"
  "    uint lane [[thread_index_in_simdgroup]]\n"
  ") {\n"
  "    if (idx >= nRowsBuf[0]) return;\n"
  "    uint tok = tokIds[rowMap[idx]];\n"
  "    device const uchar *rp =\n"
  "        Q + (ulong)tok * ((M_HIDDEN / 512u) * (16u + 64u * P.bits));\n"
  "    uint nSB = M_HIDDEN / 512u;\n"
  "    float acc = 0.0f;\n"
  "    for (uint sb = 0u; sb < nSB; sb++) {\n"
  "        for (uint g = 0u; g < 8u; g++) {\n"
  "            device const uchar *block = rp + sb * (16u + 64u * P.bits);\n"
  "            float scale = qp_scale(block, g);\n"
  "            for (uint t = 0u; t < 2u; t++) {\n"
  "                uint j = lane + t * 32u;\n"
  "                float w = float(CB[qp_code(block, g * 8u + j / 8u, P.bits, j % 8u)]) * scale;\n"
  "                uint k = sb * 512u + g * 8u + j;\n"
  "                acc += w * float(XT[(ulong)k * P.stride + P.bIdx]);\n"
  "            }\n"
  "        }\n"
  "    }\n"
  "    acc = simd_sum(acc);\n"
  "    if (lane == 0u) outScores[idx] = acc;\n"
  "}\n"
  "\n"
  "kernel void embed_gather_qpack(\n"
  "    device const uchar *Q [[buffer(0)]],\n"
  "    constant half      *CB [[buffer(1)]],\n"
  "    device const uint  *Toks [[buffer(2)]],\n"
  "    device float       *Out [[buffer(3)]],\n"
  "    constant QpEmb     &P [[buffer(4)]],\n"
  "    uint2 gid [[thread_position_in_grid]]\n"
  ") {\n"
  "    uint i = gid.x;\n"
  "    uint b = gid.y;\n"
  "    if (i >= M_HIDDEN || b >= P.B) return;\n"
  "    device const uchar *row = Q + (ulong)Toks[b] * P.rowBytes;\n"
  "    Out[(ulong)b * M_HIDDEN + i] = qp_value(row, i, P.bits, CB);\n"
  "}\n"
  "\n"
  "kernel void mtp_concat_norm_gpu_qpack(\n"
  "    device const uchar *Q [[buffer(0)]],\n"
  "    constant half      *CB [[buffer(1)]],\n"
  "    device const uint  *TokIds [[buffer(2)]],\n"
  "    device const float *H_in [[buffer(3)]],\n"
  "    device const float *wE [[buffer(4)]],\n"
  "    device const float *wH [[buffer(5)]],\n"
  "    device half        *Out [[buffer(6)]],\n"
  "    constant MtpCatQP  &P [[buffer(7)]],\n"
  "    uint b [[threadgroup_position_in_grid]],\n"
  "    uint tid [[thread_index_in_threadgroup]],\n"
  "    uint lane [[thread_index_in_simdgroup]],\n"
  "    uint sg [[simdgroup_index_in_threadgroup]]\n"
  ") {\n"
  "    threadgroup float sE[8], sH[8];\n"
  "    uint tok = TokIds[b];\n"
  "    device const uchar *eRow = Q + (ulong)tok * P.rowBytes;\n"
  "    device const float *hRow = H_in + (ulong)(P.copyH0 ? 0u : b) * M_HIDDEN;\n"
  "    float sse = 0.0f, ssh = 0.0f;\n"
  "    for (uint i = tid; i < M_HIDDEN; i += 256u) {\n"
  "        float ve = qp_value(eRow, i, P.bits, CB);\n"
  "        float vh = hRow[i];\n"
  "        sse += ve * ve;\n"
  "        ssh += vh * vh;\n"
  "    }\n"
  "    sse = simd_sum(sse);\n"
  "    ssh = simd_sum(ssh);\n"
  "    if (lane == 0u) { sE[sg] = sse; sH[sg] = ssh; }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    if (tid == 0u) {\n"
  "        float te = sE[0] + sE[1] + sE[2] + sE[3] + sE[4] + sE[5] + sE[6] + sE[7];\n"
  "        float th = sH[0] + sH[1] + sH[2] + sH[3] + sH[4] + sH[5] + sH[6] + sH[7];\n"
  "        sE[0] = rsqrt(te / float(M_HIDDEN) + M_RMS_EPS);\n"
  "        sH[0] = rsqrt(th / float(M_HIDDEN) + M_RMS_EPS);\n"
  "    }\n"
  "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
  "    float invE = sE[0], invH = sH[0];\n"
  "    uint eOff = P.concatHE ? M_HIDDEN : 0u;\n"
  "    uint hOff = P.concatHE ? 0u : M_HIDDEN;\n"
  "    uint st = P.stride;\n"
  "    for (uint i = tid; i < M_HIDDEN; i += 256u) {\n"
  "        float ve = qp_value(eRow, i, P.bits, CB);\n"
  "        Out[(ulong)(eOff + i) * st + b] = half(ve * invE * wE[i]);\n"
  "        Out[(ulong)(hOff + i) * st + b] = half(hRow[i] * invH * wH[i]);\n"
  "    }\n"
  "}\n"
  "\n"
;

/* === engine/bpe_tokenizer.m === */
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t bpe_pair_hash(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static inline uint32_t bpe_lookup_merge(
    const BpeEncoder *enc,
    uint32_t leftId,
    uint32_t rightId,
    uint32_t *outMerged
) {
    uint64_t key = ((uint64_t)leftId << 32) | (uint64_t)rightId;
    uint32_t mask = enc->tableCap - 1u;
    uint32_t idx = (uint32_t)(bpe_pair_hash(key) & (uint64_t)mask);
    for (;;) {
        const BpeMergeSlot *s = &enc->slots[idx];
        if (s->rank == BPE_EMPTY_RANK) return BPE_EMPTY_RANK;
        if (s->pairKey == key) {
            *outMerged = s->mergedId;
            return s->rank;
        }
        idx = (idx + 1u) & mask;
    }
}

int bpe_load_mem(BpeEncoder *enc, const uint8_t *data, size_t size) {
    memset(enc, 0, sizeof(*enc));
    const size_t hdrBytes = 24u + 256u * 4u;
    if (!data || size < hdrBytes) return -1;

    uint32_t magic = 0, version = 0, tableCap = 0, numSpec = 0, blobBytes = 0, tplKind = 0;
    memcpy(&magic, data + 0, 4);
    memcpy(&version, data + 4, 4);
    memcpy(&tableCap, data + 8, 4);
    memcpy(&numSpec, data + 12, 4);
    memcpy(&blobBytes, data + 16, 4);
    memcpy(&tplKind, data + 20, 4);
    if (magic != BPE_MAGIC || version < 1u || version > BPE_VERSION ||
        tableCap == 0u || (tableCap & (tableCap - 1u)) != 0u || tableCap > (1u << 28)) {
        return -1;
    }
    size_t slotsBytes = (size_t)tableCap * sizeof(BpeMergeSlot);
    size_t specsBytes = (size_t)numSpec * sizeof(BpeSpecialEntry);
    size_t planOff = hdrBytes + slotsBytes + specsBytes + (size_t)blobBytes;
    if (numSpec > 65536u || planOff > size || (version >= 3u && size - planOff < 16u)) return -1;
    const BpeSpecialEntry *specials = (const BpeSpecialEntry *)(data + hdrBytes + slotsBytes);
    for (uint32_t s = 0; s < numSpec; s++) {
        if ((uint64_t)specials[s].strOff + specials[s].strLen > blobBytes) return -1;
    }
    int hasEmpty = 0;
    const BpeMergeSlot *slots = (const BpeMergeSlot *)(data + hdrBytes);
    for (uint32_t i = 0; i < tableCap && !hasEmpty; i++) hasEmpty = (slots[i].rank == BPE_EMPTY_RANK);
    if (!hasEmpty) return -1; /* bpe_lookup_merge probes until it finds an empty slot */

    memcpy(enc->byteTokenId, data + 24, 256u * 4u);
    enc->version = version;
    enc->tableCap = tableCap;
    enc->numSpecial = numSpec;
    enc->chatTemplateKind = tplKind;
    enc->slots = slots;
    enc->specials = specials;
    enc->specialBlob = data + hdrBytes + slotsBytes + specsBytes;
    enc->pretokenizerId = BPE_PRETOK_CUSTOM;
    enc->normalizerId = BPE_NORM_NFC;
    if (version >= 3u) {
        uint32_t pt = 0, norm = 0, patLen = 0, reserved = 0;
        memcpy(&pt, data + planOff + 0, 4);
        memcpy(&norm, data + planOff + 4, 4);
        memcpy(&patLen, data + planOff + 8, 4);
        memcpy(&reserved, data + planOff + 12, 4);
        (void)reserved;
        if (pt > BPE_PRETOK_NONE || norm > BPE_NORM_NFKC || 16u + (size_t)patLen > size - planOff) {
            return -1;
        }
        enc->pretokenizerId = pt;
        enc->normalizerId = norm;
        enc->pretokenizerPattern = (const char *)(data + planOff + 16);
        enc->pretokenizerPatternLen = patLen;
    }
    enc->loaded = 1;
    return 0;
}

static uint32_t bpe_special_flags(const BpeEncoder *enc, uint32_t s) {
    return (enc->version >= 2u) ? enc->specials[s].flags : BPE_SPECIAL_CONTROL;
}

int bpe_load_file(BpeEncoder *enc, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    if (bpe_load_mem(enc, buf, (size_t)sz) != 0) {
        free(buf);
        return -1;
    }
    enc->ownedBuf = buf;
    return 0;
}

void bpe_free(BpeEncoder *enc) {
    if (enc && enc->ownedBuf) {
        free(enc->ownedBuf);
        enc->ownedBuf = NULL;
    }
}

static NSRegularExpression *bpe_pre_regex(void) {
    static NSRegularExpression *re = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *pat =
            @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
            @"|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
            @"|\\p{N}"
            @"| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
            @"|\\s*[\\r\\n]+"
            @"|\\s+(?!\\S)"
            @"|\\s+";
        NSError *err = nil;
        re = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:&err];
    });
    return re;
}

static uint32_t bpe_merge_piece(
    const BpeEncoder *enc,
    const uint8_t *bytes,
    size_t len,
    uint32_t *outIds,
    uint32_t outCap
) {
    if (len == 0u) return 0u;
    uint32_t stackBuf[256];
    uint32_t *word = (len <= 256u) ? stackBuf : (uint32_t *)malloc(len * sizeof(uint32_t));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t id = enc->byteTokenId[bytes[i]];
        if (id != BPE_EMPTY_RANK) word[n++] = id;
    }
    while (n > 1u) {
        uint32_t bestRank = BPE_EMPTY_RANK;
        uint32_t bestA = 0, bestB = 0, bestMerged = 0;
        for (size_t i = 0; i + 1u < n; i++) {
            uint32_t mId = 0;
            uint32_t r = bpe_lookup_merge(enc, word[i], word[i + 1u], &mId);
            if (r < bestRank) {
                bestRank = r;
                bestA = word[i];
                bestB = word[i + 1u];
                bestMerged = mId;
            }
        }
        if (bestRank == BPE_EMPTY_RANK) break;
        size_t w = 0;
        for (size_t i = 0; i < n; i++) {
            if (i + 1u < n && word[i] == bestA && word[i + 1u] == bestB) {
                word[w++] = bestMerged;
                i++;
            } else {
                word[w++] = word[i];
            }
        }
        n = w;
    }
    uint32_t emitted = 0u;
    for (size_t i = 0; i < n && emitted < outCap; i++) {
        outIds[emitted++] = word[i];
    }
    if (word != stackBuf) free(word);
    return emitted;
}

/* ---- UTF-8 classification used by the Qwen2/Llama3 scanners ---- */

static size_t bpe_utf8_next(const uint8_t *s, size_t len, size_t pos, uint32_t *cp) {
    uint8_t c = s[pos];
    if (c < 0x80u) {
        *cp = c;
        return 1u;
    }
    size_t need = (c >= 0xF0u) ? 3u : (c >= 0xE0u) ? 2u : (c >= 0xC0u) ? 1u : 0u;
    if (need == 0u || pos + need >= len) {
        *cp = c;
        return 1u;
    }
    uint32_t v = (need == 1u) ? (c & 0x1Fu) : (need == 2u) ? (c & 0x0Fu) : (c & 0x07u);
    for (size_t i = 1u; i <= need; i++) v = (v << 6) | (s[pos + i] & 0x3Fu);
    *cp = v;
    return need + 1u;
}

static int bpe_cs_has(CFCharacterSetRef set, uint32_t cp) {
    return CFCharacterSetIsLongCharacterMember(set, (UTF32Char)cp) ? 1 : 0;
}

static int bpe_is_mark(uint32_t cp) {
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetNonBase), cp);
}

/* CoreFoundation's Letter set includes combining marks; strip them for \p{L}. */
static int bpe_is_letter(uint32_t cp) {
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetLetter), cp) && !bpe_is_mark(cp);
}

static int bpe_is_number(uint32_t cp) {
    if (bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetDecimalDigit), cp)) return 1;
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetAlphaNumeric), cp) &&
           !bpe_is_letter(cp) && !bpe_is_mark(cp);
}

static int bpe_is_space(uint32_t cp) {
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetWhitespaceAndNewline), cp);
}

static int bpe_is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

static int bpe_contraction(const uint8_t *s, size_t len, size_t pos, int llama3, size_t *end) {
    if (pos + 1u >= len || s[pos] != '\'') return 0;
    uint8_t c = (uint8_t)(s[pos + 1u] | 0x20u);
    if (llama3) {
        if (c == 's' || c == 't' || c == 'm' || c == 'd') {
            *end = pos + 2u;
            return 1;
        }
        if ((c == 'r' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
            (c == 'v' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
            (c == 'l' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'l')) {
            *end = pos + 3u;
            return 1;
        }
        return 0;
    }
    if ((c == 'r' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
        (c == 'v' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
        (c == 'l' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'l')) {
        *end = pos + 3u;
        return 1;
    }
    if (c == 's' || c == 't' || c == 'm' || c == 'd') {
        *end = pos + 2u;
        return 1;
    }
    return 0;
}

static size_t bpe_run(const uint8_t *s, size_t len, size_t pos, int marks) {
    while (pos < len) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, pos, &cp);
        if (!bpe_is_letter(cp) && !(marks && bpe_is_mark(cp))) break;
        pos += n;
    }
    return pos;
}

static size_t bpe_numbers(const uint8_t *s, size_t len, size_t pos, uint32_t maxCount) {
    uint32_t count = 0;
    while (pos < len && count < maxCount) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, pos, &cp);
        if (!bpe_is_number(cp)) break;
        pos += n;
        count++;
    }
    return pos;
}

static size_t bpe_punct(const uint8_t *s, size_t len, size_t pos, int marks) {
    size_t p = (pos < len && s[pos] == ' ') ? pos + 1u : pos;
    size_t start = p;
    while (p < len) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, p, &cp);
        if (bpe_is_space(cp) || bpe_is_letter(cp) || bpe_is_number(cp) ||
            (marks && bpe_is_mark(cp))) {
            break;
        }
        p += n;
    }
    if (p == start) return pos;
    while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
    return p;
}

static size_t bpe_whitespace_run(const uint8_t *s, size_t len, size_t pos, size_t *lastStart) {
    size_t p = pos;
    size_t last = pos;
    while (p < len) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, p, &cp);
        if (!bpe_is_space(cp)) break;
        last = p;
        p += n;
    }
    *lastStart = last;
    return p;
}

/* Match the first scanning alternative at pos; returns new byte offset. */
static size_t bpe_scan_one(const uint8_t *s, size_t len, size_t pos, int llama3) {
    size_t end = pos;
    if (bpe_contraction(s, len, pos, llama3, &end)) return end;
    uint32_t cp = 0;
    size_t n = bpe_utf8_next(s, len, pos, &cp);
    if (bpe_is_letter(cp) || (!llama3 && bpe_is_mark(cp))) {
        return bpe_run(s, len, pos, !llama3);
    }
    if (!llama3 && bpe_is_number(cp)) return pos + n;
    if (llama3 && bpe_is_number(cp)) return bpe_numbers(s, len, pos, 3u);
    if (!bpe_is_newline(cp) && !bpe_is_letter(cp) && !bpe_is_number(cp) &&
        pos + n < len) {
        uint32_t nextCp = 0;
        size_t nextLen = bpe_utf8_next(s, len, pos + n, &nextCp);
        if (bpe_is_letter(nextCp) || (!llama3 && bpe_is_mark(nextCp))) {
            return bpe_run(s, len, pos + n, !llama3);
        }
        (void)nextLen;
    }
    end = bpe_punct(s, len, pos, !llama3);
    if (end > pos) return end;
    size_t lastWs = pos;
    size_t ws = bpe_whitespace_run(s, len, pos, &lastWs);
    if (ws > pos) {
        size_t lastNl = pos;
        for (size_t i = pos; i < ws; i++) {
            if (s[i] == '\r' || s[i] == '\n') lastNl = i + 1u;
        }
        if (lastNl > pos) return lastNl;
        if (ws == len) return ws;
        return (lastWs > pos) ? lastWs : ws;
    }
    return pos + n;
}

static uint32_t bpe_scan_span(
    const BpeEncoder *enc,
    const uint8_t *bytes,
    size_t len,
    int llama3,
    uint32_t *outIds,
    uint32_t outCap
) {
    uint32_t total = 0u;
    size_t pos = 0u;
    while (pos < len && total < outCap) {
        size_t end = bpe_scan_one(bytes, len, pos, llama3);
        if (end <= pos) end = pos + 1u;
        total += bpe_merge_piece(enc, bytes + pos, end - pos, outIds + total, outCap - total);
        pos = end;
    }
    return total;
}

static uint32_t bpe_encode_regex_span(
    const BpeEncoder *enc,
    NSString *norm,
    uint32_t *outIds,
    uint32_t outCap
) {
    NSRegularExpression *re = bpe_pre_regex();
    if (enc->pretokenizerId == BPE_PRETOK_CUSTOM && enc->pretokenizerPatternLen > 0u) {
        NSString *pat = [[NSString alloc] initWithBytes:enc->pretokenizerPattern
                                                 length:enc->pretokenizerPatternLen
                                               encoding:NSUTF8StringEncoding];
        NSError *err = nil;
        if (pat) re = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:&err];
    }
    if (!re) return 0u;
    NSArray<NSTextCheckingResult *> *matches =
        [re matchesInString:norm options:0 range:NSMakeRange(0, norm.length)];
    uint32_t total = 0u;
    for (NSTextCheckingResult *m in matches) {
        if (total >= outCap) break;
        NSString *sub = [norm substringWithRange:m.range];
        NSData *utf8Data = [sub dataUsingEncoding:NSUTF8StringEncoding];
        if (!utf8Data || utf8Data.length == 0) continue;
        total += bpe_merge_piece(
            enc,
            (const uint8_t *)utf8Data.bytes,
            (size_t)utf8Data.length,
            outIds + total,
            outCap - total
        );
    }
    return total;
}

static uint32_t bpe_encode_normal_span(
    const BpeEncoder *enc,
    const char *span,
    size_t spanLen,
    uint32_t *outIds,
    uint32_t outCap
) {
    if (spanLen == 0u || outCap == 0u) return 0u;
    @autoreleasepool {
        NSString *ns = [[NSString alloc] initWithBytes:span length:spanLen encoding:NSUTF8StringEncoding];
        if (!ns) {
            return bpe_merge_piece(enc, (const uint8_t *)span, spanLen, outIds, outCap);
        }
        NSString *norm = ns;
        if (enc->normalizerId == BPE_NORM_NFC) {
            norm = [ns precomposedStringWithCanonicalMapping];
        } else if (enc->normalizerId == BPE_NORM_NFKC) {
            norm = [ns precomposedStringWithCompatibilityMapping];
        }
        NSData *utf8Data = [norm dataUsingEncoding:NSUTF8StringEncoding];
        if (!utf8Data) {
            return bpe_merge_piece(enc, (const uint8_t *)span, spanLen, outIds, outCap);
        }
        const uint8_t *bytes = (const uint8_t *)utf8Data.bytes;
        size_t len = (size_t)utf8Data.length;
        if (enc->pretokenizerId == BPE_PRETOK_QWEN2) {
            return bpe_scan_span(enc, bytes, len, 0, outIds, outCap);
        }
        if (enc->pretokenizerId == BPE_PRETOK_LLAMA3) {
            return bpe_scan_span(enc, bytes, len, 1, outIds, outCap);
        }
        if (enc->pretokenizerId == BPE_PRETOK_NONE) {
            return bpe_merge_piece(enc, bytes, len, outIds, outCap);
        }
        return bpe_encode_regex_span(enc, norm, outIds, outCap);
    }
}

/* `trusted` marks bytes that come from template markup; NULL means the whole text is trusted. */
static uint32_t bpe_encode_masked(const BpeEncoder *enc, const char *utf8, size_t totalLen, const uint8_t *trusted,
                                  uint32_t *outIds, uint32_t maxIds) {
    uint32_t count = 0u;
    size_t spanStart = 0u;
    size_t pos = 0u;

    while (pos < totalLen && count < maxIds) {
        int matchedIdx = -1;
        for (uint32_t s = 0; s < enc->numSpecial; s++) {
            uint32_t sLen = enc->specials[s].strLen;
            if (sLen == 0u || pos + sLen > totalLen) continue;
            if (memcmp(utf8 + pos, enc->specialBlob + enc->specials[s].strOff, sLen) != 0) continue;
            if (trusted && (bpe_special_flags(enc, s) & BPE_SPECIAL_CONTROL) != 0u) {
                int allTrusted = 1;
                for (uint32_t k = 0; k < sLen && allTrusted; k++) allTrusted = trusted[pos + k];
                if (!allTrusted) continue;
            }
            matchedIdx = (int)s;
            break;
        }
        if (matchedIdx >= 0) {
            if (pos > spanStart) {
                count += bpe_encode_normal_span(
                    enc, utf8 + spanStart, pos - spanStart, outIds + count, maxIds - count
                );
            }
            if (count < maxIds) outIds[count++] = enc->specials[matchedIdx].tokenId;
            pos += enc->specials[matchedIdx].strLen;
            spanStart = pos;
        } else {
            pos++;
        }
    }
    if (pos > spanStart && count < maxIds) {
        count += bpe_encode_normal_span(
            enc, utf8 + spanStart, pos - spanStart, outIds + count, maxIds - count
        );
    }
    return count;
}

uint32_t bpe_encode(const BpeEncoder *enc, const char *utf8, uint32_t *outIds, uint32_t maxIds) {
    if (!enc || !enc->loaded || !utf8 || !outIds || maxIds == 0u) return 0u;
    return bpe_encode_masked(enc, utf8, strlen(utf8), NULL, outIds, maxIds);
}

uint32_t bpe_encode_segments(const BpeEncoder *enc, const BpeSegment *segs, size_t nSegs,
                             uint32_t *outIds, uint32_t maxIds) {
    if (!enc || !enc->loaded || !segs || !outIds || maxIds == 0u) return 0u;
    size_t total = 0u;
    for (size_t i = 0; i < nSegs; i++) total += segs[i].len;
    char *text = (char *)malloc(total + 1u);
    uint8_t *trusted = (uint8_t *)malloc(total + 1u);
    if (!text || !trusted) {
        free(text);
        free(trusted);
        return 0u;
    }
    size_t off = 0u;
    for (size_t i = 0; i < nSegs; i++) {
        memcpy(text + off, segs[i].text, segs[i].len);
        memset(trusted + off, segs[i].trusted ? 1 : 0, segs[i].len);
        off += segs[i].len;
    }
    text[total] = 0;
    uint32_t n = bpe_encode_masked(enc, text, total, trusted, outIds, maxIds);
    free(text);
    free(trusted);
    return n;
}

int bpe_effort_index(const char *effort) {
    if (!effort) return -1;
    if (strcmp(effort, "low") == 0) return 0;
    if (strcmp(effort, "medium") == 0) return 1;
    if (strcmp(effort, "high") == 0) return 2;
    return -1;
}

const char *bpe_effort_name(int effortIdx) {
    static const char *kNames[3] = { "low", "medium", "high" };
    return (effortIdx >= 0 && effortIdx < 3) ? kNames[effortIdx] : "off";
}

static const char *effort_hint_by_idx(int effortIdx) {
    static const char *kHints[3] = {
        "Keep internal reasoning brief and direct (a few concise steps) before answering.",
        "Think carefully through the key steps before giving a clear final answer.",
        "Reason thoroughly, verify edge cases and alternatives deeply before concluding."
    };
    return (effortIdx >= 0 && effortIdx < 3) ? kHints[effortIdx] : NULL;
}

static const char *effort_hint_c(const char *effort) {
    return effort_hint_by_idx(bpe_effort_index(effort));
}

uint32_t bpe_encode_effort_prefix(const BpeEncoder *enc, int effortIdx, uint32_t *outIds, uint32_t maxIds) {
    if (!enc || !enc->loaded || !outIds || maxIds == 0u) return 0u;
    const char *hint = effort_hint_by_idx(effortIdx);
    if (!hint) return 0u;
    char buf[512];
    if (enc->chatTemplateKind == 1u) {
        snprintf(buf, sizeof(buf),
                 "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|>",
                 hint);
    } else if (enc->chatTemplateKind == 2u) {
        snprintf(buf, sizeof(buf), "%s\n\n", hint);
    } else {
        snprintf(buf, sizeof(buf), "<|im_start|>system\n%s<|im_end|>\n", hint);
    }
    return bpe_encode(enc, buf, outIds, maxIds);
}

#define CHAT_MAX_SEGS 16

typedef struct {
    BpeSegment segs[CHAT_MAX_SEGS];
    size_t n;
} ChatSegments;

static void chat_add(ChatSegments *c, const char *text, int trusted) {
    if (!text || !*text || c->n >= CHAT_MAX_SEGS) return;
    c->segs[c->n].text = text;
    c->segs[c->n].len = strlen(text);
    c->segs[c->n].trusted = trusted;
    c->n++;
}

#define CHAT_MARKUP(c, s) chat_add((c), (s), 1)
#define CHAT_CONTENT(c, s) chat_add((c), (s), 0)

/* System block body: the caller's system prompt (untrusted) followed by the engine's effort hint. */
static void chat_add_system_body(ChatSegments *c, const char *systemPrompt, const char *hint) {
    int hasSys = systemPrompt && *systemPrompt;
    CHAT_CONTENT(c, systemPrompt);
    if (hasSys && hint) CHAT_MARKUP(c, "\n\n");
    CHAT_MARKUP(c, hint);
}

/* Builds the prompt for one user turn. With skipSystem the system block is omitted (it was encoded
 * separately as an effort prefix). */
static void chat_build(ChatSegments *c, uint32_t templateKind, const char *systemPrompt, const char *userPrompt,
                       int enableThinking, const char *effort, int skipSystem) {
    memset(c, 0, sizeof(*c));
    const char *u = userPrompt ? userPrompt : "";
    const char *hint = enableThinking ? effort_hint_c(effort) : NULL;
    int hasSystem = !skipSystem && ((systemPrompt && *systemPrompt) || hint);
    if (templateKind == 1u) {
        /* Llama-3 */
        if (!skipSystem) CHAT_MARKUP(c, "<|begin_of_text|>");
        if (hasSystem) {
            CHAT_MARKUP(c, "<|start_header_id|>system<|end_header_id|>\n\n");
            chat_add_system_body(c, systemPrompt, hint);
            CHAT_MARKUP(c, "<|eot_id|>");
        }
        CHAT_MARKUP(c, "<|start_header_id|>user<|end_header_id|>\n\n");
        CHAT_CONTENT(c, u);
        CHAT_MARKUP(c, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if (templateKind == 2u) {
        /* Raw */
        if (hasSystem) {
            chat_add_system_body(c, systemPrompt, hint);
            CHAT_MARKUP(c, "\n\n");
        }
        CHAT_CONTENT(c, u);
    } else {
        /* ChatML (default, Qwen3.8) */
        if (hasSystem) {
            CHAT_MARKUP(c, "<|im_start|>system\n");
            chat_add_system_body(c, systemPrompt, hint);
            CHAT_MARKUP(c, "<|im_end|>\n");
        }
        CHAT_MARKUP(c, "<|im_start|>user\n");
        CHAT_CONTENT(c, u);
        CHAT_MARKUP(c, "<|im_end|>\n<|im_start|>assistant\n");
        if (!enableThinking) CHAT_MARKUP(c, "<think>\n\n</think>\n\n");
    }
}

uint32_t bpe_encode_chat_fast(
    const BpeEncoder *enc,
    const uint32_t effortVec[3][64],
    const uint32_t effortLen[3],
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort,
    uint32_t *outIds,
    uint32_t maxIds
) {
    if (!enc || !enc->loaded || !outIds || maxIds == 0u) return 0u;
    ChatSegments c;
    int eIdx = enableThinking ? bpe_effort_index(effort) : -1;
    if ((!systemPrompt || !*systemPrompt) && eIdx >= 0 && effortLen[eIdx] > 0u && effortLen[eIdx] < maxIds) {
        /* The system block is exactly the cached effort prefix. */
        uint32_t pLen = effortLen[eIdx];
        memcpy(outIds, effortVec[eIdx], (size_t)pLen * sizeof(uint32_t));
        chat_build(&c, enc->chatTemplateKind, NULL, userPrompt, enableThinking, effort, 1);
        return pLen + bpe_encode_segments(enc, c.segs, c.n, outIds + pLen, maxIds - pLen);
    }
    chat_build(&c, enc->chatTemplateKind, systemPrompt, userPrompt, enableThinking, effort, 0);
    return bpe_encode_segments(enc, c.segs, c.n, outIds, maxIds);
}

char *bpe_format_chat(
    uint32_t templateKind,
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort
) {
    ChatSegments c;
    chat_build(&c, templateKind, systemPrompt, userPrompt, enableThinking, effort, 0);
    size_t total = 0u;
    for (size_t i = 0; i < c.n; i++) total += c.segs[i].len;
    char *out = (char *)malloc(total + 1u);
    if (!out) return NULL;
    size_t off = 0u;
    for (size_t i = 0; i < c.n; i++) {
        memcpy(out + off, c.segs[i].text, c.segs[i].len);
        off += c.segs[i].len;
    }
    out[total] = 0;
    return out;
}


/* === engine/trace.m === */
/*
 * F0-T04 runtime instrumentation.
 *
 * Metal encodes command buffers from the CPU and executes them on the GPU.
 * The wall clock of a generation step is therefore:
 *
 *   wall = host (sampling/PLD/bookkeeping) + encode + commit + wait
 *
 * and the GPU is busy for part of `wait`. When `--trace` is enabled we hook
 * the private MTLCommandBuffer/MTLComputeCommandEncoder classes (trace builds
 * only) to account for every command buffer and count setBuffer/setBytes/
 * dispatchThreadgroups calls. Counters are aggregated per EngineContext.
 */

#import <objc/runtime.h>
#include <string.h>

static EngineTraceDelta *gTrace = NULL;
static int gInstalled = 0;
static double gEncoderStartMs = 0.0;
static double gCommitStartMs = 0.0;
static int gCommitPending = 0;

static IMP gOrigComputeCommandEncoder = NULL;
static IMP gOrigCommit = NULL;
static IMP gOrigWait = NULL;
static IMP gOrigEndEncoding = NULL;
static IMP gOrigSetBuffer = NULL;
static IMP gOrigSetBytes = NULL;
static IMP gOrigSetPipeline = NULL;
static IMP gOrigDispatch = NULL;
static IMP gOrigDispatchIndirect = NULL;

static void trace_swizzle(Class cls, SEL selector, IMP replacement, IMP *original) {
    Method method = class_getInstanceMethod(cls, selector);
    if (!method || !original) {
        fprintf(stderr, "WARN: trace: %s not found on %s\n", sel_getName(selector), class_getName(cls));
        return;
    }
    *original = method_getImplementation(method);
    method_setImplementation(method, replacement);
}

static id trace_compute_command_encoder(id self, SEL _cmd) {
    id encoder = ((id (*)(id, SEL))gOrigComputeCommandEncoder)(self, _cmd);
    gEncoderStartMs = now_ms();
    return encoder;
}

static void trace_end_encoding(id self, SEL _cmd) {
    if (gTrace) {
        double elapsed = now_ms() - gEncoderStartMs;
        if (elapsed > 0.0) {
            gTrace->encodeMs += elapsed;
        }
    }
    gEncoderStartMs = now_ms();
    ((void (*)(id, SEL))gOrigEndEncoding)(self, _cmd);
}

static void trace_set_buffer(id self, SEL _cmd, id buffer, NSUInteger offset, NSUInteger index) {
    if (gTrace) {
        gTrace->setBufferCalls++;
    }
    ((void (*)(id, SEL, id, NSUInteger, NSUInteger))gOrigSetBuffer)(self, _cmd, buffer, offset, index);
}

static void trace_set_bytes(id self, SEL _cmd, const void *bytes, NSUInteger length, NSUInteger index) {
    if (gTrace) {
        gTrace->setBytesCalls++;
    }
    ((void (*)(id, SEL, const void *, NSUInteger, NSUInteger))gOrigSetBytes)(self, _cmd, bytes, length, index);
}

static void trace_set_pipeline(id self, SEL _cmd, id pipeline) {
    if (gTrace) {
        gTrace->pipelineCalls++;
    }
    ((void (*)(id, SEL, id))gOrigSetPipeline)(self, _cmd, pipeline);
}

static void trace_dispatch(id self, SEL _cmd, MTLSize groups, MTLSize threads) {
    if (gTrace) {
        gTrace->dispatches++;
    }
    ((void (*)(id, SEL, MTLSize, MTLSize))gOrigDispatch)(self, _cmd, groups, threads);
}

static void trace_dispatch_indirect(id self, SEL _cmd, id buffer, NSUInteger offset, MTLSize threads) {
    if (gTrace) {
        gTrace->dispatches++;
    }
    ((void (*)(id, SEL, id, NSUInteger, MTLSize))gOrigDispatchIndirect)(self, _cmd, buffer, offset, threads);
}

static void trace_commit(id self, SEL _cmd) {
    double start = now_ms();
    ((void (*)(id, SEL))gOrigCommit)(self, _cmd);
    double end = now_ms();
    if (gTrace) {
        gTrace->commitMs += end - start;
        gTrace->commandBuffers++;
    }
    gCommitStartMs = end;
    gCommitPending = 1;
}

static void trace_wait(id self, SEL _cmd) {
    double start = now_ms();
    ((void (*)(id, SEL))gOrigWait)(self, _cmd);
    double end = now_ms();
    if (gTrace) {
        gTrace->waitMs += end - start;
        if (gCommitPending) {
            gTrace->cbWallMs += end - gCommitStartMs;
            gCommitPending = 0;
        }
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)self;
        double gpuStart = [cb GPUStartTime];
        double gpuEnd = [cb GPUEndTime];
        if (gpuStart > 0.0 && gpuEnd >= gpuStart) {
            gTrace->gpuMs += (gpuEnd - gpuStart) * 1000.0;
        }
    }
}

void engine_trace_install(EngineContext *ctx) {
    if (!ctx || !ctx->queue) {
        return;
    }
    memset(&ctx->state->trace, 0, sizeof(ctx->state->trace));
    if (!gInstalled) {
        id<MTLCommandBuffer> probeCb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> probeEnc = [probeCb computeCommandEncoder];
        Class cbClass = object_getClass(probeCb);
        Class encClass = object_getClass(probeEnc);
        [probeEnc endEncoding];
        trace_swizzle(cbClass, @selector(computeCommandEncoder), (IMP)trace_compute_command_encoder,
                      &gOrigComputeCommandEncoder);
        trace_swizzle(cbClass, @selector(commit), (IMP)trace_commit, &gOrigCommit);
        trace_swizzle(cbClass, @selector(waitUntilCompleted), (IMP)trace_wait, &gOrigWait);
        trace_swizzle(encClass, @selector(endEncoding), (IMP)trace_end_encoding, &gOrigEndEncoding);
        trace_swizzle(encClass, @selector(setBuffer:offset:atIndex:), (IMP)trace_set_buffer, &gOrigSetBuffer);
        trace_swizzle(encClass, @selector(setBytes:length:atIndex:), (IMP)trace_set_bytes, &gOrigSetBytes);
        trace_swizzle(encClass, @selector(setComputePipelineState:), (IMP)trace_set_pipeline,
                      &gOrigSetPipeline);
        trace_swizzle(encClass, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)trace_dispatch,
                      &gOrigDispatch);
        trace_swizzle(
            encClass,
            @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),
            (IMP)trace_dispatch_indirect, &gOrigDispatchIndirect);
        gInstalled = 1;
    }
    gTrace = &ctx->state->trace;
    gCommitPending = 0;
    gEncoderStartMs = now_ms();
}

void engine_trace_reset(EngineContext *ctx) {
    if (!ctx) {
        return;
    }
    memset(&ctx->state->trace, 0, sizeof(ctx->state->trace));
    gCommitPending = 0;
    gEncoderStartMs = now_ms();
}

void engine_trace_snapshot(EngineContext *ctx, EngineTraceDelta *out) {
    if (!ctx || !out) {
        return;
    }
    *out = ctx->state->trace;
}


/* === engine/aot_constants.m === */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int aot_constants_build(EngineContext *ctx) {
    id<MTLDevice> dev = ctx->dev;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    ctx->aotZeroUlpBytes = 0u;

    /* Exact 1/sqrt(ATTN_HD): for ATTN_HD=256 this is 0.0625f = 2^-4 (0-ULP mantissa-preserving). */
    const float attnScale = (float)(1.0 / sqrt((double)ATTN_HD));
    float *tmpQ = (float *)malloc((size_t)ATTN_HD * sizeof(float));
    if (!tmpQ) return -1;

    for (int l = 0; l < NUM_LAYERS; l++) {
        const LayerPack *L = &ctx->layers[l];
        if (L->kind == 1) {
            int ai = ctx->attnIdOf[l];
            const float *src = (const float *)((const uint8_t *)[L->buf contents] + L->qNormOff);
            for (uint32_t d = 0; d < ATTN_HD; d++) tmpQ[d] = src[d] * attnScale;
            size_t bytes = (size_t)ATTN_HD * sizeof(float);
            ctx->bufAotQNorm[ai] = [dev newBufferWithBytes:tmpQ length:bytes options:opts];
            if (!ctx->bufAotQNorm[ai]) {
                free(tmpQ);
                return -1;
            }
            ctx->aotZeroUlpBytes += bytes;
        }
#if HAS_DELTANET
        else {
            int di = ctx->deltaIdOf[l];
            float expALog[DELTA_VH > 0 ? DELTA_VH : 1];
            const float *src = (const float *)((const uint8_t *)[L->buf contents] + L->aLogOff);
            for (uint32_t hd = 0; hd < DELTA_VH; hd++) expALog[hd] = expf(src[hd]);
            size_t bytes = (size_t)DELTA_VH * sizeof(float);
            ctx->bufAotExpALog[di] = [dev newBufferWithBytes:expALog length:bytes options:opts];
            if (!ctx->bufAotExpALog[di]) {
                free(tmpQ);
                return -1;
            }
            ctx->aotZeroUlpBytes += bytes;
        }
#endif
    }

#if HAS_MTP
    if (ctx->mtp.buf) {
        const float *src = (const float *)((const uint8_t *)[ctx->mtp.buf contents] + ctx->mtp.qNormOff);
        for (uint32_t d = 0; d < ATTN_HD; d++) tmpQ[d] = src[d] * attnScale;
        size_t bytes = (size_t)ATTN_HD * sizeof(float);
        ctx->bufAotMtpQNorm = [dev newBufferWithBytes:tmpQ length:bytes options:opts];
        if (!ctx->bufAotMtpQNorm) {
            free(tmpQ);
            return -1;
        }
        ctx->aotZeroUlpBytes += bytes;
    }
#endif

    free(tmpQ);
    return 0;
}


/* === engine/metal_runtime.m === */
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static size_t max_sz(size_t a, size_t b) {
    return (a > b) ? a : b;
}

static size_t align_page_sz(size_t sz) {
    long sysPage = sysconf(_SC_PAGESIZE);
    size_t pgSz = (sysPage > 0) ? (size_t)sysPage : 4096u;
    size_t aligned = (sz + pgSz - 1u) & ~(pgSz - 1u);
    return (aligned == 0u) ? pgSz : aligned;
}

static void try_mlock_range(void *ptr, size_t len, int enabled, size_t *lockedAcc) {
    if (!enabled || !ptr || len == 0u) return;
    if (mlock(ptr, len) == 0 && lockedAcc) {
        *lockedAcc += len;
    }
}

static void prefetch_fd_chunks(int fd, off_t size) {
    if (fd < 0 || size <= 0) return;
    const off_t chunk = (off_t)1 << 30;
    for (off_t off = 0; off < size; off += chunk) {
        struct radvisory ra;
        ra.ra_offset = off;
        ra.ra_count = (int)((size - off > chunk) ? chunk : (size - off));
        (void)fcntl(fd, F_RDADVISE, &ra);
    }
}

const LmwEntry *bundle_find_entry(const EngineContext *ctx, const char *name) {
    if (!ctx->usingBundle || !ctx->bundleEntries) return NULL;
    for (uint32_t i = 0; i < ctx->bundleCount; i++) {
        if (strcmp(ctx->bundleEntries[i].name, name) == 0) {
            return &ctx->bundleEntries[i];
        }
    }
    return NULL;
}

static int try_open_bundle(EngineContext *ctx, const char *weightsArg) {
    char candidate[1024];
    struct stat st;
    if (stat(weightsArg, &st) != 0) return 0;

    const char *bundlePath = NULL;
    if (S_ISREG(st.st_mode)) {
        bundlePath = weightsArg;
    } else if (S_ISDIR(st.st_mode)) {
        snprintf(candidate, sizeof(candidate), "%s/model.weights", weightsArg);
        if (stat(candidate, &st) == 0 && S_ISREG(st.st_mode)) {
            bundlePath = candidate;
        }
    }
    if (!bundlePath) return 0;

    int fd = open(bundlePath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open weights bundle %s\n", bundlePath);
        return -1;
    }
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(LmwHeader)) {
        close(fd);
        fprintf(stderr, "ERROR: invalid weights bundle %s\n", bundlePath);
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    prefetch_fd_chunks(fd, (off_t)sz);
    uint8_t *base = (uint8_t *)mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        fprintf(stderr, "ERROR: mmap failed for weights bundle %s (%zu B)\n", bundlePath, sz);
        return -1;
    }
    char err[256];
    if (lmw_validate_toc(base, sz < LMW_PAGE_SIZE ? sz : LMW_PAGE_SIZE, sz, err, sizeof(err)) != 0) {
        munmap(base, sz);
        close(fd);
        fprintf(stderr, "ERROR: invalid weights bundle %s: %s\n", bundlePath, err);
        return -1;
    }
    LmwHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    ctx->usingBundle = 1;
    ctx->bundleFd = fd;
    ctx->bundleBase = base;
    ctx->bundleSize = sz;
    ctx->bundleCount = hdr.numEntries;
    ctx->bundleEntries = (const LmwEntry *)(base + sizeof(LmwHeader));
    return 1;
}

static id<MTLBuffer> load_file_to_mtl(id<MTLDevice> dev, const char *path, int useMlock, size_t *outSize, size_t *lockedAcc) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return nil;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        fprintf(stderr, "ERROR: fstat failed %s\n", path);
        return nil;
    }
    size_t sz = (size_t)st.st_size;
    size_t aligned = align_page_sz(sz);

    void *ptr = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "ERROR: mmap failed for %s (%zu B)\n", path, aligned);
        return nil;
    }
    madvise(ptr, aligned, MADV_WILLNEED);
    try_mlock_range(ptr, aligned, useMlock, lockedAcc);

    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                               length:aligned
                                              options:MTLResourceStorageModeShared
                                          deallocator:^(void *p, NSUInteger len) { munmap(p, len); }];
    if (!buf) {
        if (useMlock) munlock(ptr, aligned);
        munmap(ptr, aligned);
        fprintf(stderr, "ERROR: zero-copy MTLBuffer failed for %s (%zu B)\n", path, aligned);
        return nil;
    }
    if (outSize) *outSize = sz;
    return buf;
}

static id<MTLBuffer> load_named_weight(
    EngineContext *ctx,
    const char *name,
    int hotWeight,
    size_t *outSize,
    size_t *hotMinOff,
    size_t *hotMaxEnd
) {
    if (ctx->usingBundle) {
        const LmwEntry *e = bundle_find_entry(ctx, name);
        if (!e) {
            fprintf(stderr, "ERROR: missing bundle entry '%s'\n", name);
            return nil;
        }
        size_t aligned = align_page_sz((size_t)e->size);
        if ((size_t)e->offset + aligned > ctx->bundleSize) {
            fprintf(stderr, "ERROR: bundle entry '%s' out of bounds\n", name);
            return nil;
        }
        if (hotWeight) {
            if ((size_t)e->offset < *hotMinOff) *hotMinOff = (size_t)e->offset;
            if ((size_t)e->offset + aligned > *hotMaxEnd) *hotMaxEnd = (size_t)e->offset + aligned;
        }
        id<MTLBuffer> buf = [ctx->dev newBufferWithBytesNoCopy:(ctx->bundleBase + e->offset)
                                                        length:aligned
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (!buf) {
            fprintf(stderr, "ERROR: zero-copy bundle MTLBuffer failed for '%s'\n", name);
            return nil;
        }
        if (outSize) *outSize = (size_t)e->size;
        return buf;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", ctx->cfg.weightsDir, name);
    return load_file_to_mtl(ctx->dev, path, hotWeight ? ctx->cfg.useMlock : 0, outSize, &ctx->lockedBytes);
}

static int weight_exists(EngineContext *ctx, const char *name) {
    if (ctx->usingBundle) {
        return bundle_find_entry(ctx, name) != NULL;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", ctx->cfg.weightsDir, name);
    return access(path, R_OK) == 0;
}

static void pin_weight_residency(EngineContext *ctx) {
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = (NSUInteger)(NUM_LAYERS + DELTANET_BUF_SLOTS * 3 +
            NUM_FULL_ATTN_LAYERS +
            (ctx->cfg.useMlockKv ? (ATTN_KV_TOTAL_SLOTS * 2) : 0) + 32);
        NSError *err = nil;
        id<MTLResidencySet> resSet = [ctx->dev newResidencySetWithDescriptor:desc error:&err];
        if (!resSet) {
            fprintf(stderr, "WARN: MTLResidencySet creation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return;
        }
        [resSet addAllocation:ctx->bufFinalNorm];
        [resSet addAllocation:ctx->bufLmPack];
        for (int l = 0; l < NUM_LAYERS; l++) {
            [resSet addAllocation:ctx->layers[l].buf];
        }
        for (int ai = 0; ai < NUM_FULL_ATTN_LAYERS; ai++) {
            if (ctx->bufAotQNorm[ai]) [resSet addAllocation:ctx->bufAotQNorm[ai]];
        }
#if HAS_MTP
        if (ctx->mtp.buf) [resSet addAllocation:ctx->mtp.buf];
        if (ctx->bufAotMtpQNorm) [resSet addAllocation:ctx->bufAotMtpQNorm];
#endif
        if (ctx->cfg.useMlockKv) {
            for (int i = 0; i < ATTN_KV_TOTAL_SLOTS; i++) {
                [resSet addAllocation:ctx->bufKCache[i]];
                [resSet addAllocation:ctx->bufVCache[i]];
#if MODEL_KV_INT8
                [resSet addAllocation:ctx->bufKScale[i]];
                [resSet addAllocation:ctx->bufVScale[i]];
#endif
            }
        }
#if HAS_DELTANET
        for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
            [resSet addAllocation:ctx->bufDeltaM[i]];
            [resSet addAllocation:ctx->bufDeltaC[i]];
            if (ctx->bufAotExpALog[i]) [resSet addAllocation:ctx->bufAotExpALog[i]];
        }
#endif
        [resSet commit];
        [resSet requestResidency];
        [ctx->queue addResidencySet:resSet];
        ctx->residencySet = resSet;
    }
}

static uint64_t shader_source_hash(NSString *src) {
    NSData *data = [src dataUsingEncoding:NSUTF8StringEncoding];
    const uint8_t *p = (const uint8_t *)[data bytes];
    size_t n = (size_t)[data length];
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static NSURL *shader_cache_file(uint64_t hash) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *err = nil;
    NSURL *base = [fm URLForDirectory:NSCachesDirectory inDomain:NSUserDomainMask
                     appropriateForURL:nil create:YES error:&err];
    if (!base) return nil;
    NSURL *dir = [base URLByAppendingPathComponent:@"llm-inner/shaders" isDirectory:YES];
    if (![fm createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        return nil;
    }
    return [dir URLByAppendingPathComponent:
                [NSString stringWithFormat:@"%016llx.mtlbarchive", (unsigned long long)hash]];
}

static id<MTLBinaryArchive> shader_archive_load(id<MTLDevice> dev, NSURL *url) {
    if (!url) return nil;
    if (@available(macOS 11.0, *)) {
        if (![[NSFileManager defaultManager] fileExistsAtPath:[url path]]) return nil;
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        desc.url = url;
        NSError *err = nil;
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:desc error:&err];
        if (!archive) {
            fprintf(stderr, "WARN: shader cache load failed (%s); compiling from source\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        return archive;
    }
    return nil;
}

static id<MTLBinaryArchive> shader_archive_create(id<MTLDevice> dev) {
    if (@available(macOS 11.0, *)) {
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        NSError *err = nil;
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:desc error:&err];
        if (!archive) {
            fprintf(stderr, "WARN: shader cache creation failed (%s); using source only\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        return archive;
    }
    return nil;
}

static int shader_archive_serialize(id<MTLBinaryArchive> archive, NSURL *url) {
    if (!archive || !url) return -1;
    if (@available(macOS 11.0, *)) {
        NSFileManager *fm = [NSFileManager defaultManager];
        NSURL *tmp = [url URLByAppendingPathExtension:@"tmp"];
        NSError *err = nil;
        [fm removeItemAtURL:tmp error:nil];
        if (![archive serializeToURL:tmp error:&err]) {
            fprintf(stderr, "WARN: shader cache serialize failed (%s)\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return -1;
        }
        [fm removeItemAtURL:url error:nil];
        if (![fm moveItemAtURL:tmp toURL:url error:&err]) {
            fprintf(stderr, "WARN: shader cache rename failed (%s)\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return -1;
        }
        return 0;
    }
    return -1;
}

static id<MTLLibrary> load_shader_library(id<MTLDevice> dev, const char *shadersDir,
                                          uint64_t *outHash) {
    NSMutableString *src = [NSMutableString stringWithCapacity:65536];
    [src appendFormat:@"#define M_HIDDEN %uu\n", (unsigned)HIDDEN];
    [src appendFormat:@"#define M_VOCAB %uu\n", (unsigned)VOCAB];
    [src appendFormat:@"#define M_RMS_EPS (%.9ef)\n", (double)(RMS_EPS)];
    [src appendFormat:@"#define M_L2_EPS (%.9ef)\n", (double)(L2_EPS)];
    [src appendFormat:@"#define M_DELTA_KH %uu\n", (unsigned)(DELTA_KH > 0 ? DELTA_KH : 1)];
    [src appendFormat:@"#define M_DELTA_VH %uu\n", (unsigned)(DELTA_VH > 0 ? DELTA_VH : 1)];
    [src appendFormat:@"#define M_DELTA_V_PER_K %uu\n", (unsigned)(DELTA_V_PER_K > 0 ? DELTA_V_PER_K : 1)];
    [src appendFormat:@"#define M_DELTA_QKV %uu\n", (unsigned)(DELTA_QKV > 0 ? DELTA_QKV : 1)];
    [src appendFormat:@"#define M_DELTA_KS %uu\n", (unsigned)(DELTA_KS > 0 ? DELTA_KS : 1)];
    [src appendFormat:@"#define M_DELTA_VS %uu\n", (unsigned)(DELTA_VS > 0 ? DELTA_VS : 1)];
    [src appendFormat:@"#define M_ATTN_GRP %uu\n", (unsigned)(ATTN_GRP > 0 ? ATTN_GRP : 1)];
    [src appendFormat:@"#define M_ATTN_INV_SQRT_HD (%.9ef)\n", (double)(ATTN_INV_SQRT_HD)];
    [src appendFormat:@"#define M_ATTN_KVS %uu\n", (unsigned)ATTN_KVS];
    [src appendFormat:@"#define M_ATTN_QPACK %uu\n", (unsigned)ATTN_QPACK];
    [src appendFormat:@"#define M_ATTN_OUTPUT_GATE %d\n", (int)HAS_ATTN_OUTPUT_GATE];
    [src appendFormat:@"#define M_KV_INT8 %d\n", (int)MODEL_KV_INT8];
    [src appendFormat:@"#define M_C_FINE %uu\n", (unsigned)C_FINE];
    [src appendFormat:@"#define M_PWL_ACT_MODE %d\n", (int)PWL_ACT_MODE];
    [src appendFormat:@"#define M_ENABLE_HORIZONTAL_FUSION %d\n", (int)ENABLE_HORIZONTAL_FUSION];
    [src appendFormat:@"#define M_ENABLE_CROSS_LAYER_COLLAPSE %d\n", (int)ENABLE_CROSS_LAYER_COLLAPSE];
    [src appendFormat:@"#define M_ENABLE_VERTICAL_SRAM_MEGABLOCK %d\n", (int)ENABLE_VERTICAL_SRAM_MEGABLOCK];
    [src appendFormat:@"#define M_MEGABLOCK_MAX_SRAM_B %d\n\n", (int)MEGABLOCK_MAX_SRAM_B];

#ifdef EMBEDDED_METAL_SHADERS
    (void)shadersDir;
    [src appendString:[NSString stringWithUTF8String:EMBEDDED_METAL_SHADERS]];
#else
    const char *files[] = {
        "01_common_math.metal",
        "02a_quant_sb512_core.metal",
        "02b_quant_sb512_epilogue.metal",
        "02c_small_gemv_ab.metal",
        "02d_experiments_metal.metal",
#if HAS_DELTANET
        "03a_deltanet_ops.metal",
        "03b_deltanet_wy.metal",
#endif
        "04_attention_flash.metal",
        "05_lmhead_i8.metal",
        "06_qpack.metal",
    };
    size_t nFiles = sizeof(files) / sizeof(files[0]);

    for (size_t i = 0; i < nFiles; i++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", shadersDir, files[i]);
        NSError *rErr = nil;
        NSString *part = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path]
                                                   encoding:NSUTF8StringEncoding
                                                      error:&rErr];
        if (!part) {
            fprintf(stderr, "ERROR: cannot read shader %s: %s\n",
                    path, [[rErr localizedDescription] UTF8String]);
            return nil;
        }
        [src appendString:part];
        [src appendString:@"\n"];
    }
#endif

    /* Fast math lets the compiler reassociate per call site, which breaks the
     * B=1 vs B=k bit-identity of the batched kernels. */
    if (outHash) *outHash = shader_source_hash(src);
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal shader compile error: %s\n",
                [[err localizedDescription] UTF8String]);
        return nil;
    }
    return lib;
}

static id<MTLBinaryArchive> gShaderArchive;
static int gShaderArchiveAdded;
static int gShaderArchiveIsNew;

static id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "ERROR: missing Metal kernel '%s'\n", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    if (gShaderArchive && !gShaderArchiveIsNew) {
        if (@available(macOS 11.0, *)) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.binaryArchives = @[ gShaderArchive ];
            id<MTLComputePipelineState> cached =
                [dev newComputePipelineStateWithDescriptor:desc
                                                   options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
            if (cached) return cached;
        }
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        fprintf(stderr, "ERROR: pipeline '%s': %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    if (gShaderArchive) {
        if (@available(macOS 11.0, *)) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            NSError *addErr = nil;
            if ([gShaderArchive addComputePipelineFunctionsWithDescriptor:desc error:&addErr]) {
                gShaderArchiveAdded++;
            } else if (gShaderArchiveAdded == 0) {
                fprintf(stderr, "WARN: shader cache add failed for '%s' (%s)\n",
                        [name UTF8String],
                        addErr ? [[addErr localizedDescription] UTF8String] : "unknown");
            }
        }
    }
    return p;
}

static int init_pipelines(EngineContext *ctx, id<MTLLibrary> lib) {
    id<MTLDevice> dev = ctx->dev;
    EnginePipelines *P = &ctx->pipe;
    P->pRms         = make_pipe(dev, lib, @"rmsnorm_to_xt");
    P->pRmsInv      = make_pipe(dev, lib, @"rmsnorm_inv");
    P->pResRms      = make_pipe(dev, lib, @"res_add_rmsnorm_to_xt");
    P->pResRmsInv   = make_pipe(dev, lib, @"res_add_rmsnorm_inv");
    P->pScaleXT     = make_pipe(dev, lib, @"scale_to_xt_tiled");
    P->pCopyF32     = make_pipe(dev, lib, @"copy_f32");
    P->pAdd         = make_pipe(dev, lib, @"vec_add_f32");
    P->pAdd4        = make_pipe(dev, lib, @"vec_add_f32_v4");
    P->pSwiglu      = make_pipe(dev, lib, @"swiglu_to_xt");
    P->pSwigluTiled = make_pipe(dev, lib, @"swiglu_to_xt_tiled");
    P->pEmbGath     = make_pipe(dev, lib, @"embed_gather_f32");
    P->pEmbGathI8   = make_pipe(dev, lib, @"embed_gather_i8");
    P->pEmbGathQpack = make_pipe(dev, lib, @"embed_gather_qpack");
    P->pMtpCatQpack = make_pipe(dev, lib, @"mtp_concat_norm_gpu_qpack");
    P->pMtpCat      = make_pipe(dev, lib, @"mtp_concat_norm_gpu");
    P->pMtpCatI8    = make_pipe(dev, lib, @"mtp_concat_norm_gpu_i8");
    P->pSbK1        = make_pipe(dev, lib, @"sb512_k1_match");
    P->pSbB4        = make_pipe(dev, lib, @"sb512_xt_b4_4r");
    P->pSbB6        = make_pipe(dev, lib, @"sb512_xt_b6_4r");
    P->pSbB8        = make_pipe(dev, lib, @"sb512_xt_b8_4r");
    P->pSbB16       = make_pipe(dev, lib, @"sb512_mma_b16_64r");
    P->pSbB32       = make_pipe(dev, lib, @"sb512_mma_b32_64r");
    P->pSbB64       = make_pipe(dev, lib, @"sb512_mma_b64_64r");
    P->pSbB128r     = make_pipe(dev, lib, @"sb512_mma_b64_128r");
    P->pSbResK1     = make_pipe(dev, lib, @"sb512_res_rm_k1");
    P->pSbResB4     = make_pipe(dev, lib, @"sb512_res_rm_b4");
    P->pSbResB6     = make_pipe(dev, lib, @"sb512_res_rm_b6");
    P->pSbResB8     = make_pipe(dev, lib, @"sb512_res_rm_b8");
    P->pSbResB16    = make_pipe(dev, lib, @"sb512_res_rm_b16");
    P->pSbResB32    = make_pipe(dev, lib, @"sb512_res_rm_b32");
    P->pSbResB64    = make_pipe(dev, lib, @"sb512_res_rm_b64");
    P->pSbResB128   = make_pipe(dev, lib, @"sb512_res_rm_b128");
    P->pSbResB128e  = make_pipe(dev, lib, @"sb512_res_rm_b128e");
    P->pSbGateUpK1  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_k1");
    P->pSbGateUpB4  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b4");
    P->pSbGateUpB6  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b6");
    P->pSbGateUpB8  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b8");
    P->pSbGateUpB16 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b16");
    P->pSbGateUpB32 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b32");
    P->pSbGateUpB64 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b64");
    P->pSbGateUpB128 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b128");
    P->pSmallMv     = make_pipe(dev, lib, @"gemv_f32_small_xt");
    P->pSmallAbMma  = make_pipe(dev, lib, @"gemm_f32_ab_mma");
    P->pSmallAbFused = make_pipe(dev, lib, @"gemv_f32_ab_fused_xt");
#if HAS_DELTANET
    P->pDConv       = make_pipe(dev, lib, @"deltanet_conv_tree");
    P->pDQK         = make_pipe(dev, lib, @"deltanet_qk_l2norm_batch");
    P->pDRec        = make_pipe(dev, lib, @"deltanet_recurrence_tree");
    P->pDPrefChunk  = make_pipe(dev, lib, @"deltanet_prefill_chunk");
    P->pDPrefNorm   = make_pipe(dev, lib, @"deltanet_chunk_norm_gate");
    P->pDCommit     = make_pipe(dev, lib, @"deltanet_commit_path");
    P->pDWyB8       = make_pipe(dev, lib, @"deltanet_chunkwise_wy_b8");
    P->pDWyB16      = make_pipe(dev, lib, @"deltanet_chunkwise_wy_b16");
    P->pDCommitWy   = make_pipe(dev, lib, @"deltanet_commit_wy");
#endif
    P->pPrepKV      = make_pipe(dev, lib, @"attn_prep_kv_tree");
    P->pFlash       = make_pipe(dev, lib, @"attn_flash_tree");
    P->pFlashAot    = make_pipe(dev, lib, @"attn_flash_tree_aot");
    P->pFlashPref   = make_pipe(dev, lib, @"attn_flash_prefill_mma");
    P->pPrepMtp2    = make_pipe(dev, lib, @"attn_prep_kv_mtp2");
    P->pFlMtp2      = make_pipe(dev, lib, @"attn_flash_mtp2");
    P->pFlMtp2Aot   = make_pipe(dev, lib, @"attn_flash_mtp2_aot");
    P->pFlashGqa2S  = make_pipe(dev, lib, @"attn_flash_tree_gqa2_split");
    P->pFlashMerge2 = make_pipe(dev, lib, @"attn_flash_merge_gqa2");
    P->pExactMma    = make_pipe(dev, lib, @"exact_lmhead_i8_mma_xt");
    P->pExactQpack  = make_pipe(dev, lib, @"exact_lmhead_qpack_xt");
    P->pExactArg    = make_pipe(dev, lib, @"exact_argmax_batch");
    P->pMipsF       = make_pipe(dev, lib, @"mips_score_fine_xt");
    P->pMipsTK      = make_pipe(dev, lib, @"select_top_k_64");
    P->pMipsPr      = make_pipe(dev, lib, @"mips_probe_exact_i8_xt");
    P->pMipsProbeQpack = make_pipe(dev, lib, @"mips_probe_qpack_xt");
    P->pMipsTop2    = make_pipe(dev, lib, @"reduce_top2_distinct");
#if ENABLE_HORIZONTAL_FUSION
    P->pSbH2K1      = make_pipe(dev, lib, @"sb512_hsuper2_k1");
    P->pSbH2B4      = make_pipe(dev, lib, @"sb512_hsuper2_b4");
    P->pSbH2B6      = make_pipe(dev, lib, @"sb512_hsuper2_b6");
    P->pSbH2B8      = make_pipe(dev, lib, @"sb512_hsuper2_b8");
    P->pSbH3K1      = make_pipe(dev, lib, @"sb512_hsuper3_k1");
    P->pSbH3B4      = make_pipe(dev, lib, @"sb512_hsuper3_b4");
    P->pSbH3B6      = make_pipe(dev, lib, @"sb512_hsuper3_b6");
    P->pSbH3B8      = make_pipe(dev, lib, @"sb512_hsuper3_b8");
#endif
#if ENABLE_CROSS_LAYER_COLLAPSE
    P->pColF16      = make_pipe(dev, lib, @"collapse_f16_xt");
    P->pColLr1      = make_pipe(dev, lib, @"collapse_lr_stage1");
#endif

    if (!P->pRms || !P->pRmsInv || !P->pResRms || !P->pResRmsInv || !P->pScaleXT ||
        !P->pCopyF32 || !P->pAdd || !P->pAdd4 || !P->pSwiglu || !P->pSwigluTiled || !P->pEmbGath || !P->pMtpCat ||
        !P->pEmbGathI8 || !P->pMtpCatI8 ||
        !P->pSbK1 || !P->pSbB4 || !P->pSbB6 || !P->pSbB8 || !P->pSbB16 || !P->pSbB32 || !P->pSbB64 ||
        !P->pSbB128r ||
        !P->pSbResK1 || !P->pSbResB4 || !P->pSbResB6 || !P->pSbResB8 || !P->pSbResB16 || !P->pSbResB32 || !P->pSbResB64 ||
        !P->pSbResB128 || !P->pSbResB128e ||
        !P->pSbGateUpK1 || !P->pSbGateUpB4 || !P->pSbGateUpB6 || !P->pSbGateUpB8 || !P->pSbGateUpB16 || !P->pSbGateUpB32 || !P->pSbGateUpB64 ||
        !P->pSbGateUpB128 ||
        !P->pSmallMv || !P->pSmallAbMma || !P->pSmallAbFused ||
        !P->pPrepKV || !P->pFlash || !P->pFlashAot || !P->pFlashPref || !P->pPrepMtp2 || !P->pFlMtp2 || !P->pFlMtp2Aot ||
        !P->pFlashGqa2S || !P->pFlashMerge2 ||
        !P->pExactMma || !P->pExactArg ||
        !P->pMipsF || !P->pMipsTK || !P->pMipsPr || !P->pMipsTop2) {
        return -1;
    }
#if HAS_DELTANET
    if (!P->pDConv || !P->pDQK || !P->pDRec || !P->pDPrefChunk || !P->pDPrefNorm || !P->pDCommit ||
        !P->pDWyB8 || !P->pDWyB16 || !P->pDCommitWy) return -1;
#endif
#if ENABLE_HORIZONTAL_FUSION
    if (!P->pSbH2K1 || !P->pSbH2B4 || !P->pSbH2B6 || !P->pSbH2B8 ||
        !P->pSbH3K1 || !P->pSbH3B4 || !P->pSbH3B6 || !P->pSbH3B8) return -1;
#endif
#if ENABLE_CROSS_LAYER_COLLAPSE
    if (!P->pColF16 || !P->pColLr1) return -1;
#endif
    return 0;
}

static int cmp_u32_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) - (x > y);
}

/* The MIPS kernels index ExactW by tokIds[rowMap[i]] and write up to the K largest clusters into rowMap;
 * rowMap is sized here for the worst case K = MIPS_MAX_K. */
static int validate_mips_index(const uint8_t *lmBase, EngineContext *ctx) {
    uint32_t offs[C_FINE + 1];
    memcpy(offs, lmBase + ctx->lmFineOffOff, sizeof(offs));
    if (offs[0] != 0u || offs[C_FINE] != ctx->totalPacked) {
        fprintf(stderr, "ERROR: MIPS cluster offsets span [%u, %u), expected [0, %u)\n",
                offs[0], offs[C_FINE], ctx->totalPacked);
        return -1;
    }
    uint32_t sizes[C_FINE];
    for (uint32_t c = 0; c < C_FINE; c++) {
        if (offs[c + 1u] < offs[c]) {
            fprintf(stderr, "ERROR: MIPS cluster offsets decrease at cluster %u\n", c);
            return -1;
        }
        sizes[c] = offs[c + 1u] - offs[c];
    }
    qsort(sizes, C_FINE, sizeof(uint32_t), cmp_u32_desc);
    uint64_t worst = 0;
    for (uint32_t k = 0; k < MIPS_MAX_K && k < C_FINE; k++) worst += sizes[k];
    if (worst == 0u || worst > ctx->totalPacked) {
        fprintf(stderr, "ERROR: invalid MIPS cluster sizes (largest %u hold %llu of %u rows)\n",
                (unsigned)MIPS_MAX_K, (unsigned long long)worst, ctx->totalPacked);
        return -1;
    }
    ctx->mipsRowCap = (uint32_t)worst;
    const uint8_t *tokIds = lmBase + ctx->lmTokIdsOff;
    for (uint32_t i = 0; i < ctx->totalPacked; i++) {
        uint32_t t;
        memcpy(&t, tokIds + (size_t)i * 4u, 4);
        if (t >= VOCAB) {
            fprintf(stderr, "ERROR: MIPS token id %u at row %u is out of range\n", t, i);
            return -1;
        }
    }
    return 0;
}

static int load_embedding_weights(EngineContext *ctx, size_t *hotMinOff, size_t *hotMaxEnd) {
    size_t embSz = 0;
#if MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q6 || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q5 \
    || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q4 || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q3 \
    || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q2
    ctx->bufEmbed = load_named_weight(ctx, "embed_qpack.bin", 0, &embSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufEmbed) return -1;
    QpackHeader qh;
    if (embSz < sizeof(qh)) {
        fprintf(stderr, "ERROR: truncated embed_qpack.bin\n");
        return -1;
    }
    memcpy(&qh, [ctx->bufEmbed contents], sizeof(qh));
    if (qh.magic != QPACK_MAGIC || qh.rows != VOCAB || qh.cols != HIDDEN ||
        qh.bits < 2u || qh.bits > 6u || qh.levels != (1u << qh.bits) ||
        qh.dataOff >= embSz || (uint64_t)qh.dataOff + (uint64_t)qh.rows * qpack_row_bytes(HIDDEN, qh.bits) > embSz) {
        fprintf(stderr, "ERROR: invalid embed_qpack.bin header\n");
        return -1;
    }
    ctx->embedQpack = 1;
    ctx->embedBits = qh.bits;
    ctx->embedLevels = qh.levels;
    ctx->embedRowBytes = qpack_row_bytes(HIDDEN, qh.bits);
    ctx->embedDataOff = qh.dataOff;
    ctx->embedCbOff = qh.cbOff;
    ctx->embedAligned = align_page_sz(embSz);
    return 0;
#elif MODEL_EMBED_CODEC == MODEL_CODEC_B8
    ctx->bufEmbed = load_named_weight(ctx, "embed_i8.bin", 0, &embSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufEmbed) return -1;
    EmbedI8Header eh;
    if (embSz < sizeof(eh)) {
        fprintf(stderr, "ERROR: truncated embed_i8.bin\n");
        return -1;
    }
    memcpy(&eh, [ctx->bufEmbed contents], sizeof(eh));
    if (eh.magic != EMB8_MAGIC || eh.version != 1u || eh.rows != VOCAB || eh.cols != HIDDEN ||
        eh.groupSize == 0u || (HIDDEN % eh.groupSize) != 0u || eh.dataOff >= embSz ||
        eh.scaleOff >= embSz ||
        (size_t)eh.scaleOff + (size_t)eh.rows * (size_t)(HIDDEN / eh.groupSize) * 2u > embSz) {
        fprintf(stderr, "ERROR: invalid embed_i8.bin header\n");
        return -1;
    }
    ctx->embedI8 = 1;
    ctx->embedDataOff = eh.dataOff;
    ctx->embedScaleOff = eh.scaleOff;
    ctx->embedAligned = align_page_sz(embSz);
    return 0;
#else
    ctx->bufEmbed = load_named_weight(ctx, "embed_fp16.bin", 0, &embSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufEmbed) return -1;
    ctx->embedH = (__fp16 *)[ctx->bufEmbed contents];
    ctx->embedAligned = align_page_sz(embSz);
    return 0;
#endif
}

static int load_lmhead_weights(EngineContext *ctx, size_t *hotMinOff, size_t *hotMaxEnd) {
#if MODEL_LMHEAD_CODEC == MODEL_CODEC_EXACT_I8
    ctx->bufLmPack = load_named_weight(ctx, "lm_head_exact_i8.bin", 1, &ctx->lmFileSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufLmPack) return -1;
    const uint8_t *base = (const uint8_t *)[ctx->bufLmPack contents];
    size_t sz = ctx->lmFileSz;
    uint32_t hdr[8];
    if (sz < sizeof(hdr)) {
        fprintf(stderr, "ERROR: lm_head_exact_i8.bin is truncated (%zu B)\n", sz);
        return -1;
    }
    memcpy(hdr, base, sizeof(hdr));
    if (hdr[0] != LM8_MAGIC || hdr[1] != VOCAB || hdr[2] != HIDDEN || hdr[3] != C_FINE) {
        fprintf(stderr, "ERROR: invalid LM81 header (magic=0x%x vocab=%u hidden=%u cFine=%u)\n",
                hdr[0], hdr[1], hdr[2], hdr[3]);
        return -1;
    }
    ctx->lmCodec = MODEL_CODEC_EXACT_I8;
    ctx->totalPacked = hdr[4];
    size_t off = sizeof(hdr);
    ctx->lmWOff = off; off += (size_t)VOCAB * HIDDEN;
    ctx->lmScOff = off; off += (size_t)VOCAB * 4;
    ctx->lmFineCOff = off; off += (size_t)C_FINE * HIDDEN * 2;
    ctx->lmFineOffOff = off; off += (size_t)(C_FINE + 1) * 4;
    ctx->lmTokIdsOff = off; off += (size_t)ctx->totalPacked * 4;
    if (off > sz) {
        fprintf(stderr, "ERROR: lm_head_exact_i8.bin needs %zu B, file has %zu B\n", off, sz);
        return -1;
    }
    return validate_mips_index(base, ctx);
#elif MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q6 || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q5 \
    || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q4 || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q3 \
    || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q2
    ctx->bufLmPack = load_named_weight(ctx, "lm_head_qpack.bin", 1, &ctx->lmFileSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufLmPack) return -1;
    const uint8_t *base = (const uint8_t *)[ctx->bufLmPack contents];
    size_t sz = ctx->lmFileSz;
    QpackHeader qh;
    if (sz < sizeof(qh)) {
        fprintf(stderr, "ERROR: lm_head_qpack.bin is truncated\n");
        return -1;
    }
    memcpy(&qh, base, sizeof(qh));
    size_t need = (size_t)qh.tokIdsOff + (size_t)qh.totalPacked * 4u;
    if (qh.magic != QPACK_MAGIC || qh.rows != VOCAB || qh.cols != HIDDEN ||
        qh.bits < 2u || qh.bits > 6u || qh.levels != (1u << qh.bits) ||
        qh.totalPacked > VOCAB || qh.dataOff >= sz || need > sz ||
        (qh.flags & QPACK_FLAG_CLUSTERED) == 0u) {
        fprintf(stderr, "ERROR: invalid lm_head_qpack.bin header\n");
        return -1;
    }
    ctx->lmCodec = (int)MODEL_LMHEAD_CODEC;
    ctx->lmBits = qh.bits;
    ctx->lmLevels = qh.levels;
    ctx->lmRowBytes = qpack_row_bytes(HIDDEN, qh.bits);
    ctx->lmCbOff = qh.cbOff;
    ctx->lmDataOff = qh.dataOff;
    ctx->lmFineCOff = qh.fineCOff;
    ctx->lmFineOffOff = qh.fineOffOff;
    ctx->lmTokIdsOff = qh.tokIdsOff;
    ctx->totalPacked = qh.totalPacked;
    return validate_mips_index(base, ctx);
#else
    fprintf(stderr, "ERROR: unsupported lm_head codec id=%d\n", (int)MODEL_LMHEAD_CODEC);
    return -1;
#endif
}

static int load_weights(EngineContext *ctx) {
    const char *wDir = ctx->cfg.weightsDir;
    const char *bundledBpe = "bpe_encoder.bin";
    char path[1024];

#if MODEL_WEIGHT_CODEC != MODEL_CODEC_SB512_Q4
    fprintf(stderr,
            "ERROR: unsupported layer weight codec id=%d; the metal backend implements %d (sb512_q4)\n",
            (int)MODEL_WEIGHT_CODEC, (int)MODEL_CODEC_SB512_Q4);
    return -1;
#endif

    int bundleStatus = try_open_bundle(ctx, wDir);
    if (bundleStatus < 0) return -1;

    if (ctx->usingBundle) {
        const LmwEntry *be = bundle_find_entry(ctx, bundledBpe);
        if (be && bpe_load_mem(&ctx->bpe, ctx->bundleBase + be->offset, (size_t)be->size) != 0) {
            fprintf(stderr, "ERROR: bpe_encoder.bin in the weights bundle is invalid\n");
            return -1;
        }
    } else {
        snprintf(path, sizeof(path), "%s/bpe_encoder.bin", wDir);
        if (access(path, R_OK) == 0 && bpe_load_file(&ctx->bpe, path) != 0) {
            fprintf(stderr, "ERROR: %s is invalid\n", path);
            return -1;
        }
    }
    if (ctx->bpe.loaded) {
        for (int e = 0; e < 3; e++) {
            ctx->state->effortVecLen[e] =
                bpe_encode_effort_prefix(&ctx->bpe, e, ctx->state->effortVec[e], 64u);
        }
        ctx->state->bpeLoaded = 1;
    }

    size_t hotMinOff = (size_t)-1;
    size_t hotMaxEnd = 0;

#if MODEL_EMBED_CODEC != MODEL_CODEC_B8 && MODEL_EMBED_CODEC != MODEL_CODEC_F16 \
    && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q6 && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q5 \
    && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q4 && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q3 \
    && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q2
    fprintf(stderr, "ERROR: unsupported embedding codec id=%d\n", (int)MODEL_EMBED_CODEC);
    return -1;
#endif
    if (load_embedding_weights(ctx, &hotMinOff, &hotMaxEnd) != 0) return -1;

    size_t fnSz = 0;
    ctx->bufFinalNorm = load_named_weight(ctx, "final_norm.f32", 1, &fnSz, &hotMinOff, &hotMaxEnd);
    if (!ctx->bufFinalNorm) return -1;

    ctx->totalLayerBytes = 0;
    int nDelta = 0, nAttn = 0;
    for (int l = 0; l < NUM_LAYERS; l++) {
        char name[64];
        snprintf(name, sizeof(name), "layer_%02d.bin", l);
        size_t sz = 0;
        LayerPack *L = &ctx->layers[l];
        const LayerLayout *LL = &MODEL_LAYER_LAYOUTS[l];
        L->buf = load_named_weight(ctx, name, 1, &sz, &hotMinOff, &hotMaxEnd);
        if (!L->buf) return -1;
        ctx->totalLayerBytes += sz;
        const uint8_t *base = (const uint8_t *)[L->buf contents];
        if (sz < 16u) {
            fprintf(stderr, "ERROR: %s is truncated (%zu B)\n", name, sz);
            return -1;
        }
        uint32_t hdr[4];
        memcpy(hdr, base, sizeof(hdr));
        L->kind = hdr[0];
        L->layerIdx = hdr[1];
        if (hdr[2] != LAYER_FILE_MARKER) {
            fprintf(stderr, "ERROR: %s has unknown layer file marker %u (want %u)\n", name, hdr[2],
                    LAYER_FILE_MARKER);
            return -1;
        }
        if (L->kind != (uint32_t)MODEL_LAYER_TYPES[l] || L->layerIdx != (uint32_t)l) {
            fprintf(stderr, "ERROR: %s has kind=%u index=%u, expected kind=%u index=%d\n", name,
                    L->kind, L->layerIdx, (unsigned)MODEL_LAYER_TYPES[l], l);
            return -1;
        }
        if (LL->magic != LAYER_LAYOUT_MAGIC || LL->kind != L->kind || LL->layerIdx != L->layerIdx ||
            LL->bytes != sz) {
            fprintf(stderr,
                    "ERROR: %s layout mismatch (magic=0x%x kind=%u idx=%u bytes=%u; file %zu B)\n",
                    name, LL->magic, LL->kind, LL->layerIdx, LL->bytes, sz);
            return -1;
        }
        L->inNormOff = LL->inNormOff;
        L->postNormOff = LL->postNormOff;
        L->convWOff = LL->convWOff;
        L->aLogOff = LL->aLogOff;
        L->dtBiasOff = LL->dtBiasOff;
        L->headNormOff = LL->headNormOff;
        L->wAOff = LL->wAOff;
        L->wBOff = LL->wBOff;
        L->qNormOff = LL->qNormOff;
        L->kNormOff = LL->kNormOff;
        int bad = 0;
        if (L->kind == 0) {
            ctx->deltaIdOf[l] = nDelta++;
            ctx->attnIdOf[l] = -1;
            bad |= parse_sb_at(base, sz, LL->wQkv.offset, LL->wQkv.rows, LL->wQkv.cols, name,
                               "in_proj_qkv", &L->wQkv);
            bad |= parse_sb_at(base, sz, LL->wZ.offset, LL->wZ.rows, LL->wZ.cols, name,
                               "in_proj_z", &L->wZ);
            bad |= parse_sb_at(base, sz, LL->wO.offset, LL->wO.rows, LL->wO.cols, name,
                               "out_proj", &L->wO);
        } else {
            ctx->attnIdOf[l] = nAttn++;
            ctx->deltaIdOf[l] = -1;
            bad |= parse_sb_at(base, sz, LL->wQ.offset, LL->wQ.rows, LL->wQ.cols, name,
                               "q_proj", &L->wQ);
            bad |= parse_sb_at(base, sz, LL->wK.offset, LL->wK.rows, LL->wK.cols, name,
                               "k_proj", &L->wK);
            bad |= parse_sb_at(base, sz, LL->wV.offset, LL->wV.rows, LL->wV.cols, name,
                               "v_proj", &L->wV);
            bad |= parse_sb_at(base, sz, LL->wO.offset, LL->wO.rows, LL->wO.cols, name,
                               "o_proj", &L->wO);
        }
        bad |= parse_sb_at(base, sz, LL->wGate.offset, LL->wGate.rows, LL->wGate.cols, name,
                           "gate_proj", &L->wGate);
        bad |= parse_sb_at(base, sz, LL->wUp.offset, LL->wUp.rows, LL->wUp.cols, name,
                           "up_proj", &L->wUp);
        bad |= parse_sb_at(base, sz, LL->wDown.offset, LL->wDown.rows, LL->wDown.cols, name,
                           "down_proj", &L->wDown);
        if (bad) return -1;
    }

#if HAS_MTP
    ctx->mtpBytes = 0;
    if (weight_exists(ctx, "mtp_layer.bin")) {
        ctx->mtp.buf =
            load_named_weight(ctx, "mtp_layer.bin", 1, &ctx->mtpBytes, &hotMinOff, &hotMaxEnd);
        if (!ctx->mtp.buf) return -1;
        const uint8_t *base = (const uint8_t *)[ctx->mtp.buf contents];
        size_t sz = ctx->mtpBytes;
        const MtpLayout *ML = &MODEL_MTP_LAYOUT;
        if (sz < 16u || ML->magic != LAYER_LAYOUT_MAGIC || ML->bytes != sz) {
            fprintf(stderr, "ERROR: mtp_layer.bin layout mismatch (%zu B vs %u B)\n", sz,
                    ML->bytes);
            return -1;
        }
        uint32_t hdr[4];
        memcpy(hdr, base, sizeof(hdr));
        ctx->mtp.gSize = hdr[0];
        ctx->mtp.concatOrder = hdr[1];
        ctx->mtp.ropeOffset = hdr[2];
        ctx->mtp.preNormEmbOff = ML->preNormEmbOff;
        ctx->mtp.preNormHidOff = ML->preNormHidOff;
        ctx->mtp.inNormOff = ML->inNormOff;
        ctx->mtp.postNormOff = ML->postNormOff;
        ctx->mtp.qNormOff = ML->qNormOff;
        ctx->mtp.kNormOff = ML->kNormOff;
        ctx->mtp.outNormOff = ML->outNormOff;
        const char *f = "mtp_layer.bin";
        int bad = 0;
        bad |= parse_sb_at(base, sz, ML->fc.offset, ML->fc.rows, ML->fc.cols, f, "fc",
                           &ctx->mtp.fc);
        bad |= parse_sb_at(base, sz, ML->wQ.offset, ML->wQ.rows, ML->wQ.cols, f, "q_proj",
                           &ctx->mtp.wQ);
        bad |= parse_sb_at(base, sz, ML->wK.offset, ML->wK.rows, ML->wK.cols, f, "k_proj",
                           &ctx->mtp.wK);
        bad |= parse_sb_at(base, sz, ML->wV.offset, ML->wV.rows, ML->wV.cols, f, "v_proj",
                           &ctx->mtp.wV);
        bad |= parse_sb_at(base, sz, ML->wO.offset, ML->wO.rows, ML->wO.cols, f, "o_proj",
                           &ctx->mtp.wO);
        bad |= parse_sb_at(base, sz, ML->wGate.offset, ML->wGate.rows, ML->wGate.cols, f,
                           "gate_proj", &ctx->mtp.wGate);
        bad |= parse_sb_at(base, sz, ML->wUp.offset, ML->wUp.rows, ML->wUp.cols, f, "up_proj",
                           &ctx->mtp.wUp);
        bad |= parse_sb_at(base, sz, ML->wDown.offset, ML->wDown.rows, ML->wDown.cols, f,
                           "down_proj", &ctx->mtp.wDown);
        if (bad) return -1;
    } else if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT) {
        fprintf(stderr, "ERROR: mode=%s requires mtp_layer.bin\n", ctx->cfg.modeStr);
        return -1;
    }
#endif

    ctx->lmFileSz = 0;
    if (load_lmhead_weights(ctx, &hotMinOff, &hotMaxEnd) != 0) return -1;

    if (ctx->usingBundle && hotMaxEnd > hotMinOff) {
        size_t hotSpan = hotMaxEnd - hotMinOff;
        madvise(ctx->bundleBase + hotMinOff, hotSpan, MADV_WILLNEED);
        try_mlock_range(ctx->bundleBase + hotMinOff, hotSpan, ctx->cfg.useMlock, &ctx->lockedBytes);
    }
    return 0;
}

static int alloc_runtime_buffers(EngineContext *ctx) {
    id<MTLDevice> dev = ctx->dev;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    MTLResourceOptions privOpts = MTLResourceStorageModePrivate;
    int lockRuntimeKv = (ctx->cfg.useMlock && ctx->cfg.useMlockKv) ? 1 : 0;
    uint32_t cap = ctx->prefillCap;

    float invFreqHost[ROPE_HALF];
    for (int r = 0; r < ROPE_HALF; r++) {
        invFreqHost[r] = (float)(1.0 / pow(ROPE_THETA, (2.0 * r) / (double)ROPE_DIM));
    }
    ctx->bufInvFreq = [dev newBufferWithBytes:invFreqHost length:sizeof(invFreqHost) options:opts];
    {
        size_t half = (size_t)ROPE_HALF;
        size_t count = (size_t)ctx->cfg.maxCtx * half;
        ctx->bufRopeTab = [dev newBufferWithLength:count * 2u * sizeof(float) options:opts];
        if (!ctx->bufRopeTab) return -1;
        float *tab = (float *)[ctx->bufRopeTab contents];
        for (uint32_t pos = 0; pos < ctx->cfg.maxCtx; pos++) {
            for (size_t d = 0; d < half; d++) {
                float ang = (float)pos * invFreqHost[d];
                tab[(size_t)pos * half + d] = cosf(ang);
                tab[count + (size_t)pos * half + d] = sinf(ang);
            }
        }
    }

#if HAS_DELTANET
    ctx->deltaMSlotBytes     = (size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4;
    ctx->deltaCSlotBytes     = (size_t)DELTA_QKV * DELTA_CONV * 4;
    ctx->deltaMBytesPerLayer = (size_t)2u * ctx->deltaMSlotBytes;
    ctx->deltaCBytesPerLayer = (size_t)RING_SLOTS * ctx->deltaCSlotBytes;
    for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
        ctx->bufDeltaM[i] = [dev newBufferWithLength:ctx->deltaMBytesPerLayer options:opts];
        ctx->bufDeltaC[i] = [dev newBufferWithLength:ctx->deltaCBytesPerLayer options:opts];
        try_mlock_range([ctx->bufDeltaM[i] contents], ctx->deltaMBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufDeltaC[i] contents], ctx->deltaCBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
    }
    ctx->repKStride  = (size_t)MAX_B * DELTA_KH * DELTA_HD * 4;
    ctx->repVStride  = (size_t)MAX_B * DELTA_VS * 4;
    ctx->repABStride = (size_t)MAX_B * DELTA_VH * 4;
    ctx->bufRepK = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repKStride  options:privOpts];
    ctx->bufRepV = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repVStride  options:privOpts];
    ctx->bufRepA = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repABStride options:privOpts];
    ctx->bufRepB = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repABStride options:privOpts];
#endif

    size_t kvBytesPerLayer = (size_t)ATTN_KVH * ctx->cfg.maxCtx * ATTN_HD * sizeof(__fp16);
#if MODEL_KV_INT8
    kvBytesPerLayer = (size_t)ATTN_KVH * ctx->cfg.maxCtx * ATTN_HD;
#endif
    size_t kvScaleBytes = (size_t)ATTN_KVH * ctx->cfg.maxCtx * sizeof(float);
    for (int i = 0; i < ATTN_KV_TOTAL_SLOTS; i++) {
        ctx->bufKCache[i] = [dev newBufferWithLength:kvBytesPerLayer options:opts];
        ctx->bufVCache[i] = [dev newBufferWithLength:kvBytesPerLayer options:opts];
        try_mlock_range([ctx->bufKCache[i] contents], kvBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufVCache[i] contents], kvBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
#if MODEL_KV_INT8
        ctx->bufKScale[i] = [dev newBufferWithLength:kvScaleBytes options:opts];
        ctx->bufVScale[i] = [dev newBufferWithLength:kvScaleBytes options:opts];
        try_mlock_range([ctx->bufKScale[i] contents], kvScaleBytes, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufVScale[i] contents], kvScaleBytes, lockRuntimeKv, &ctx->lockedBytes);
#endif
    }

    size_t qkvDim = max_sz((size_t)ATTN_QPACK, (size_t)max_sz(DELTA_QKV, 1));
    size_t mixDim = max_sz((size_t)ATTN_OS, (size_t)max_sz(DELTA_VS, 1));
    ctx->bInToks = [dev newBufferWithLength:(size_t)cap * 4 options:opts];
    ctx->bH      = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:opts];
    ctx->bR      = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:privOpts];
    ctx->bRmsInv = [dev newBufferWithLength:(size_t)cap * 4 options:privOpts];
    ctx->bXnXT   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 2 options:privOpts];
    ctx->bQkv    = [dev newBufferWithLength:(size_t)cap * qkvDim * 4 options:privOpts];
    ctx->bZ      = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_VS, 1) * 4 options:privOpts];
    ctx->bA      = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_VH, 1) * 4 options:privOpts];
    ctx->bB      = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_VH, 1) * 4 options:privOpts];
    ctx->bKraw   = [dev newBufferWithLength:(size_t)cap * ATTN_KVS * 4 options:privOpts];
    ctx->bVraw   = [dev newBufferWithLength:(size_t)cap * ATTN_KVS * 4 options:privOpts];
    ctx->bMixed  = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_QKV, 1) * 4 options:privOpts];
    ctx->bQn     = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_KS, 1) * 4 options:privOpts];
    ctx->bKn     = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_KS, 1) * 4 options:privOpts];
    ctx->bMixXT  = [dev newBufferWithLength:(size_t)cap * mixDim * 2 options:privOpts];
    ctx->bOout   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:privOpts];
    ctx->bGate   = [dev newBufferWithLength:(size_t)cap * INTER * 4 options:privOpts];
    ctx->bUp     = [dev newBufferWithLength:(size_t)cap * INTER * 4 options:privOpts];
    ctx->bActXT  = [dev newBufferWithLength:(size_t)cap * INTER * 2 options:privOpts];
    ctx->bDown   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:privOpts];

    ctx->bMtpCat = [dev newBufferWithLength:(size_t)cap * HIDDEN * 2 * 2 options:privOpts];
    ctx->bMtpH   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:opts];
    ctx->bMtpTok = [dev newBufferWithLength:(size_t)cap * 4 options:opts];
    ctx->bMtpT2  = [dev newBufferWithLength:16 * sizeof(Top2Host) options:opts];
    ctx->bDummyU = [dev newBufferWithLength:16 options:privOpts];

    ctx->bWarmH   = [dev newBufferWithLength:(size_t)64 * HIDDEN * 4 options:opts];
    ctx->bWarmTok = [dev newBufferWithLength:(size_t)(cap + 1u) * 4 options:opts];
    ctx->bPrefToks = [dev newBufferWithLength:(size_t)4 * (size_t)(cap + 1u) * 4 options:opts];
    ctx->warmCap = 64u;

    ctx->bExactSc  = [dev newBufferWithLength:(size_t)MAX_B * VOCAB * 4 options:opts];
    ctx->bFScores  = [dev newBufferWithLength:(size_t)C_FINE * 4 options:privOpts];
    ctx->bRowMap   = [dev newBufferWithLength:(size_t)ctx->mipsRowCap * 4 options:privOpts];
    ctx->bRowCnt   = [dev newBufferWithLength:16 options:privOpts];
    ctx->bDispArgs = [dev newBufferWithLength:16 options:privOpts];
    ctx->bPScore   = [dev newBufferWithLength:(size_t)ctx->mipsRowCap * 4 options:privOpts];
    ctx->bBestTok  = [dev newBufferWithLength:(size_t)MAX_B * 4 options:opts];
    ctx->bFlashPart = [dev newBufferWithLength:(size_t)(ATTN_QH / 2u) * MAX_B * 8u * 516u * sizeof(float) options:privOpts];
    return (ctx->bBestTok && ctx->bExactSc && ctx->bFlashPart) ? 0 : -1;
}

static const char *lmhead_label(int mode) {
    if (mode == LMHEAD_EXACT_I8) return "Exact INT8 lm_head";
    if (mode == LMHEAD_AUTO)     return "Auto INT8 lm_head";
    return "Shared MIPS INT8";
}

#if ENABLE_CROSS_LAYER_COLLAPSE
#define METAL_CLW1_MAGIC 0x31574C43u
typedef struct { uint32_t magic, version, hidden, numPairs; } Clw1FileHdr;
typedef struct { uint32_t firstLayer, secondLayer, rank, strategyId; float relError, cosSim; } Clw1PairHdr;

static int load_collapse_weights_metal(EngineContext *ctx) {
    for (int l = 0; l < NUM_LAYERS; l++) ctx->collapsePairIndexOf[l] = -1;
    if (!ctx->cfg.collapseWeightsPath) return 0;
    FILE *fp = fopen(ctx->cfg.collapseWeightsPath, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open --collapse-weights=%s\n", ctx->cfg.collapseWeightsPath);
        return -1;
    }
    Clw1FileHdr fh;
    if (fread(&fh, sizeof(fh), 1, fp) != 1 || fh.magic != METAL_CLW1_MAGIC ||
        fh.version != 1u || fh.hidden != HIDDEN || fh.numPairs > NUM_LAYERS) {
        fprintf(stderr, "ERROR: invalid CLW1 header in %s\n", ctx->cfg.collapseWeightsPath);
        fclose(fp);
        return -1;
    }
    ctx->collapseNumPairs = fh.numPairs;
    for (uint32_t i = 0; i < fh.numPairs; i++) {
        Clw1PairHdr ph;
        if (fread(&ph, sizeof(ph), 1, fp) != 1 || ph.firstLayer >= NUM_LAYERS) {
            fclose(fp);
            return -1;
        }
        CollapsePairMetal *e = &ctx->collapsePairs[i];
        e->firstLayer = (int)ph.firstLayer;
        e->secondLayer = (int)ph.secondLayer;
        e->rank = ph.rank;
        e->strategyId = ph.strategyId;
        e->relError = ph.relError;
        e->cosSim = ph.cosSim;
        if (ph.rank > ctx->collapseMaxRank) ctx->collapseMaxRank = ph.rank;
        if (ph.strategyId != 2u) {
            if (ph.rank == 0u) {
                size_t bytes = (size_t)HIDDEN * HIDDEN * 2u;
                e->bufW = [ctx->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                if (!e->bufW || fread([e->bufW contents], 1, bytes, fp) != bytes) { fclose(fp); return -1; }
                ctx->collapseBytes += bytes;
            } else {
                size_t vtB = (size_t)ph.rank * HIDDEN * 2u;
                size_t uB  = (size_t)HIDDEN * ph.rank * 2u;
                e->bufVt = [ctx->dev newBufferWithLength:vtB options:MTLResourceStorageModeShared];
                e->bufU  = [ctx->dev newBufferWithLength:uB  options:MTLResourceStorageModeShared];
                if (!e->bufVt || !e->bufU ||
                    fread([e->bufVt contents], 1, vtB, fp) != vtB ||
                    fread([e->bufU contents], 1, uB, fp) != uB) { fclose(fp); return -1; }
                ctx->collapseBytes += vtB + uB;
            }
        }
        size_t bB = (size_t)HIDDEN * 4u;
        e->bufBias = [ctx->dev newBufferWithLength:bB options:MTLResourceStorageModeShared];
        if (!e->bufBias || fread([e->bufBias contents], 1, bB, fp) != bB) { fclose(fp); return -1; }
        ctx->collapseBytes += bB;
        ctx->collapsePairIndexOf[e->firstLayer] = (int)i;
    }
    fclose(fp);
    if (ctx->collapseMaxRank > 0u) {
        size_t midB = (size_t)ctx->collapseMaxRank * ctx->prefillCap * 2u;
        ctx->bCollapseMid = [ctx->dev newBufferWithLength:midB options:MTLResourceStorageModePrivate];
        if (!ctx->bCollapseMid) return -1;
    }
    return 0;
}
#endif

static int init_dump_pair_io(EngineContext *ctx) {
    ctx->dumpPairLayer = -1;
    ctx->dumpPairFile = NULL;
    if (!ctx->cfg.dumpPairIoArg) return 0;
    const char *colon = strchr(ctx->cfg.dumpPairIoArg, ':');
    if (!colon || colon == ctx->cfg.dumpPairIoArg || !colon[1]) {
        fprintf(stderr, "ERROR: --dump-pair-io expects <layer>:<path>\n");
        return -1;
    }
    int layer = atoi(ctx->cfg.dumpPairIoArg);
    if (layer < 0 || layer + 1 >= NUM_LAYERS) {
        fprintf(stderr, "ERROR: --dump-pair-io layer %d out of range\n", layer);
        return -1;
    }
    FILE *fp = fopen(colon + 1, "wb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot create %s\n", colon + 1);
        return -1;
    }
    uint32_t hdr[4] = { 0x314F4950u, (uint32_t)HIDDEN, (uint32_t)layer, (uint32_t)(layer + 1) };
    fwrite(hdr, sizeof(uint32_t), 4, fp);
    const uint8_t *lBase = (const uint8_t *)[ctx->layers[layer].buf contents];
    fwrite(lBase + ctx->layers[layer].inNormOff, sizeof(float), HIDDEN, fp);
    fflush(fp);
    ctx->dumpPairLayer = layer;
    ctx->dumpPairFile = (void *)fp;
    ctx->bDumpIn  = [ctx->dev newBufferWithLength:(size_t)ctx->prefillCap * HIDDEN * 4u options:MTLResourceStorageModeShared];
    ctx->bDumpOut = [ctx->dev newBufferWithLength:(size_t)ctx->prefillCap * HIDDEN * 4u options:MTLResourceStorageModeShared];
    return (ctx->bDumpIn && ctx->bDumpOut) ? 0 : -1;
}

void metal_context_free(EngineState *st) {
    if (!st || !st->backend) return;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (ctx->hasDraftClient) {
        llm_draft_client_close(&ctx->draftClient);
        ctx->hasDraftClient = 0;
    }
    if (ctx->dumpPairFile) {
        fclose((FILE *)ctx->dumpPairFile);
        ctx->dumpPairFile = NULL;
    }
    for (int i = 0; i < METAL_PREFIX_MAX_SLOTS; i++) {
        MetalPrefixStore *s = &ctx->prefixStores[i];
        free(s->deltaM);
        free(s->deltaC);
        free(s->kCache);
        free(s->vCache);
        free(s->kScale);
        free(s->vScale);
        free(s->mtpK);
        free(s->mtpV);
    }
    if (@available(macOS 15.0, *)) {
        if (ctx->residencySet && ctx->queue) {
            [ctx->queue removeResidencySet:ctx->residencySet];
            [(id<MTLResidencySet>)ctx->residencySet endResidency];
        }
    }
    uint8_t *bundleBase = ctx->bundleBase;
    size_t bundleSize = ctx->bundleSize;
    int bundleFd = ctx->bundleFd, embFd = ctx->embFd;
    BpeEncoder bpe = ctx->bpe;
    *ctx = (EngineContext){ 0 };
    ctx->bundleFd = -1;
    ctx->embFd = -1;
    if (bundleBase) munmap(bundleBase, bundleSize);
    if (bundleFd >= 0) close(bundleFd);
    if (embFd >= 0) close(embFd);
    bpe_free(&bpe);
    free(ctx);
    st->backend = NULL;
}

static uint32_t compute_prefill_cap(const EngineConfig *cfg) {
    uint32_t cap = cfg->prefillB ? cfg->prefillB : MAX_PREFILL_B;
    if (cfg->prefillBAuto) cap = MAX_PREFILL_B;
    if (cap > MAX_PREFILL_B) cap = MAX_PREFILL_B;
    if (cap < (uint32_t)MAX_B) cap = (uint32_t)MAX_B;
    return cap;
}

int metal_context_init(EngineState *st, const EngineConfig *cfg) {
    if (!st || !cfg) return -1;
    EngineContext *ctx = (EngineContext *)calloc(1, sizeof(EngineContext));
    if (!ctx) return -1;
    ctx->state = st;
    ctx->cfg = *cfg;
    ctx->prefillCap = compute_prefill_cap(cfg);
    ctx->bundleFd = -1;
    ctx->embFd = -1;
    ctx->loadMs = now_ms();
    st->backend = ctx;
    ctx->dev = MTLCreateSystemDefaultDevice();
    if (!ctx->dev) {
        fprintf(stderr, "ERROR: no Metal GPU device available\n");
        return -1;
    }
    ctx->queue = [ctx->dev newCommandQueue];
    if (!ctx->queue) {
        fprintf(stderr, "ERROR: cannot create the Metal command queue\n");
        return -1;
    }
    double tShaders = now_ms();
    uint64_t srcHash = 0;
    id<MTLLibrary> lib = load_shader_library(ctx->dev, ctx->cfg.shadersDir, &srcHash);
    if (!lib) return -1;
    NSURL *cacheURL = (ctx->cfg.useShaderCache && srcHash != 0u) ? shader_cache_file(srcHash) : nil;
    gShaderArchive = shader_archive_load(ctx->dev, cacheURL);
    int archiveLoaded = (gShaderArchive != nil);
    gShaderArchiveIsNew = archiveLoaded ? 0 : 1;
    if (archiveLoaded) {
        ctx->shaderCacheState = 1;
    } else if (cacheURL) {
        gShaderArchive = shader_archive_create(ctx->dev);
    }
    gShaderArchiveAdded = 0;
    int initRc = init_pipelines(ctx, lib);
    int added = gShaderArchiveAdded;
    if (initRc == 0 && gShaderArchive && cacheURL && (added > 0 || !archiveLoaded)) {
        if (shader_archive_serialize(gShaderArchive, cacheURL) == 0) {
            ctx->shaderCacheState = (ctx->shaderCacheState == 1) ? 1 : 2;
        }
    }
    gShaderArchive = nil;
    gShaderArchiveAdded = 0;
    gShaderArchiveIsNew = 0;
    ctx->shaderMs = now_ms() - tShaders;
    if (initRc != 0) return -1;
    return 0;
}

int metal_load_weights(EngineState *st) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (load_weights(ctx) != 0) return -1;
    if (aot_constants_build(ctx) != 0) return -1;
#if ENABLE_CROSS_LAYER_COLLAPSE
    if (load_collapse_weights_metal(ctx) != 0) return -1;
#endif
    if (init_dump_pair_io(ctx) != 0) return -1;
    if (ctx->cfg.draftArtifactDir && ctx->cfg.mode == MODE_DRAFT) {
        int rc = llm_draft_client_open(&ctx->draftClient, ctx->cfg.draftArtifactDir, VOCAB,
                                       ctx->cfg.maxCtx);
        if (rc == -2) return -1; /* vocab mismatch: hard error, never silently degrade */
        if (rc != 0) {
            /* Missing draft bundle/dylib: documented fallback to the internal MTP path. */
#if HAS_MTP
            if (MAX_B >= 4) {
                ctx->cfg.mode = 3;
                ctx->cfg.modeStr = "adaptive";
            } else {
                ctx->cfg.mode = 1;
                ctx->cfg.modeStr = "mtp3";
            }
            ctx->cfg.useNgram = 1;
#else
            ctx->cfg.mode = 0;
            ctx->cfg.modeStr = "base";
            ctx->cfg.useNgram = 0;
#endif
            st->cfg.mode = ctx->cfg.mode;
            st->cfg.modeStr = ctx->cfg.modeStr;
            st->cfg.useNgram = ctx->cfg.useNgram;
            fprintf(stderr,
                    "WARN: external draft artifact '%s' unavailable; falling back to mode=%s\n",
                    ctx->cfg.draftArtifactDir, ctx->cfg.modeStr);
        } else {
            ctx->hasDraftClient = 1;
        }
    }
    st->totalLayerBytes = (double)ctx->totalLayerBytes;
    st->mtpBytes = (double)ctx->mtpBytes;
    st->lmFileSz = (double)ctx->lmFileSz;
    st->usingBundle = ctx->usingBundle;
    return 0;
}

static size_t metal_scratch_bytes(const EngineContext *ctx) {
    id<MTLBuffer> bufs[] = {
        ctx->bInToks, ctx->bH, ctx->bR, ctx->bRmsInv, ctx->bXnXT, ctx->bQkv, ctx->bZ,
        ctx->bA, ctx->bB, ctx->bKraw, ctx->bVraw, ctx->bMixed, ctx->bQn, ctx->bKn,
        ctx->bMixXT, ctx->bOout, ctx->bGate, ctx->bUp, ctx->bActXT, ctx->bDown,
        ctx->bMtpCat, ctx->bMtpH, ctx->bMtpTok, ctx->bWarmH, ctx->bWarmTok, ctx->bPrefToks
    };
    size_t total = 0u;
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
        if (bufs[i]) total += [bufs[i] length];
    }
    return total;
}

int metal_alloc(EngineState *st) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (alloc_runtime_buffers(ctx) != 0) return -1;
    pin_weight_residency(ctx);
    if (ctx->cfg.doTrace) engine_trace_install(ctx);
    st->lockedBytes = ctx->lockedBytes;
    st->residencyPinned = ctx->residencySet ? 1 : 0;
    st->loadMs = now_ms() - ctx->loadMs;
    ctx->loadMs = st->loadMs;
#ifdef COMPILE_DRAFT_LIB
    FILE *logStream = stderr;
#else
    int isInteractive = (ctx->cfg.serveStdio || ctx->cfg.promptIdsArg || ctx->cfg.promptText ||
                         ctx->cfg.rawPromptText);
    FILE *logStream = isInteractive ? stderr : stdout;
#endif
    fprintf(logStream,
            "=== llm-inner Engine (%s | %s | mode=%s | delta=%s | epilogue=%d | aot0ulp=%d | "
            "NGram=%d | maxCtx=%u | prefillB=%u) ===\n",
            MODEL_NAME, lmhead_label(ctx->cfg.lmHeadMode), ctx->cfg.modeStr,
            ctx->cfg.useDeltaWy ? "wy" : "seq", ctx->cfg.useEpilogue, ctx->cfg.useAotZeroUlp,
            ctx->cfg.useNgram, ctx->cfg.maxCtx, ctx->cfg.prefillB);
    fprintf(logStream,
            "  Loaded in %.2f s | Weights=%s | BPE=%s | Layers=%.2f GB | MTP=%.2f GB | "
            "lmHead+MIPS=%.2f GB | AOT=%.1f KB | Mlock=%s (%.2f GB) | PrefixCache=%d "
            "(%.0f MB/slot) | Scratch=%.0f MB (B=%u) | Shaders=%.2f s (cache=%s) | GPU=%.2f GB | "
            "Residency=%s | RSS=%.2f GB\n",
            ctx->loadMs / 1000.0, ctx->usingBundle ? "bundle" : "dir",
            ctx->bpe.loaded ? "native" : "off", ctx->totalLayerBytes / 1e9, ctx->mtpBytes / 1e9,
            ctx->lmFileSz / 1e9, (double)ctx->aotZeroUlpBytes / 1024.0,
            ctx->cfg.useMlock ? "on" : "off", ctx->lockedBytes / 1e9,
            st->prefixCache.maxSlots,
            (double)prefix_cache_estimate_slot_bytes_ex(ctx->cfg.maxCtx,
                                                        ctx->cfg.prefixSnapshotHalf,
                                                        ctx->cfg.prefixSnapshotKvInt8) /
                1e6,
            (double)metal_scratch_bytes(ctx) / 1e6, ctx->prefillCap, ctx->shaderMs / 1000.0,
            (ctx->shaderCacheState == 1) ? "hit" : ((ctx->shaderCacheState == 2) ? "written" : "off"),
            (double)[ctx->dev currentAllocatedSize] / 1e9,
            ctx->residencySet ? "pinned" : "standard", get_rss_gb());
#if ENABLE_HORIZONTAL_FUSION || ENABLE_CROSS_LAYER_COLLAPSE || ENABLE_VERTICAL_SRAM_MEGABLOCK || (PWL_ACT_MODE != 0)
    fprintf(logStream,
            "  Experiments: hFusion=%d | pwlMode=%d | megablock=%d (maxSramB=%d) | collapse=%d "
            "(pairs=%d, clw=%.1f MB)\n",
            (int)ENABLE_HORIZONTAL_FUSION, (int)PWL_ACT_MODE, (int)ENABLE_VERTICAL_SRAM_MEGABLOCK,
            (int)MEGABLOCK_MAX_SRAM_B, (int)ENABLE_CROSS_LAYER_COLLAPSE, (int)COLLAPSE_NUM_PAIRS,
            (double)ctx->collapseBytes / 1e6);
#endif
    fflush(logStream);
    return 0;
}

int metal_reset_state(EngineState *st) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    ctx->pending.active = 0;
    ctx->mtpKvCatchupStart = 0u;
    ctx->mtpKvCatchupCount = 0u;
#if HAS_DELTANET
    size_t mSlotBytes = ctx->deltaMSlotBytes;
    size_t cSlotBytes = ctx->deltaCSlotBytes;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)NUM_DELTANET_LAYERS, q, ^(size_t i) {
        memset([ctx->bufDeltaM[i] contents], 0, mSlotBytes);
        memset([ctx->bufDeltaC[i] contents], 0, cSlotBytes);
    });
#endif
    return 0;
}


/* === engine/layer_ops.m === */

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


/* === engine/layer_dispatch.m === */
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


/* === engine/mtp_engine.m === */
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


/* === engine/profiler.m === */
#include <stdio.h>
#include <string.h>

void engine_run_profile(EngineContext *ctx) {
    EnginePipelines *P = &ctx->pipe;
    printf("\n=== llm-inner Metal GPU Component Profile (%s | %dL SB512 + Exact INT8 lm_head | delta=%s | epilogue=%d | aot0ulp=%d) ===\n",
           MODEL_NAME, NUM_LAYERS,
           ctx->cfg.useDeltaWy ? "wy" : "seq",
           ctx->cfg.useEpilogue,
           ctx->cfg.useAotZeroUlp);
    printf("  %4s | %10s (%6s) | %8s | %9s | %10s | %9s | %9s | %8s\n",
           "B", "LUT4b", "TFLOPS", "DeltaNet", "FlashAttn", "Norms/Swi", "ExactLM8", "Sum(Ex)", "tok/s");
    uint32_t profBs[] = { 1, 3, 4, 6, 8, 16, 32, 64, 128, 256, 512 };
    int nProf = (int)(sizeof(profBs) / sizeof(profBs[0]));
    uint32_t profileBaseCtx = (ctx->cfg.profileCtx > 0) ? (uint32_t)ctx->cfg.profileCtx : 128u;
    if (profileBaseCtx + 16u >= ctx->cfg.maxCtx) profileBaseCtx = ctx->cfg.maxCtx - 17u;
    uint32_t profileBMax = (ctx->cfg.profileBMax > 0) ? (uint32_t)ctx->cfg.profileBMax : 512u;
    for (int bi = 0; bi < nProf; bi++) {
        uint32_t B = profBs[bi];
        if (B > ctx->prefillCap || B > profileBMax) continue;
        uint32_t st = xt_stride_for_B(B);
        uint32_t uM4 = (uint32_t)ctx->cfg.useMitchell;
        int isPref = (B > 8u) ? 1 : 0;
        int useEpi = ctx->cfg.useEpilogue ? 1 : 0;
        TreeMetaHost tm;
        memset(&tm, 0, sizeof(tm));
        tm.B = B; tm.activeSlot = 0; tm.stride = st; tm.useM4 = uM4;
        tm.mActiveSlot = 0; tm.mScratchSlot = 1;
        tm.mSaveNode0 = (B == 1u) ? 1u : 0u;
        tm.mSaveLast  = (B > 1u) ? 1u : 0u;
        tm.isPrefill  = isPref ? 1u : 0u;
        tm.mSaveTargetPlus1 = 0u;
        if (isPref) {
            tm.workSlot[0] = 1u;
        } else {
            for (uint32_t b = 0; b < B; b++) { tm.parent[b] = (int32_t)b - 1; tm.workSlot[b] = b + 1u; }
        }
        AttnTreeHost ap;
        memset(&ap, 0, sizeof(ap));
        ap.basePos = profileBaseCtx; ap.maxCtx = ctx->cfg.maxCtx; ap.B = B; ap.stride = st; ap.useM4 = uM4;
        ap.linearCausal = isPref ? 1u : 0u;
        ap.pad0 = (ctx->cfg.useRopeTable && isPref && B >= 16u) ? 1u : 0u;
        if (!isPref) {
            for (uint32_t b = 0; b < B; b++) { ap.depth[b] = b; ap.ancMask[b] = (1u << (b + 1u)) - 1u; }
        }

        double dG = 1e9, dD = 1e9, dA = 1e9, dN = 1e9, dEx = 1e9;
        for (int it = 0; it < 3; it++) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l)) {
                        encode_collapsed_pair(ctx, enc, l, B, st);
                        l++;
                        continue;
                    }
#endif
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind == 0) {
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
                    } else {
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
                    }
                    if (useEpi) {
                        encode_sb512_res(ctx, enc, L->buf, &L->wO, ctx->bMixXT, ctx->bH, ctx->bR, B, st);
                        encode_sb512_gate_up_swiglu(ctx, enc, L->buf, &L->wGate, &L->wUp,
                                                    ctx->bXnXT, ctx->bActXT, B, st, uM4);
                        encode_sb512_res(ctx, enc, L->buf, &L->wDown, ctx->bActXT, ctx->bR, ctx->bH, B, st);
                    } else {
                        encode_sb512(ctx, enc, L->buf, &L->wO,    ctx->bMixXT, ctx->bOout, B);
                        encode_sb512(ctx, enc, L->buf, &L->wGate, ctx->bXnXT,  ctx->bGate, B);
                        encode_sb512(ctx, enc, L->buf, &L->wUp,   ctx->bXnXT,  ctx->bUp,   B);
                        encode_sb512(ctx, enc, L->buf, &L->wDown, ctx->bActXT, ctx->bDown, B);
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dG) dG = ms;
            }

#if HAS_DELTANET
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind != 0) continue;
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
                    int di = ctx->deltaIdOf[l];
                    encode_deltanet_ab(ctx, enc, L, B, st);
                    [enc setComputePipelineState:P->pDConv];
                    [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
                    [enc setBuffer:L->buf offset:L->convWOff atIndex:1];
                    [enc setBuffer:ctx->bufDeltaC[di] offset:0 atIndex:2];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:3];
                    [enc setBytes:&tm length:sizeof(tm) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((DELTA_QKV + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:P->pDQK];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:0];
                    [enc setBuffer:ctx->bQn offset:0 atIndex:1];
                    [enc setBuffer:ctx->bKn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(DELTA_KH, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    encode_deltanet_rec(ctx, enc, L, di, &tm);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dD) dD = ms;
            }
#else
            dD = 0.0;
#endif
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind != 1) continue;
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
                    int ai = ctx->attnIdOf[l];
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
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dA) dA = ms;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t totH = B * HIDDEN;
                for (int l = 0; l < NUM_LAYERS; l++) {
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
                    const LayerPack *L = &ctx->layers[l];
                    encode_rmsnorm_xt(ctx, enc, ctx->bH, 0, L->buf, L->inNormOff, ctx->bXnXT, HIDDEN, B, st);
                    if (useEpi) {
                        encode_rmsnorm_xt(ctx, enc, ctx->bR, 0, L->buf, L->postNormOff, ctx->bXnXT, HIDDEN, B, st);
                    } else {
                        encode_res_add_rmsnorm_xt(ctx, enc, ctx->bH, ctx->bOout, L->buf, L->postNormOff,
                                                  ctx->bR, ctx->bXnXT, HIDDEN, B, st);
                        encode_swiglu_xt(ctx, enc, ctx->bGate, ctx->bUp, ctx->bActXT, INTER, B, st, uM4);
                        encode_vec_add(ctx, enc, ctx->bR, ctx->bDown, ctx->bH, totH, B);
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dN) dN = ms;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t lmB = (isPref || B > (uint32_t)MAX_B) ? 1u : B;
                uint32_t lmSt = (isPref || B > (uint32_t)MAX_B) ? 1u : st;
                encode_exact_lmhead(ctx, enc, lmB, lmSt);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dEx) dEx = ms;
            }
        }
        double sumEx = dG + dD + dA + dN + dEx;
        double tokSec = (double)B * 1000.0 / sumEx;
        double layerWeights = (ctx->totalLayerBytes / 272.0) * 512.0;
        double tflops = (2.0 * (double)B * layerWeights) / (dG * 1e9);
        printf("  B=%3u | %7.2f ms (%5.2f) | %5.2f ms | %6.2f ms | %7.2f ms | %6.2f ms | %6.2f ms | %6.1f\n",
               B, dG, tflops, dD, dA, dN, dEx, sumEx, tokSec);
    }

#if HAS_DELTANET
    printf("\n=== DeltaNet %dL Sub-Component Breakdown (seq vs Chunkwise WY MMA) ===\n", NUM_DELTANET_LAYERS);
    printf("  %-11s | %7s -> %7s | %6s | %5s | %7s -> %7s (%5s) | %7s -> %7s (%5s)\n",
           "Topology", "wA+wB_s", "wA+wB_f", "Conv", "QK", "Rec_seq", "Rec_wy", "Gain", "Tot_seq", "Tot_wy", "Gain");
    struct { const char *name; uint32_t B; int isTree; int isPref; } dCases[] = {
        { "B=1  lin",   1u,  0, 0 },
        { "B=4  mtp3",  4u,  0, 0 },
        { "B=6  tree6", 6u,  1, 0 },
        { "B=8  tree8", 8u,  1, 0 },
        { "B=16 pref",  16u, 0, 1 },
    };
    int savedWy = ctx->cfg.useDeltaWy;
    for (size_t ci = 0; ci < sizeof(dCases) / sizeof(dCases[0]); ci++) {
        uint32_t B = dCases[ci].B;
        uint32_t st = xt_stride_for_B(B);
        TreeMetaHost tm;
        memset(&tm, 0, sizeof(tm));
        tm.B = B; tm.activeSlot = 0; tm.stride = st; tm.useM4 = (uint32_t)ctx->cfg.useMitchell;
        tm.mActiveSlot = 0; tm.mScratchSlot = 1;
        tm.isPrefill = dCases[ci].isPref ? 1u : 0u;
        if (dCases[ci].isPref) {
            tm.mSaveLast = 1u; tm.workSlot[0] = 1u;
        } else if (dCases[ci].isTree) {
            tm.mSaveNode0 = 1u;
            tm.parent[0] = -1; tm.workSlot[0] = 1u;
            for (uint32_t b = 1; b < B; b++) {
                tm.parent[b] = (b == 1u || b == 2u) ? 0 : (int32_t)(b - 2u);
                tm.workSlot[b] = b + 1u;
            }
        } else {
            tm.mSaveNode0 = (B == 1u) ? 1u : 0u;
            tm.mSaveLast  = (B > 1u) ? 1u : 0u;
            for (uint32_t b = 0; b < B; b++) { tm.parent[b] = (int32_t)b - 1; tm.workSlot[b] = b + 1u; }
        }
        double tAbS = 1e9, tAbF = 1e9, tCv = 1e9, tQk = 1e9, tRecS = 1e9, tRecW = 1e9;
        for (int it = 0; it < 3; it++) {
            for (int mode = 0; mode < 2; mode++) {
                ctx->cfg.useDeltaWy = mode;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < NUM_LAYERS; l++) {
                        if (ctx->layers[l].kind == 0) encode_deltanet_ab(ctx, enc, &ctx->layers[l], B, st);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    if (mode == 0 && ms < tAbS) tAbS = ms;
                    if (mode == 1 && ms < tAbF) tAbF = ms;
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < NUM_LAYERS; l++) {
                        if (ctx->layers[l].kind == 0) encode_deltanet_rec(ctx, enc, &ctx->layers[l], ctx->deltaIdOf[l], &tm);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    if (mode == 0 && ms < tRecS) tRecS = ms;
                    if (mode == 1 && ms < tRecW) tRecW = ms;
                }
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind != 0) continue;
                    [enc setComputePipelineState:P->pDConv];
                    [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
                    [enc setBuffer:L->buf offset:L->convWOff atIndex:1];
                    [enc setBuffer:ctx->bufDeltaC[ctx->deltaIdOf[l]] offset:0 atIndex:2];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:3];
                    [enc setBytes:&tm length:sizeof(tm) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((DELTA_QKV + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < tCv) tCv = ms;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    if (ctx->layers[l].kind != 0) continue;
                    [enc setComputePipelineState:P->pDQK];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:0];
                    [enc setBuffer:ctx->bQn offset:0 atIndex:1];
                    [enc setBuffer:ctx->bKn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(DELTA_KH, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < tQk) tQk = ms;
            }
        }
        double totS = tAbS + tCv + tQk + tRecS;
        double totW = tAbF + tCv + tQk + tRecW;
        printf("  %-11s | %4.2f ms -> %4.2f ms | %4.2fms | %4.2fms | %4.2f ms -> %4.2f ms (%4.2fx) | %4.2f ms -> %4.2f ms (%4.2fx)\n",
               dCases[ci].name, tAbS, tAbF, tCv, tQk, tRecS, tRecW, tRecS / tRecW, totS, totW, totS / totW);
    }
    uint32_t cPath[4] = { 0u, 1u, 2u, 3u };
    double tCS = 1e9, tCW = 1e9;
    for (int it = 0; it < 3; it++) {
        for (int mode = 0; mode < 2; mode++) {
            ctx->cfg.useDeltaWy = mode;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_commit_delta_path(ctx, enc, 0, 1, cPath, 4);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (mode == 0 && ms < tCS) tCS = ms;
                if (mode == 1 && ms < tCW) tCW = ms;
            }
        }
    }
    ctx->cfg.useDeltaWy = savedWy;
    printf("  Commit%dL (pathLen=4): seq=%.2f ms -> wy=%.2f ms (%.2fx)\n",
           NUM_DELTANET_LAYERS, tCS, tCW, tCS / tCW);
#endif

#if HAS_MTP
    double tM3 = 1e9, tM4 = 1e9, tT6 = 1e9, tT8 = 1e9;
    for (int it = 0; it < 3; it++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int k = 0; k < 3; k++) {
                encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, 128u + (uint32_t)k, 128u, 1,
                                (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tM3) tM3 = ms;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int k = 0; k < 4; k++) {
                encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, 128u + (uint32_t)k, 128u, 1,
                                (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tM4) tM4 = ms;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_mtp_pass(ctx, enc, 0, 1, 0, 128u, 129u, 1, 4, 8, 0, 0, 0);
            encode_mtp_pass(ctx, enc, 4, 2, 1, 129u, 129u, 1, 12, (size_t)-1, sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
            encode_mtp_pass(ctx, enc, 12, 1, 0, 130u, 129u, 1, 20, (size_t)-1, 3 * sizeof(Top2Host), 0, 0);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tT6) tT6 = ms;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_mtp_pass(ctx, enc, 0,  1, 0, 128u, 129u, 1, 4, 8, 0, 0, 0);
            encode_mtp_pass(ctx, enc, 4,  2, 1, 129u, 129u, 1, 12, (size_t)-1, sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
            encode_mtp_pass(ctx, enc, 12, 2, 0, 130u, 129u, 1, 20, (size_t)-1, 3 * sizeof(Top2Host), 24, 4 * sizeof(Top2Host));
            encode_mtp_pass(ctx, enc, 20, 1, 0, 131u, 129u, 1, 28, (size_t)-1, 5 * sizeof(Top2Host), 0, 0);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tT8) tT8 = ms;
        }
    }
    printf("  MTP 1-CB Draft Times: MTP3=%.2f ms | MTP4=%.2f ms | Tree6=%.2f ms | Tree8=%.2f ms | RSS=%.2f GB\n",
           tM3, tM4, tT6, tT8, get_rss_gb());
#endif
    if (ctx->cfg.doTrace) {
        printf("  Trace totals: dispatches=%llu setB=%llu setBy=%llu cbs=%llu cbWall=%.1f ms gpu=%.1f ms\n",
               (unsigned long long)ctx->state->trace.dispatches,
               (unsigned long long)ctx->state->trace.setBufferCalls,
               (unsigned long long)ctx->state->trace.setBytesCalls,
               (unsigned long long)ctx->state->trace.commandBuffers,
               ctx->state->trace.cbWallMs, ctx->state->trace.gpuMs);
    }
}


/* === engine/forward_pass.m === */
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


/* === engine/metal_prefix.m === */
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


/* === engine/serve_stdio.m === */
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void emit_token_cb(uint32_t tid, void *userData) {
    const char *idCStr = (const char *)userData;
    fprintf(stdout, "{\"type\":\"token\",\"id\":");
    json_escape_print(stdout, idCStr, strlen(idCStr));
    fprintf(stdout, ",\"tokenId\":%u}\n", tid);
    fflush(stdout);
}

static void emit_error(const char *idCStr, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void emit_error(const char *idCStr, const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    fprintf(stdout, "{\"type\":\"error\",\"id\":");
    json_escape_print(stdout, idCStr, strlen(idCStr));
    fprintf(stdout, ",\"message\":");
    json_escape_print(stdout, msg, strlen(msg));
    fprintf(stdout, "}\n");
    fflush(stdout);
}

static int json_is_number(id v) {
    return [v isKindOfClass:[NSNumber class]] && CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID();
}

/* Optional numeric field: 0 when absent or null, 1 when a finite number, -1 otherwise. */
static int json_double(NSDictionary *d, NSString *key, double *out) {
    id v = d[key];
    if (!v || v == [NSNull null]) return 0;
    if (!json_is_number(v) || !isfinite([v doubleValue])) return -1;
    *out = [v doubleValue];
    return 1;
}

/* Optional integer field in [lo, hi]; same return convention as json_double. */
static int json_uint(NSDictionary *d, NSString *key, double lo, double hi, uint64_t *out) {
    id v = d[key];
    if (!v || v == [NSNull null]) return 0;
    if (!json_is_number(v)) return -1;
    if (!CFNumberIsFloatType((__bridge CFNumberRef)v)) {
        if ([v compare:@0] == NSOrderedAscending) return -1;
        uint64_t x = [v unsignedLongLongValue];
        if ((double)x < lo || (double)x > hi) return -1;
        *out = x;
        return 1;
    }
    double x = [v doubleValue];
    if (!isfinite(x) || x != floor(x) || x < lo || x > hi || x >= 18446744073709551616.0) return -1;
    *out = (uint64_t)x;
    return 1;
}

/* Every element must be an integer token id in [0, VOCAB). Returns the count, or -1 with the
 * offending index in *bad (maxCount when the array is too long). */
static long json_token_array(NSArray *arr, uint32_t *out, NSUInteger maxCount, NSUInteger *bad) {
    if ([arr count] > maxCount) {
        *bad = maxCount;
        return -1;
    }
    for (NSUInteger i = 0; i < [arr count]; i++) {
        id v = arr[i];
        double x = json_is_number(v) ? [v doubleValue] : -1.0;
        if (x != floor(x) || x < 0.0 || x >= (double)VOCAB) {
            *bad = i;
            return -1;
        }
        out[i] = (uint32_t)x;
    }
    return (long)[arr count];
}

static const char *serve_lmhead_str(int mode) {
    if (mode == LMHEAD_EXACT_I8) return "exact_i8";
    if (mode == LMHEAD_AUTO) return "auto";
    return "mips_i8";
}

/* Validates one request into req (promptIds/stopIds are caller buffers). Returns 0, or -1 after
 * emitting an error event. */
static int parse_request(EngineState *st, NSDictionary *d, const char *idCStr, GenerateRequest *req,
                         uint32_t **outPrompt, uint32_t *stopIds, int *outExplicitSeed) {
    NSArray *tokArr = [d[@"tokens"] isKindOfClass:[NSArray class]] ? d[@"tokens"] : nil;
    if (!tokArr) {
        emit_error(idCStr, "\"tokens\" must be an array of token ids");
        return -1;
    }
    NSUInteger maxPrompt = st->cfg.maxCtx - 16u;
    if ([tokArr count] == 0 || [tokArr count] > maxPrompt) {
        emit_error(idCStr, "Prompt length %lu out of bounds for maxCtx=%u", (unsigned long)[tokArr count], st->cfg.maxCtx);
        return -1;
    }

    uint64_t maxTokens = 512u, cachePrefixLen = 0u, topK = 0u, seed = 0u;
    double temp = 0.0, topP = 1.0;
    int hasSeed = 0;
    const char *bad = NULL;
    if (json_uint(d, @"maxTokens", 1.0, (double)INT32_MAX, &maxTokens) < 0) bad = "maxTokens must be a positive integer";
    else if (json_uint(d, @"cachePrefixLen", 0.0, (double)[tokArr count], &cachePrefixLen) < 0) bad = "cachePrefixLen must be an integer in [0, len(tokens)]";
    else if (json_uint(d, @"topK", 0.0, (double)INT32_MAX, &topK) < 0) bad = "topK must be a non-negative integer";
    else if ((hasSeed = json_uint(d, @"seed", 0.0, 18446744073709551615.0, &seed)) < 0) bad = "seed must be a non-negative 64-bit integer";
    else if (json_double(d, @"temperature", &temp) < 0 || temp < 0.0 || temp > 2.0) bad = "temperature must be a number in [0, 2]";
    else if (json_double(d, @"topP", &topP) < 0 || topP <= 0.0 || topP > 1.0) bad = "topP must be a number in (0, 1]";
    if (bad) {
        emit_error(idCStr, "%s", bad);
        return -1;
    }
    int doSample = (temp > 1e-6 && topK != 1u) ? 1 : 0;
    if (doSample && st->cfg.lmHeadMode == LMHEAD_MIPS_I8) {
        emit_error(idCStr, "temperature > 0 needs --lmhead=exact_i8 or auto; this engine runs mips_i8, which is greedy-only");
        return -1;
    }

    id rawStops = d[@"stopTokens"];
    if (rawStops == [NSNull null]) rawStops = nil;
    if (rawStops && ![rawStops isKindOfClass:[NSArray class]]) {
        emit_error(idCStr, "stopTokens must be an array of token ids");
        return -1;
    }
    NSUInteger badIdx = 0;
    int nStops = 0;
    if (rawStops && [(NSArray *)rawStops count] > 0) {
        long n = json_token_array((NSArray *)rawStops, stopIds, 16u, &badIdx);
        if (n < 0) {
            emit_error(idCStr, "stopTokens[%lu] is not a token id in [0, %u), or there are more than 16",
                       (unsigned long)badIdx, (unsigned)VOCAB);
            return -1;
        }
        nStops = (int)n;
    } else {
        for (int si = 0; si < MODEL_NUM_EOS_TOKENS && nStops < 16; si++) stopIds[nStops++] = MODEL_EOS_TOKENS[si];
    }

    uint32_t promptLen = (uint32_t)[tokArr count];
    uint32_t *promptIds = (uint32_t *)malloc((size_t)promptLen * sizeof(uint32_t));
    if (!promptIds) {
        emit_error(idCStr, "out of memory");
        return -1;
    }
    if (json_token_array(tokArr, promptIds, promptLen, &badIdx) < 0) {
        emit_error(idCStr, "tokens[%lu] is not a token id in [0, %u)", (unsigned long)badIdx, (unsigned)VOCAB);
        free(promptIds);
        return -1;
    }

    if (outExplicitSeed) *outExplicitSeed = (hasSeed > 0) ? 1 : 0;
    uint64_t rngState = (hasSeed > 0) ? seed : st->rngState;
    memset(req, 0, sizeof(*req));
    req->promptIds = promptIds;
    req->promptLen = promptLen;
    req->cachePrefixLen = (uint32_t)cachePrefixLen;
    req->maxTokens = (int)maxTokens;
    req->stopTokens = stopIds;
    req->numStopTokens = nStops;
    req->temperature = (float)temp;
    req->topP = (float)topP;
    req->topK = (int)(topK > VOCAB ? VOCAB : topK);
    req->rngState = rngState;
    req->doSample = doSample;
    *outPrompt = promptIds;
    return 0;
}

int engine_serve_stdio(EngineState *st) {
    double tWarm0 = now_ms();
    engine_warmup_gpu(st);
    engine_prewarm_efforts(st);
    double totalLoadSec = (st->loadMs + (now_ms() - tWarm0)) / 1000.0;

    fprintf(stdout,
            "{\"type\":\"ready\",\"model\":\"%s\",\"mode\":\"%s\",\"lmhead\":\"%s\",\"maxCtx\":%u,\"prefillB\":%u,\"mlock\":%s,\"lockedGB\":%.2f,\"prefixCacheSlots\":%d,\"prewarmedEfforts\":%d,\"prewarmedPrefixes\":%d,\"residency\":\"%s\",\"weights\":\"%s\",\"rssGB\":%.2f,\"loadSec\":%.2f}\n",
            MODEL_NAME,
            st->cfg.modeStr,
            serve_lmhead_str(st->cfg.lmHeadMode),
            st->cfg.maxCtx,
            st->cfg.prefillB,
            st->cfg.useMlock ? "true" : "false",
            st->lockedBytes / 1e9,
            st->prefixCache.maxSlots,
            st->prefixCache.prewarmedEfforts,
            st->prefixCache.prewarmedPrefixes,
            st->residencyPinned ? "pinned" : "standard",
            st->usingBundle ? "bundle" : "dir",
            get_rss_gb(),
            totalLoadSec);
    fflush(stdout);

    char *line = NULL;
    size_t lineCap = 0;
    ssize_t lineLen = 0;

    while ((lineLen = getline(&line, &lineCap, stdin)) != -1) {
        @autoreleasepool {
            if (lineLen <= 0) continue;
            NSData *rawData = [NSData dataWithBytes:line length:(NSUInteger)lineLen];
            NSError *jErr = nil;
            id parsed = [NSJSONSerialization JSONObjectWithData:rawData options:0 error:&jErr];
            if (![parsed isKindOfClass:[NSDictionary class]]) {
                emit_error("", "Invalid JSON request");
                continue;
            }
            NSDictionary *reqDict = (NSDictionary *)parsed;
            id rawId = reqDict[@"id"];
            if (rawId && ![rawId isKindOfClass:[NSString class]]) {
                emit_error("", "\"id\" must be a string");
                continue;
            }
            const char *idCStr = rawId ? [(NSString *)rawId UTF8String] : "";

            GenerateRequest genReq;
            uint32_t *promptIds = NULL;
            uint32_t stopIds[16];
            int explicitSeed = 0;
            if (parse_request(st, reqDict, idCStr, &genReq, &promptIds, stopIds, &explicitSeed) != 0) continue;
            genReq.onToken = emit_token_cb;
            genReq.onTokenUser = (void *)idCStr;
            genReq.outTokens = NULL;

            GenerateResult res = engine_generate(st, &genReq);
            if (!explicitSeed) st->rngState = res.rngState;
            uint32_t promptLen = genReq.promptLen;
            free(promptIds);

            int decCount = (res.numGenerated > 1) ? (res.numGenerated - 1) : 0;
            double decTokSec = (decCount > 0 && res.decodeMs > 0.0) ? ((double)decCount * 1000.0 / res.decodeMs) : 0.0;
            double meanTokStep = (res.verSteps > 0) ? ((double)decCount / (double)res.verSteps) : 0.0;

            fprintf(stdout, "{\"type\":\"done\",\"id\":");
            json_escape_print(stdout, idCStr, strlen(idCStr));
            fprintf(stdout,
                    ",\"finishReason\":\"%s\",\"promptTokens\":%u,\"cachedTokens\":%u,\"cacheMode\":\"%s\",\"completionTokens\":%d,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"decodeTokSec\":%.2f,\"meanTokPerStep\":%.3f,\"rssGB\":%.2f}\n",
                    res.finishReason, promptLen, res.cachedPrefixTokens,
                    res.cacheMode ? res.cacheMode : "none",
                    res.numGenerated, res.prefillMs, res.decodeMs,
                    decTokSec, meanTokStep, get_rss_gb());
            fflush(stdout);
        }
    }
    free(line);
    return 0;
}


/* === engine/draft_api.m === */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int resolve_draft_weights(const char *artifactDir, char *outPath, size_t outCap) {
    struct stat st;
    snprintf(outPath, outCap, "%s/model.weights", artifactDir);
    if (stat(outPath, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    snprintf(outPath, outCap, "%s/weights", artifactDir);
    if (stat(outPath, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
    return -1;
}

int llm_draft_client_open(
    LlmDraftClient *client,
    const char *artifactDir,
    uint32_t expectedVocab,
    uint32_t maxCtx
) {
    memset(client, 0, sizeof(*client));
    char dylibPath[1024];
    char weightsPath[1024];
    snprintf(dylibPath, sizeof(dylibPath), "%s/bin/libllm_draft.dylib", artifactDir);
    if (resolve_draft_weights(artifactDir, weightsPath, sizeof(weightsPath)) != 0) {
        fprintf(stderr, "WARN: draft weights not found in %s\n", artifactDir);
        return -1;
    }
    void *dl = dlopen(dylibPath, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        fprintf(stderr, "WARN: dlopen(%s) failed: %s\n", dylibPath, dlerror());
        return -1;
    }
    client->dlHandle  = dl;
    client->createFn  = (LlmDraftCreateFn)dlsym(dl, "llm_draft_create");
    client->vocabFn   = (LlmDraftVocabFn)dlsym(dl, "llm_draft_vocab_size");
    client->prefillFn = (LlmDraftPrefillFn)dlsym(dl, "llm_draft_prefill");
    client->feedFn    = (LlmDraftFeedFn)dlsym(dl, "llm_draft_feed");
    client->proposeFn = (LlmDraftProposeFn)dlsym(dl, "llm_draft_propose");
    client->commitFn  = (LlmDraftCommitFn)dlsym(dl, "llm_draft_commit");
    client->destroyFn = (LlmDraftDestroyFn)dlsym(dl, "llm_draft_destroy");
    if (!client->createFn || !client->vocabFn || !client->prefillFn ||
        !client->feedFn || !client->proposeFn || !client->commitFn || !client->destroyFn) {
        fprintf(stderr, "WARN: %s is missing required draft API symbols\n", dylibPath);
        llm_draft_client_close(client);
        return -1;
    }
    void *h = client->createFn(weightsPath, maxCtx, 64u, 1, 24);
    if (!h) {
        fprintf(stderr, "WARN: failed to initialize draft model from %s\n", weightsPath);
        llm_draft_client_close(client);
        return -1;
    }
    client->draftHandle = h;
    client->vocabSize = client->vocabFn(h);
    if (client->vocabSize != expectedVocab) {
        fprintf(stderr, "ERROR: draft vocab (%u) != target vocab (%u); the external draft "
                        "must share the target vocabulary\n",
                client->vocabSize, expectedVocab);
        llm_draft_client_close(client);
        return -2;
    }
    return 0;
}

void llm_draft_client_close(LlmDraftClient *client) {
    if (!client) return;
    if (client->draftHandle && client->destroyFn) {
        client->destroyFn(client->draftHandle);
    }
    if (client->dlHandle) {
        dlclose(client->dlHandle);
    }
    memset(client, 0, sizeof(*client));
}

#ifdef COMPILE_DRAFT_LIB

#define DRAFT_EXPORT __attribute__((visibility("default")))
#define DRAFT_MAX_SNAP 8

typedef struct {
    EngineState state;
    int activeSlot;
    int activeMSlot;
    int hasPending;
    uint32_t pendingTok;
    uint32_t pendingPos;
    int pendingRestoreSnap;
    int lastProposedD;
    uint32_t lastStartPos;
    uint32_t lastProposedToks[DRAFT_MAX_SNAP];
    id<MTLBuffer> bStepToks;
#if HAS_DELTANET
    id<MTLBuffer> snapM[DRAFT_MAX_SNAP][DELTANET_BUF_SLOTS];
    id<MTLBuffer> snapC[DRAFT_MAX_SNAP][DELTANET_BUF_SLOTS];
#endif
} DraftRuntime;

static void draft_ensure_warm(EngineContext *ctx, uint32_t needLen) {
    if (needLen <= ctx->warmCap && ctx->bWarmH && ctx->bWarmTok) return;
    uint32_t newCap = ((needLen + 63u) / 64u) * 64u;
    if (newCap < 256u) newCap = 256u;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    ctx->bWarmH = [ctx->dev newBufferWithLength:(size_t)newCap * HIDDEN * 4 options:opts];
    ctx->bWarmTok = [ctx->dev newBufferWithLength:(size_t)newCap * 4 options:opts];
    ctx->warmCap = newCap;
}

static void draft_encode_restore(DraftRuntime *rt, id<MTLCommandBuffer> cb) {
    if (rt->pendingRestoreSnap <= 0 || rt->pendingRestoreSnap >= DRAFT_MAX_SNAP) {
        rt->pendingRestoreSnap = -1;
        return;
    }
#if HAS_DELTANET
    EngineContext *ctx = (EngineContext *)rt->state.backend;
    int s = rt->pendingRestoreSnap;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (int di = 0; di < NUM_DELTANET_LAYERS; di++) {
        [blit copyFromBuffer:rt->snapM[s][di]
                sourceOffset:0
                    toBuffer:ctx->bufDeltaM[di]
           destinationOffset:(size_t)rt->activeMSlot * ctx->deltaMSlotBytes
                        size:ctx->deltaMSlotBytes];
        [blit copyFromBuffer:rt->snapC[s][di]
                sourceOffset:0
                    toBuffer:ctx->bufDeltaC[di]
           destinationOffset:(size_t)rt->activeSlot * ctx->deltaCSlotBytes
                        size:ctx->deltaCSlotBytes];
    }
    [blit endEncoding];
#else
    (void)cb;
#endif
    rt->pendingRestoreSnap = -1;
}

DRAFT_EXPORT void *llm_draft_create(
    const char *weightsPath,
    uint32_t maxCtx,
    uint32_t prefillB,
    int useExactLm,
    int mipsK
) {
    @autoreleasepool {
        DraftRuntime *rt = (DraftRuntime *)calloc(1, sizeof(DraftRuntime));
        if (!rt) return NULL;
        EngineConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.mode = 0;
        cfg.modeStr = "draft_lib";
        cfg.useNgram = 0;
        cfg.useMitchell = 1;
        cfg.useDeltaWy = ENABLE_DELTANET_WY;
        cfg.useEpilogue = ENABLE_SB512_EPILOGUE;
        cfg.useAotZeroUlp = ENABLE_AOT_ZERO_ULP;
        cfg.lmHeadMode = useExactLm ? LMHEAD_EXACT_I8 : LMHEAD_MIPS_I8;
        cfg.mipsK = (mipsK >= 1 && mipsK <= (int)MIPS_MAX_K) ? mipsK : 24;
        cfg.maxCtx = (maxCtx >= 256u) ? maxCtx : DEFAULT_BATCH_CTX;
        cfg.prefillB = (prefillB >= 1u && prefillB <= MAX_PREFILL_B) ? prefillB : ((MAX_PREFILL_B >= 64u) ? 64u : MAX_PREFILL_B);
        cfg.prefillBAuto = 0;
        cfg.weightsDir = weightsPath;
        cfg.shadersDir = "src/shaders";
        cfg.prefixCacheSlots = 0;
        cfg.prewarmEffort = PREWARM_OFF;
        cfg.useMlock = 0;
        cfg.useMlockKv = 0;
        if (engine_state_init(&rt->state, &cfg) != 0) {
            free(rt);
            return NULL;
        }
        rt->bStepToks = [((EngineContext *)rt->state.backend)->dev newBufferWithLength:16u * sizeof(uint32_t)
                                                options:MTLResourceStorageModeShared];
        if (!rt->bStepToks) {
            engine_state_free(&rt->state);
            free(rt);
            return NULL;
        }
#if HAS_DELTANET
        for (int s = 1; s < DRAFT_MAX_SNAP; s++) {
            for (int di = 0; di < NUM_DELTANET_LAYERS; di++) {
                rt->snapM[s][di] = [((EngineContext *)rt->state.backend)->dev newBufferWithLength:((EngineContext *)rt->state.backend)->deltaMSlotBytes
                                                            options:MTLResourceStorageModePrivate];
                rt->snapC[s][di] = [((EngineContext *)rt->state.backend)->dev newBufferWithLength:((EngineContext *)rt->state.backend)->deltaCSlotBytes
                                                            options:MTLResourceStorageModePrivate];
                if (!rt->snapM[s][di] || !rt->snapC[s][di]) {
                    engine_state_free(&rt->state);
                    free(rt);
                    return NULL;
                }
            }
        }
#endif
        rt->pendingRestoreSnap = -1;
        return (void *)rt;
    }
}

DRAFT_EXPORT uint32_t llm_draft_vocab_size(void *handle) {
    (void)handle;
    return (uint32_t)VOCAB;
}

DRAFT_EXPORT int llm_draft_prefill(void *handle, const uint32_t *toks, uint32_t len) {
    if (!handle || !toks || len == 0u) return -1;
    @autoreleasepool {
        DraftRuntime *rt = (DraftRuntime *)handle;
        EngineContext *ctx = (EngineContext *)rt->state.backend;
        metal_reset_state(&rt->state);
        rt->activeSlot = 0;
        rt->activeMSlot = 0;
        rt->hasPending = 0;
        rt->pendingRestoreSnap = -1;
        rt->lastProposedD = 0;

        draft_ensure_warm(ctx, len);
        memcpy([ctx->bWarmTok contents], toks, (size_t)len * sizeof(uint32_t));
        int useExact = (rt->state.cfg.lmHeadMode == LMHEAD_EXACT_I8) ? 1 : 0;
        run_prefill_segment(ctx, toks, 0u, len, 0u, NULL, &rt->activeSlot, &rt->activeMSlot, 0,
                            useExact, NULL, NULL);
        return 0;
    }
}

DRAFT_EXPORT int llm_draft_feed(
    void *handle,
    const uint32_t *toks,
    uint32_t count,
    uint32_t startPos
) {
    if (!handle || !toks || count == 0u) return 0;
    @autoreleasepool {
        DraftRuntime *rt = (DraftRuntime *)handle;
        EngineContext *ctx = (EngineContext *)rt->state.backend;
        uint32_t total = count + (rt->hasPending ? 1u : 0u);
        uint32_t basePos = rt->hasPending ? rt->pendingPos : startPos;
        draft_ensure_warm(ctx, total);
        uint32_t *dst = (uint32_t *)[ctx->bWarmTok contents];
        uint32_t off = 0u;
        if (rt->hasPending) {
            dst[off++] = rt->pendingTok;
            rt->hasPending = 0;
        }
        memcpy(dst + off, toks, (size_t)count * sizeof(uint32_t));

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        draft_encode_restore(rt, cb);
        uint32_t pos = 0u;
        while (pos < total) {
            uint32_t chunk = total - pos;
            if (chunk > rt->state.cfg.prefillB) chunk = rt->state.cfg.prefillB;
            uint32_t nextSlot = (rt->activeSlot == 0) ? 1u : 0u;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_main_tree_layers(ctx, enc, ctx->bWarmTok, (size_t)pos * sizeof(uint32_t),
                                    chunk, basePos + pos, rt->activeSlot, rt->activeMSlot,
                                    &nextSlot, NULL, NULL, NULL, 0, 1);
            [enc endEncoding];
            rt->activeSlot = (int)nextSlot;
            rt->activeMSlot = 1 - rt->activeMSlot;
            pos += chunk;
        }
        [cb commit];
        [cb waitUntilCompleted];
        return 0;
    }
}

DRAFT_EXPORT int llm_draft_propose(
    void *handle,
    uint32_t startTok,
    uint32_t startPos,
    uint32_t maxD,
    uint32_t *outToks
) {
    if (!handle || !outToks || maxD == 0u) return 0;
    @autoreleasepool {
        DraftRuntime *rt = (DraftRuntime *)handle;
        EngineContext *ctx = (EngineContext *)rt->state.backend;
        if (maxD >= DRAFT_MAX_SNAP) maxD = DRAFT_MAX_SNAP - 1u;
        int useExact = (rt->state.cfg.lmHeadMode == LMHEAD_EXACT_I8) ? 1 : 0;

        uint32_t *stepToks = (uint32_t *)[rt->bStepToks contents];
        stepToks[0] = startTok;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        draft_encode_restore(rt, cb);

        if (rt->hasPending) {
            stepToks[8] = rt->pendingTok;
            uint32_t nextSlot = (rt->activeSlot == 0) ? 1u : 0u;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_main_tree_layers(ctx, enc, rt->bStepToks, 8u * sizeof(uint32_t),
                                    1u, rt->pendingPos, rt->activeSlot, rt->activeMSlot,
                                    &nextSlot, NULL, NULL, NULL, 0, useExact);
            [enc endEncoding];
            rt->activeSlot = (int)nextSlot;
            rt->activeMSlot = 1 - rt->activeMSlot;
            rt->hasPending = 0;
        }

        for (uint32_t k = 0u; k < maxD; k++) {
            uint32_t nextSlot = (rt->activeSlot == 0) ? 1u : 0u;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_main_tree_layers(ctx, enc, rt->bStepToks, (size_t)k * sizeof(uint32_t),
                                    1u, startPos + k, rt->activeSlot, rt->activeMSlot,
                                    &nextSlot, NULL, NULL, NULL, 1, useExact);
            [enc endEncoding];
            rt->activeSlot = (int)nextSlot;
            rt->activeMSlot = 1 - rt->activeMSlot;

            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:ctx->bBestTok
                    sourceOffset:0
                        toBuffer:rt->bStepToks
               destinationOffset:(size_t)(k + 1u) * sizeof(uint32_t)
                            size:sizeof(uint32_t)];
#if HAS_DELTANET
            if (k + 1u < maxD) {
                int s = (int)(k + 1u);
                for (int di = 0; di < NUM_DELTANET_LAYERS; di++) {
                    [blit copyFromBuffer:ctx->bufDeltaM[di]
                            sourceOffset:(size_t)rt->activeMSlot * ctx->deltaMSlotBytes
                                toBuffer:rt->snapM[s][di]
                       destinationOffset:0
                                    size:ctx->deltaMSlotBytes];
                    [blit copyFromBuffer:ctx->bufDeltaC[di]
                            sourceOffset:(size_t)rt->activeSlot * ctx->deltaCSlotBytes
                                toBuffer:rt->snapC[s][di]
                       destinationOffset:0
                                    size:ctx->deltaCSlotBytes];
                }
            }
#endif
            [blit endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];

        for (uint32_t k = 0u; k < maxD; k++) {
            uint32_t tok = stepToks[k + 1u];
            outToks[k] = tok;
            rt->lastProposedToks[k] = tok;
        }
        rt->lastProposedD = (int)maxD;
        rt->lastStartPos = startPos;
        return (int)maxD;
    }
}

DRAFT_EXPORT int llm_draft_commit(void *handle, int acc, uint32_t newPos) {
    (void)newPos;
    if (!handle) return -1;
    DraftRuntime *rt = (DraftRuntime *)handle;
    if (rt->lastProposedD <= 0) return 0;
    if (acc >= rt->lastProposedD) {
        rt->hasPending = 1;
        rt->pendingTok = rt->lastProposedToks[rt->lastProposedD - 1];
        rt->pendingPos = rt->lastStartPos + (uint32_t)rt->lastProposedD;
        rt->pendingRestoreSnap = -1;
    } else if (acc == rt->lastProposedD - 1) {
        rt->hasPending = 0;
        rt->pendingRestoreSnap = -1;
    } else {
        rt->hasPending = 0;
        rt->pendingRestoreSnap = (acc >= 0) ? (acc + 1) : 1;
    }
    return 0;
}

DRAFT_EXPORT void llm_draft_destroy(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        DraftRuntime *rt = (DraftRuntime *)handle;
        engine_state_free(&rt->state);
        *rt = (DraftRuntime){ 0 };
        free(rt);
    }
}

#endif /* COMPILE_DRAFT_LIB */


/* === engine/metal_backend.m === */
#include <string.h>

static int metal_op_tokenize(EngineState *st, const TokenizeRequest *req, uint32_t *ids,
                             uint32_t cap, uint32_t *outLen) {
    if (!st || !st->backend || !req || !req->prompt) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->bpe.loaded) {
        fprintf(stderr, "ERROR: native BPE tokenizer (bpe_encoder.bin) not present in weights\n");
        return -1;
    }
    uint32_t n = 0;
    if (req->raw) {
        n = bpe_encode(&ctx->bpe, req->prompt, ids, cap);
    } else {
        n = bpe_encode_chat_fast(&ctx->bpe, st->effortVec, st->effortVecLen, req->systemPrompt,
                                 req->prompt, req->enableThinking, req->effort, ids, cap);
    }
    *outLen = n;
    return 0;
}

static int metal_op_prefill(EngineState *st, const PrefillRequest *req, PrefillResult *out) {
    return metal_prefill(st, req, out);
}

static int metal_op_forward(EngineState *st, const TreeRequest *req, TreeResult *out) {
    return metal_forward_tree(st, req, out);
}

static int metal_op_mtp_draft(EngineState *st, const MtpDraftRequest *req, MtpDraftResult *out) {
    return metal_mtp_draft(st, req, out);
}

static int metal_op_commit(EngineState *st, const CommitRequest *req) {
    return metal_commit_delta(st, req);
}

static int metal_op_warmup(EngineState *st, const MtpWarmupRequest *req) {
    return metal_warmup_mtp(st, req);
}

static int metal_op_catchup(EngineState *st, const MtpCatchupRequest *req) {
    return metal_mtp_catchup(st, req);
}

static int metal_op_save_prefix(EngineState *st, int slot, uint32_t len, int activeSlot,
                                int activeMSlot, const float *lastH, int pinned) {
    return metal_prefix_save(st, slot, len, activeSlot, activeMSlot, lastH, pinned);
}

static int metal_op_restore_prefix(EngineState *st, int slot, float *outLastH) {
    return metal_prefix_restore(st, slot, outLastH);
}

static int metal_op_profile(EngineState *st) {
    if (!st || !st->backend) return -1;
    engine_run_profile((EngineContext *)st->backend);
    return 0;
}

static int metal_op_serve(EngineState *st) {
    return engine_serve_stdio(st);
}

static int metal_op_trace_reset(EngineState *st) {
    if (!st || !st->backend) return 0;
    engine_trace_reset((EngineContext *)st->backend);
    return 0;
}

static int metal_op_draft_prefill(EngineState *st, const uint32_t *tokens, uint32_t len) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->hasDraftClient) return -1;
    return ctx->draftClient.prefillFn(ctx->draftClient.draftHandle, tokens, len);
}

static int metal_op_draft_propose(EngineState *st, uint32_t startTok, uint32_t startPos,
                                  uint32_t maxD, uint32_t *outToks) {
    if (!st || !st->backend) return 0;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->hasDraftClient) return 0;
    return ctx->draftClient.proposeFn(ctx->draftClient.draftHandle, startTok, startPos, maxD,
                                      outToks);
}

static int metal_op_draft_feed(EngineState *st, const uint32_t *tokens, uint32_t count,
                               uint32_t startPos) {
    if (!st || !st->backend) return 0;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->hasDraftClient) return 0;
    return ctx->draftClient.feedFn(ctx->draftClient.draftHandle, tokens, count, startPos);
}

static int metal_op_draft_commit(EngineState *st, int acc, uint32_t newPos) {
    if (!st || !st->backend) return 0;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (!ctx->hasDraftClient) return 0;
    return ctx->draftClient.commitFn(ctx->draftClient.draftHandle, acc, newPos);
}

const BackendOps *llm_backend_ops(void) {
    static const BackendOps ops = {
        .init = metal_context_init,
        .load_weights = metal_load_weights,
        .alloc = metal_alloc,
        .tokenize = metal_op_tokenize,
        .prefill = metal_op_prefill,
        .forward_tree = metal_op_forward,
        .mtp_draft = metal_op_mtp_draft,
        .commit_delta = metal_op_commit,
        .warmup_mtp = metal_op_warmup,
        .mtp_catchup = metal_op_catchup,
        .save_prefix = metal_op_save_prefix,
        .restore_prefix = metal_op_restore_prefix,
        .release_prefix = metal_prefix_release,
        .prefix_bytes = metal_prefix_bytes,
        .reset_state = metal_reset_state,
        .profile = metal_op_profile,
        .serve_stdio = metal_op_serve,
        .draft_prefill = metal_op_draft_prefill,
        .draft_propose = metal_op_draft_propose,
        .draft_feed = metal_op_draft_feed,
        .draft_commit = metal_op_draft_commit,
        .trace_reset = metal_op_trace_reset,
        .shutdown = metal_context_free,
        .supports_mtp = HAS_MTP,
        .supports_draft = 1,
        .supports_prefix_cache = 1,
        .supports_sampling = 1,
        .supports_serve = 1,
        .supports_tokenizer = 1,
    };
    return &ops;
}

