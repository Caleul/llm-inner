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
