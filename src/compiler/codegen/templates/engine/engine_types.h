#ifndef LLM_INNER_ENGINE_TYPES_H
#define LLM_INNER_ENGINE_TYPES_H

#include "../model_config.h"
#include "../common/lmw_format.h"
#include "bpe_tokenizer.h"
#include "chat_prefix.h"
#include "draft_api.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#ifndef ENABLE_DELTANET_WY
#define ENABLE_DELTANET_WY HAS_DELTANET
#endif
#ifndef ENABLE_SB512_EPILOGUE
#define ENABLE_SB512_EPILOGUE 1
#endif
#ifndef ENABLE_AOT_ZERO_ULP
#define ENABLE_AOT_ZERO_ULP 1
#endif
#ifndef ENABLE_HORIZONTAL_FUSION
#define ENABLE_HORIZONTAL_FUSION 0
#endif
#ifndef ENABLE_WIDE_TREE_SUPERMATRIX
#define ENABLE_WIDE_TREE_SUPERMATRIX 0
#endif
#ifndef ENABLE_VERTICAL_SRAM_MEGABLOCK
#define ENABLE_VERTICAL_SRAM_MEGABLOCK 0
#endif
#ifndef MEGABLOCK_MAX_SRAM_B
#define MEGABLOCK_MAX_SRAM_B 0
#endif
#ifndef PWL_ACT_MODE
#define PWL_ACT_MODE 0
#endif
#ifndef ENABLE_CROSS_LAYER_COLLAPSE
#define ENABLE_CROSS_LAYER_COLLAPSE 0
#endif
#ifndef COLLAPSE_NUM_PAIRS
#define COLLAPSE_NUM_PAIRS 0
#endif
#ifndef COLLAPSE_STRATEGY_ID
#define COLLAPSE_STRATEGY_ID 0
#endif
#ifndef COLLAPSE_PAIR_MASK_LO
#define COLLAPSE_PAIR_MASK_LO 0u
#endif
#ifndef COLLAPSE_PAIR_MASK_HI
#define COLLAPSE_PAIR_MASK_HI 0u
#endif

static inline int metal_layer_is_collapsed(int layerIdx) {
#if ENABLE_CROSS_LAYER_COLLAPSE
    if (layerIdx < 0 || layerIdx >= 64) return 0;
    if (layerIdx < 32) {
        return (int)(((uint32_t)(COLLAPSE_PAIR_MASK_LO) >> (uint32_t)layerIdx) & 1u);
    }
    return (int)(((uint32_t)(COLLAPSE_PAIR_MASK_HI) >> (uint32_t)(layerIdx - 32)) & 1u);
#else
    (void)layerIdx;
    return 0;
#endif
}

#define EMB8_MAGIC 0x38424D45u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t rows;
    uint32_t cols;
    uint32_t dataOff;
    uint32_t scaleOff;
    uint32_t groupSize;
} EmbedI8Header;

#define DELTANET_BUF_SLOTS (NUM_DELTANET_LAYERS > 0 ? NUM_DELTANET_LAYERS : 1)
#define ATTN_KV_MAIN_SLOTS (NUM_FULL_ATTN_LAYERS > 0 ? NUM_FULL_ATTN_LAYERS : 1)
#define ATTN_KV_TOTAL_SLOTS (ATTN_KV_MAIN_SLOTS + (HAS_MTP ? 2 : 0))
#define MTP_KV_MAIN_IDX (NUM_FULL_ATTN_LAYERS)
#define MTP_KV_ALT_IDX (NUM_FULL_ATTN_LAYERS + 1)

/* mode values (0=base, 1..6=MTP, 7=external draft model) */
#define MODE_DRAFT 7

/* lmHeadMode values */
#define LMHEAD_MIPS_I8  0
#define LMHEAD_EXACT_I8 1
#define LMHEAD_AUTO     2

/* prewarmEffort values */
#define PREWARM_OFF   0
#define PREWARM_EAGER 1
#define PREWARM_LAZY  2

/* SB512 matrix: 16-byte header {rows, cols, nSB, SB_MAGIC}, 16 fp16 codebook entries, then rows*nSB superblocks. */
#define SB_HEADER_BYTES 16u
#define SB_CODEBOOK_ENTRIES 16u
#define SB_PAYLOAD_OFF (SB_HEADER_BYTES + SB_CODEBOOK_ENTRIES * 2u)

typedef struct {
    uint32_t rows, cols, nSB;
    size_t cbOff, sbOff;
    uint16_t codebook[SB_CODEBOOK_ENTRIES]; /* fp16 bits, bound to the kernels with setBytes */
} QMatSB;

#define MIPS_MAX_K 64u /* select_top_k_64 holds chosen[64] */

typedef struct {
    uint32_t tok1, tok2;
    float val1, val2;
} Top2Host;

typedef struct {
    uint32_t B, activeSlot, stride, useM4;
    uint32_t mActiveSlot, mScratchSlot, mSaveNode0, mSaveLast;
    uint32_t isPrefill, mSaveTargetPlus1, pad1, pad2;
    int32_t parent[8];
    uint32_t workSlot[8];
} TreeMetaHost;

typedef struct {
    uint32_t mActiveSlot, mScratchSlot, pathLen, useM4;
    uint32_t path[8];
} CommitMetaHost;

typedef struct {
    int active;
    int mAct;
    int mScr;
    int pathLen;
    uint32_t path[8];
} PendingDeltaCommit;

typedef struct {
    uint32_t basePos, maxCtx, B, stride, useM4, splitPos, linearCausal, pad0;
    uint32_t depth[8];
    uint32_t ancMask[8];
} AttnTreeHost;

typedef struct {
    uint32_t vocabSize, blobLen;
    uint32_t *offsets;
    char *blob;
} VocabDec;

typedef struct {
    char name[64];
    uint32_t len;
    uint32_t *ids;
} Prompt;

typedef struct {
    uint32_t tok;
    float val;
} SampleCand;

#define PLD_HASH_BITS 14u
#define PLD_HASH_SIZE (1u << PLD_HASH_BITS)

typedef struct {
    int32_t *head;      /* [PLD_HASH_SIZE], initialized to -1 */
    int32_t *prev;      /* [cap], linked list of prior bigram positions */
    uint32_t cap;
    int len;
} PldIndex;

typedef struct {
    uint32_t *tokens;
    uint32_t tokCap;
    uint32_t len;
    int pinned;
    uint64_t lruTick;
    uint8_t *deltaM;
    uint8_t *deltaC;
    __fp16 *kCache;       /* compact [NUM_FULL_ATTN_LAYERS][ATTN_KVH][kvCapLen][ATTN_HD] */
    __fp16 *vCache;       /* compact [NUM_FULL_ATTN_LAYERS][ATTN_KVH][kvCapLen][ATTN_HD] */
    __fp16 *mtpK;         /* compact [ATTN_KVH][mtpKvCapLen][ATTN_HD] */
    __fp16 *mtpV;         /* compact [ATTN_KVH][mtpKvCapLen][ATTN_HD] */
    uint32_t kvCapLen;
    uint32_t mtpKvCapLen;
    uint32_t mtpLen;
    float lastH[HIDDEN];
} PrefixSnapshot;

typedef struct {
    PrefixSnapshot *slots;
    int maxSlots;
    int count;
    uint64_t tick;
    int prewarmedEfforts;
    int prewarmedPrefixes;
} PrefixCache;

typedef struct {
    int mode;
    const char *modeStr;
    int useNgram;
    int useMitchell;
    int useDeltaWy;       /* 1 = Chunkwise WY MMA (B<=8, B=16, commit), 0 = sequential fallback */
    int useEpilogue;      /* 1 = epilogue_split_rms (wO+Res, wGate+wUp+SwiGLU, wDown+Res), 0 = unfused */
    int useAotZeroUlp;    /* 1 = 0-ULP AOT constants (qNorm*inv_sqrt_d, exp(aLog)) */
    int lmHeadMode;       /* LMHEAD_MIPS_I8 / LMHEAD_EXACT_I8 / LMHEAD_AUTO */
    int useMlock;
    int useMlockKv;
    int prefixCacheSlots;
    int prewarmEffort;    /* PREWARM_OFF / PREWARM_EAGER / PREWARM_LAZY */
    int mipsK;
    int mtpMipsK;       /* default 8 (4..64) - lossless draft MIPS clusters */
    int pldMinN;        /* default HAS_MTP ? 3 : 2 */
    int pldMaxD;        /* default min(3, MAX_B - 1) */
    float confThresh;
    int adaptMaxD;
    int genTokens;
    int promptFilter;
    int doProfile;
    int serveStdio;
    uint32_t maxCtx;
    uint32_t prefillB;
    const char *weightsDir;
    const char *shadersDir;
    const char *outJson;
    const char *promptIdsArg;
    const char *promptText;
    const char *rawPromptText;
    const char *systemPrompt;
    const char *tokenizeText;
    const char *effortArg;
    int enableThinking;
    const char *stopIdsArg;
    float temperature;
    float topP;
    int topK;
    uint64_t seed;
    int hasSeed;
    const char *collapseWeightsPath;
    const char *dumpPairIoArg;
    const char *draftArtifactDir;
    int draftDepth;
} EngineConfig;

typedef void (*TokenEmitFn)(uint32_t tokenId, void *userData);

typedef struct {
    const uint32_t *promptIds;
    uint32_t promptLen;
    uint32_t cachePrefixLen;
    int maxTokens;
    const uint32_t *stopTokens;
    int numStopTokens;
    float temperature;
    float topP;
    int topK;
    uint64_t rngState;
    int doSample;
    TokenEmitFn onToken;
    void *onTokenUser;
    uint32_t *outTokens;
} GenerateRequest;

typedef struct {
    int numGenerated;
    const char *finishReason;
    double prefillMs;
    double decodeMs;
    double mtpMs;
    double verMs;
    uint32_t cachedPrefixTokens;
    const char *cacheMode;
    int verSteps;
    int draftProp;
    int draftAcc;
    int ngProp;
    int ngAcc;
    int altWins;
    int commitSteps;
    int bHist[8];
    uint64_t rngState;
} GenerateResult;

#ifdef __OBJC__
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
    id<MTLComputePipelineState> pSbResK1, pSbResB4, pSbResB6, pSbResB8, pSbResB16, pSbResB32, pSbResB64;
    id<MTLComputePipelineState> pSbGateUpK1, pSbGateUpB4, pSbGateUpB6, pSbGateUpB8, pSbGateUpB16, pSbGateUpB32, pSbGateUpB64;
    id<MTLComputePipelineState> pSmallMv, pSmallAbFused, pSmallAbMma;
    id<MTLComputePipelineState> pDConv, pDQK, pDRec, pDPrefChunk, pDPrefNorm, pDCommit;
    id<MTLComputePipelineState> pDWyB8, pDWyB16, pDCommitWy;
    id<MTLComputePipelineState> pPrepKV, pFlash, pFlashAot, pFlashPref, pPrepMtp2, pFlMtp2, pFlMtp2Aot;
    id<MTLComputePipelineState> pExactMma, pExactArg;
    id<MTLComputePipelineState> pMipsF, pMipsTK, pMipsPr, pMipsTop2;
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

typedef struct {
    EngineConfig cfg;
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

    VocabDec vocab;
    BpeEncoder bpe;
    ChatPrefixTable chatPrefixes;
    uint64_t rngState;
    uint32_t effortVec[3][64];
    uint32_t effortVecLen[3];
    int embFd;
    __fp16 *embedH;
    size_t embedAligned;
    int embedI8;
    size_t embedDataOff;
    size_t embedScaleOff;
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
    uint32_t mipsRowCap; /* rowMap/pScore entries: rows of the MIPS_MAX_K largest clusters */
    size_t lmWOff, lmScOff, lmFineCOff, lmFineOffOff, lmTokIdsOff;

    id<MTLBuffer> bufInvFreq;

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

    id<MTLBuffer> bInToks, bH, bR, bRmsInv, bXnXT, bQkv, bZ, bA, bB;
    id<MTLBuffer> bKraw, bVraw, bMixed, bQn, bKn, bMixXT, bOout;
    id<MTLBuffer> bGate, bUp, bActXT, bDown;

    id<MTLBuffer> bMtpCat, bMtpH, bMtpTok, bMtpT2, bDummyU;
    id<MTLBuffer> bWarmH, bWarmTok;
    uint32_t warmCap;

    id<MTLBuffer> bExactSc, bFScores, bRowMap, bRowCnt, bDispArgs, bPScore, bBestTok;

    uint32_t *liveTokens;
    uint32_t liveLen;
    int liveSlot;
    int liveMSlot;
    float liveLastH[HIDDEN];

    PrefixCache prefixCache;

    uint32_t *histBuf;
    PldIndex pldIdx;
    SampleCand *sampleCandBuf;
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
} EngineContext;
#endif

#endif /* LLM_INNER_ENGINE_TYPES_H */
