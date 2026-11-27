#ifndef LLM_INNER_ENGINE_ABI_H
#define LLM_INNER_ENGINE_ABI_H

/*
 * Portable engine ABI. This header is concatenated into the generated
 * engine.h and must stay free of Metal/CUDA/Foundation/ObjC declarations so
 * the C11 core can be compiled and linked against any backend.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "chat_prefix.h"

#define LAYER_FILE_MARKER 64u
#define LAYER_LAYOUT_MAGIC 0x594C5241u /* "ARLY" */

/* SB512 matrix: 16-byte header {rows, cols, nSB, SB_MAGIC}, 16 fp16 codebook
 * entries, then rows*nSB superblocks. */
#define SB_HEADER_BYTES 16u
#define SB_CODEBOOK_ENTRIES 16u
#define SB_PAYLOAD_OFF (SB_HEADER_BYTES + SB_CODEBOOK_ENTRIES * 2u)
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

typedef struct {
    uint32_t rows, cols, nSB;
    size_t cbOff, sbOff;
    uint16_t codebook[SB_CODEBOOK_ENTRIES]; /* fp16 bits */
} QMatSB;

typedef struct {
    uint32_t rows, cols, nSB;
    uint32_t offset;
    uint32_t cbOff, sbOff; /* absolute offsets inside layer_XX.bin */
} LayerMatrixLayout;

/* Generated per-layer weight layout. Consumed by every backend; no backend
 * may hardcode layer_XX.bin offsets. */
typedef struct {
    uint32_t magic;
    uint32_t bytes;
    uint32_t kind, layerIdx;
    uint32_t inNormOff, postNormOff;
    uint32_t convWOff, aLogOff, dtBiasOff, headNormOff, wAOff, wBOff;
    uint32_t qNormOff, kNormOff;
    LayerMatrixLayout wQkv, wZ, wQ, wK, wV, wO, wGate, wUp, wDown;
} LayerLayout;

typedef struct {
    uint32_t magic;
    uint32_t bytes;
    uint32_t preNormEmbOff, preNormHidOff, inNormOff, postNormOff;
    uint32_t qNormOff, kNormOff, outNormOff;
    LayerMatrixLayout fc, wQ, wK, wV, wO, wGate, wUp, wDown;
} MtpLayout;

#define DELTANET_BUF_SLOTS (NUM_DELTANET_LAYERS > 0 ? NUM_DELTANET_LAYERS : 1)
#define ATTN_KV_MAIN_SLOTS (NUM_FULL_ATTN_LAYERS > 0 ? NUM_FULL_ATTN_LAYERS : 1)
#define ATTN_KV_TOTAL_SLOTS (ATTN_KV_MAIN_SLOTS + (HAS_MTP ? 2 : 0))
#define MTP_KV_MAIN_IDX (NUM_FULL_ATTN_LAYERS)
#define MTP_KV_ALT_IDX (NUM_FULL_ATTN_LAYERS + 1)

/* mode values (0=base, 1..6=MTP, 7=external draft model, 8=PLD+MTP hybrid tree) */
#define MODE_DRAFT 7
#define MODE_HYBRID 8

/* lmHeadMode values */
#define LMHEAD_MIPS_I8 0
#define LMHEAD_EXACT_I8 1
#define LMHEAD_AUTO 2

/* prewarmEffort values */
#define PREWARM_OFF 0
#define PREWARM_EAGER 1
#define PREWARM_LAZY 2

#define MIPS_MAX_K 64u

typedef struct {
    uint32_t basePos, maxCtx, B, stride, useM4, splitPos, linearCausal, pad0;
    uint32_t depth[MAX_B];
    uint32_t ancMask[MAX_B];
} AttnTreeHost;

/* F5-T03: split-K/GQA2 decode attention parameters (same prefix as AttnTreeHost). */
typedef struct {
    uint32_t basePos, maxCtx, B, stride, useM4, splitPos, linearCausal, pad0;
    uint32_t depth[MAX_B];
    uint32_t ancMask[MAX_B];
    uint32_t split;
    uint32_t flags; /* bit0: qNorm pre-scaled by inv_sqrt(headDim) (AOT) */
} AttnSplitP;

typedef struct {
    uint32_t tok1, tok2;
    float val1, val2;
} Top2Host;

typedef struct {
    uint32_t B, activeSlot, stride, useM4;
    uint32_t mActiveSlot, mScratchSlot, mSaveNode0, mSaveLast;
    uint32_t isPrefill, mSaveTargetPlus1, pad1, pad2;
    int32_t parent[MAX_B];
    uint32_t workSlot[MAX_B];
} TreeMetaHost;

typedef struct {
    uint32_t mActiveSlot, mScratchSlot, pathLen, useM4;
    uint32_t path[MAX_B];
} CommitMetaHost;

typedef struct {
    int active;
    int mAct;
    int mScr;
    int pathLen;
    uint32_t path[MAX_B];
} PendingDeltaCommit;

typedef struct {
    uint32_t vocabSize, blobLen;
    uint32_t *offsets;
    char *blob;
} VocabDec;

/* Trace counters for CPU encode / GPU execution / dispatches (F0-T04). */
typedef struct {
    double encodeMs;
    double commitMs;
    double waitMs;
    double cbWallMs;
    double gpuMs;
    double hostMs;
    uint64_t dispatches;
    uint64_t setBufferCalls;
    uint64_t setBytesCalls;
    uint64_t pipelineCalls;
    uint64_t commandBuffers;
} EngineTraceDelta;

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
    void *store; /* backend-owned GPU snapshot */
} PrefixSnapshot;

typedef struct {
    PrefixSnapshot *slots;
    int maxSlots;
    int count;
    uint64_t tick;
    int prewarmedEfforts;
    int prewarmedPrefixes;
    uint64_t saves;
    uint64_t hitsLive;
    uint64_t hitsSnapshot;
    uint64_t misses;
    uint64_t evictions;
    uint64_t skippedFull;
} PrefixCache;

typedef struct {
    int mode;
    const char *modeStr;
    int useNgram;
    int useMitchell;
    int useDeltaWy;
    int useEpilogue;
    int useWidePrefill;
    int useAotZeroUlp;
    int lmHeadMode;
    int useMlock;
    int useMlockKv;
    int useShaderCache;
    int prefixSnapshotHalf;
    int prefixSnapshotKvInt8;
    int prefixCacheSlots;
    int prewarmEffort;
    int mipsK;
    int mtpMipsK;
    int pldMinN;
    int pldMaxD;
    float confThresh;
    int adaptMaxD;
    int genTokens;
    int promptFilter;
    int doProfile;
    int doTrace;
    int doWarmup;
    int serveStdio;
    uint32_t maxCtx;
    uint32_t prefillB;
    int prefillBAuto;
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
    int hybridMtpD;
    int hybridPldD;
    int useRopeTable;
    int hybridPldStrong; /* skip the MTP branch when the PLD match length reaches this */
    int specAbort;       /* stop proposing drafts when observed acceptance is too low */
    int profileCtx;      /* --profile-ctx: attention span measured by the component profiler (default 128) */
    int profileBMax;     /* --profile-b-max: cap the batch sizes exercised by the component profiler */
    int flashGqa2;       /* decode attention: two query heads per threadgroup (flag; default 0) */
    int flashSplit;      /* decode attention: FlashDecoding split factor (1 = off) */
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
    int bHist[MAX_B];
    uint64_t rngState;
    int hasTrace;
    EngineTraceDelta tracePrefill;
    EngineTraceDelta traceDecode;
} GenerateResult;

/* ---- backend request/result contracts ---- */

typedef struct {
    const uint32_t *tokens;
    uint32_t startPos;
    uint32_t endPos;
    uint32_t matchLen;
    uint32_t fullLen;
    int activeSlot;
    int activeMSlot;
    int doLmHeadAtEnd;
    int useExactLm;
    /* Hidden state of token matchLen-1 when the segment continues a cached prefix;
     * used to warm the first MTP KV slot of the segment (NULL when unavailable). */
    const float *prevLastH;
} PrefillRequest;

typedef struct {
    int activeSlot;
    int activeMSlot;
    int hasPred;
    uint32_t predTok;
    int logitsValid;
    const float *logits; /* [VOCAB], valid until the next backend op */
    float lastH[HIDDEN];
} PrefillResult;

#define TREE_SOURCE_MANUAL 0
#define TREE_SOURCE_MTP_LINEAR 1

typedef struct {
    uint32_t source;
    const uint32_t *inBatch;
    const int32_t *parent;
    const uint32_t *depth;
    const uint32_t *ancMask;
    uint32_t B;
    uint32_t curTok;
    uint32_t curPos;
    uint32_t mtpDepth;
    int activeSlot;
    int activeMSlot;
    const uint32_t *workSlots;
    int doLmHead;
    int useExactLm;
    uint32_t mSaveTarget;
    const float *lastH;
} TreeRequest;

typedef struct {
    uint32_t inBatch[MAX_B];
    int32_t parent[MAX_B];
    uint32_t depth[MAX_B];
    uint32_t ancMask[MAX_B];
    uint32_t B;
    uint32_t outT[MAX_B];
    int logitsValid;
    const float *logits;
    const float *hidden; /* [B][HIDDEN], valid until the next backend op */
} TreeResult;

#define MTP_DRAFT_PROBE 0
#define MTP_DRAFT_TREE6 1
#define MTP_DRAFT_TREE8 2

typedef struct {
    uint32_t curTok;
    uint32_t curPos;
    uint32_t depth;
    int activeSlot;
    int activeMSlot;
    const float *lastH;
} MtpDraftRequest;

typedef struct {
    uint32_t tokens[MAX_B];
    uint32_t count;
    Top2Host top2[3];
    int hasTop2;
} MtpDraftResult;

typedef struct {
    uint32_t startPos;
    uint32_t count;
    uint32_t warmHStartIdx;
    uint32_t warmTokStartIdx;
} MtpWarmupRequest;

typedef struct {
    uint32_t startPos;
    uint32_t curPos;
    int acc;
    uint32_t inBatch[MAX_B];
    uint32_t path[MAX_B];
    int pathLen;
    float lastH[HIDDEN];
} MtpCatchupRequest;

typedef struct {
    int flush;
    int altWon;
    uint32_t curPos;
    uint32_t path[MAX_B];
    int pathLen;
    int record;
    int mAct;
    int mScr;
} CommitRequest;

typedef struct {
    const char *systemPrompt;
    const char *prompt;
    const char *effort;
    int enableThinking;
    int raw;
} TokenizeRequest;

typedef struct BackendOps BackendOps;

typedef struct EngineState {
    EngineConfig cfg;
    const BackendOps *ops;
    void *backend;
    VocabDec vocab;
    ChatPrefixTable chatPrefixes;
    uint32_t effortVec[3][64];
    uint32_t effortVecLen[3];
    int bpeLoaded;
    uint64_t rngState;
    uint32_t *liveTokens;
    uint32_t liveLen;
    int liveSlot;
    int liveMSlot;
    float liveLastH[HIDDEN];
    uint32_t *histBuf;
    PldIndex pldIdx;
    SampleCand *sampleCandBuf;
    PrefixCache prefixCache;
    EngineTraceDelta trace;
    double loadMs;
    size_t lockedBytes;
    double totalLayerBytes;
    double mtpBytes;
    double lmFileSz;
    int usingBundle;
    int residencyPinned;
} EngineState;

struct BackendOps {
    int (*init)(EngineState *st, const EngineConfig *cfg);
    int (*load_weights)(EngineState *st);
    int (*alloc)(EngineState *st);
    int (*tokenize)(EngineState *st, const TokenizeRequest *req, uint32_t *ids,
                    uint32_t cap, uint32_t *outLen);
    int (*prefill)(EngineState *st, const PrefillRequest *req, PrefillResult *out);
    int (*forward_tree)(EngineState *st, const TreeRequest *req, TreeResult *out);
    int (*mtp_draft)(EngineState *st, const MtpDraftRequest *req, MtpDraftResult *out);
    int (*commit_delta)(EngineState *st, const CommitRequest *req);
    int (*warmup_mtp)(EngineState *st, const MtpWarmupRequest *req);
    int (*mtp_catchup)(EngineState *st, const MtpCatchupRequest *req);
    int (*save_prefix)(EngineState *st, int slot, uint32_t len, int activeSlot,
                       int activeMSlot, const float *lastH, int pinned);
    int (*restore_prefix)(EngineState *st, int slot, float *outLastH);
    void (*release_prefix)(EngineState *st, int slot);
    size_t (*prefix_bytes)(EngineState *st);
    int (*reset_state)(EngineState *st);
    int (*profile)(EngineState *st);
    int (*serve_stdio)(EngineState *st);
    int (*draft_prefill)(EngineState *st, const uint32_t *tokens, uint32_t len);
    int (*draft_propose)(EngineState *st, uint32_t startTok, uint32_t startPos,
                         uint32_t maxD, uint32_t *outToks);
    int (*draft_feed)(EngineState *st, const uint32_t *tokens, uint32_t count,
                      uint32_t startPos);
    int (*draft_commit)(EngineState *st, int acc, uint32_t newPos);
    int (*trace_reset)(EngineState *st);
    void (*shutdown)(EngineState *st);
    int supports_mtp;
    int supports_draft;
    int supports_prefix_cache;
    int supports_sampling;
    int supports_serve;
    int supports_tokenizer;
};



/* Backend entry point: returns the ops table for this translation unit. */
const BackendOps *llm_backend_ops(void);

/* Generated layout tables (defined once in the portable core). */
extern const LayerLayout MODEL_LAYER_LAYOUTS[NUM_LAYERS];
extern const MtpLayout MODEL_MTP_LAYOUT;

/* Core API (implemented by engine.c). */
int engine_state_init(EngineState *st, const EngineConfig *cfg);
void engine_state_free(EngineState *st);
GenerateResult engine_generate(EngineState *st, const GenerateRequest *req);
void engine_warmup_gpu(EngineState *st);
int engine_prefill_prefix(EngineState *st, const uint32_t *tokens, uint32_t len,
                          int *outActiveSlot, int *outActiveMSlot, float *outLastH);
void engine_prewarm_efforts(EngineState *st);
int engine_parse_args(int argc, char **argv, EngineConfig *cfg);
const char *engine_usage(void);

/* Prefix cache policy (engine.c) plus backend storage hooks. */
void prefix_cache_init(EngineState *st, int maxSlots);
void prefix_cache_free(EngineState *st);
int prefix_cache_find_best(const EngineState *st, const uint32_t *promptIds, uint32_t promptLen);
void prefix_cache_restore(EngineState *st, int slotIdx, float *outLastH);
void prefix_cache_save(EngineState *st, const uint32_t *tokens, uint32_t len, int activeSlot,
                       int activeMSlot, const float *lastH, int pinned);
size_t prefix_cache_estimate_slot_bytes(uint32_t maxCtx);
size_t prefix_cache_estimate_slot_bytes_ex(uint32_t maxCtx, int deltaHalf, int kvInt8);

/* Utility helpers shared by core and backends. */
int engine_read_weight_asset(const char *weightsArg, const char *name, uint8_t **outData,
                             size_t *outLen);
int engine_detect_chat_prefix_len(const EngineState *st, const uint32_t *promptIds,
                                  uint32_t promptLen);
int use_exact_lm_for_req(const EngineConfig *cfg, int doSample);
void engine_trace_print_kv(FILE *stream, const char *phase, const EngineTraceDelta *delta);
void engine_trace_delta(const EngineTraceDelta *before, const EngineTraceDelta *after,
                        EngineTraceDelta *out);

#endif /* LLM_INNER_ENGINE_ABI_H */
