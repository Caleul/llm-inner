#include "draft_api.h"
#include "engine_types.h"
#include "layer_dispatch.h"
#include "metal_runtime.h"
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
