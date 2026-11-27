#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include "engine.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

const uint32_t MODEL_EOS_TOKENS[MODEL_NUM_EOS_TOKENS] = MODEL_EOS_TOKENS_INIT;
const uint8_t MODEL_LAYER_TYPES[NUM_LAYERS] = MODEL_LAYER_TYPES_INIT;
const LayerLayout MODEL_LAYER_LAYOUTS[NUM_LAYERS] = { MODEL_LAYER_LAYOUT_INIT };
const MtpLayout MODEL_MTP_LAYOUT = MODEL_MTP_LAYOUT_INIT;

int use_exact_lm_for_req(const EngineConfig *cfg, int doSample) {
    if (!cfg) return 0;
    if (cfg->lmHeadMode == LMHEAD_EXACT_I8) return 1;
    if (cfg->lmHeadMode == LMHEAD_AUTO) return doSample ? 1 : 0;
    return 0;
}

static uint64_t core_random_seed(void) {
    uint64_t v = (uint64_t)time(NULL);
    v ^= ((uint64_t)getpid() << 32);
    v ^= (uint64_t)(uintptr_t)&v;
    return v * 6364136223846793005ULL + 1442695040888963407ULL;
}

void engine_trace_delta(const EngineTraceDelta *before, const EngineTraceDelta *after,
                        EngineTraceDelta *out) {
    if (!before || !after || !out) return;
    out->encodeMs = after->encodeMs - before->encodeMs;
    out->commitMs = after->commitMs - before->commitMs;
    out->waitMs = after->waitMs - before->waitMs;
    out->cbWallMs = after->cbWallMs - before->cbWallMs;
    out->gpuMs = after->gpuMs - before->gpuMs;
    out->hostMs = after->hostMs - before->hostMs;
    out->dispatches = after->dispatches - before->dispatches;
    out->setBufferCalls = after->setBufferCalls - before->setBufferCalls;
    out->setBytesCalls = after->setBytesCalls - before->setBytesCalls;
    out->pipelineCalls = after->pipelineCalls - before->pipelineCalls;
    out->commandBuffers = after->commandBuffers - before->commandBuffers;
}

void engine_trace_print_kv(FILE *stream, const char *phase, const EngineTraceDelta *delta) {
    if (!stream || !phase || !delta) return;
    double idle = delta->cbWallMs - delta->encodeMs - delta->commitMs - delta->gpuMs;
    if (idle < 0.0) idle = 0.0;
    fprintf(stream,
            " | trace %s enc=%.1f commit=%.1f wait=%.1f gpu=%.1f oth=%.1f cb=%.1f host=%.1f "
            "disp=%llu setB=%llu setBy=%llu cbs=%llu",
            phase, delta->encodeMs, delta->commitMs, delta->waitMs, delta->gpuMs, idle,
            delta->cbWallMs, delta->hostMs, (unsigned long long)delta->dispatches,
            (unsigned long long)delta->setBufferCalls, (unsigned long long)delta->setBytesCalls,
            (unsigned long long)delta->commandBuffers);
}

static int core_load_vocab(EngineState *st) {
    uint8_t *data = NULL;
    size_t len = 0;
    if (engine_read_weight_asset(st->cfg.weightsDir, "vocab_decode.bin", &data, &len) != 0) {
        fprintf(stderr, "WARN: vocab_decode.bin not available; token text will be omitted\n");
        return 0;
    }
    int rc = load_vocab_mem(data, len, &st->vocab);
    free(data);
    return rc;
}

static void core_load_chat_prefixes(EngineState *st) {
    uint8_t *data = NULL;
    size_t len = 0;
    if (engine_read_weight_asset(st->cfg.weightsDir, "chat_prefixes.bin", &data, &len) != 0) return;
    if (chat_prefix_load_mem(&st->chatPrefixes, data, len) != 0) {
        fprintf(stderr, "ERROR: chat_prefixes.bin is invalid\n");
    }
    free(data);
    if (st->chatPrefixes.loaded) {
        fprintf(stderr, "  ChatPrefix: loaded %u fixed vectors\n", st->chatPrefixes.count);
    }
}

static int core_validate_ops(const EngineState *st) {
    const BackendOps *ops = st->ops;
    if (!ops || !ops->init || !ops->prefill || !ops->forward_tree) {
        fprintf(stderr, "ERROR: backend does not provide the required BackendOps\n");
        return -1;
    }
    if (st->cfg.mode > 0 && st->cfg.mode != MODE_DRAFT && !ops->supports_mtp) {
        fprintf(stderr, "ERROR: --mode=%s is not supported by this backend (no MTP)\n",
                st->cfg.modeStr ? st->cfg.modeStr : "?");
        return -1;
    }
    if (st->cfg.mode == MODE_DRAFT && !ops->supports_draft) {
        fprintf(stderr, "ERROR: --mode=draft is not supported by this backend\n");
        return -1;
    }
    if (st->cfg.prefixCacheSlots > 0 && !ops->save_prefix) {
        fprintf(stderr, "ERROR: --prefix-cache needs a backend with save/restore_prefix\n");
        return -1;
    }
    if (st->cfg.doProfile && !ops->profile) {
        fprintf(stderr, "ERROR: --profile is not supported by this backend\n");
        return -1;
    }
    if (st->cfg.serveStdio && !ops->serve_stdio) {
        fprintf(stderr, "ERROR: --serve-stdio is not supported by this backend\n");
        return -1;
    }
    if (st->cfg.temperature > 0.0f && !ops->supports_sampling &&
        st->cfg.lmHeadMode != LMHEAD_MIPS_I8) {
        fprintf(stderr, "ERROR: this backend only supports greedy decoding\n");
        return -1;
    }
    return 0;
}

static void core_normalize_config(EngineState *st) {
    EngineConfig *cfg = &st->cfg;
#if !HAS_MTP
    if (cfg->mode > 0 && cfg->mode != MODE_DRAFT) {
        cfg->mode = 0;
        cfg->modeStr = "base";
    }
#endif
    if (st->ops && !st->ops->supports_mtp && cfg->mode > 0 && cfg->mode != MODE_DRAFT) {
        cfg->mode = 0;
        cfg->modeStr = "base";
        cfg->useNgram = 0;
    }
#if !HAS_DELTANET || !ENABLE_DELTANET_WY
    cfg->useDeltaWy = 0;
#endif
#if !ENABLE_SB512_EPILOGUE
    cfg->useEpilogue = 0;
#endif
#if !ENABLE_AOT_ZERO_ULP
    cfg->useAotZeroUlp = 0;
#endif
}

int engine_state_init(EngineState *st, const EngineConfig *cfg) {
    if (!st || !cfg) return -1;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    st->ops = llm_backend_ops();
    core_normalize_config(st);
    if (core_validate_ops(st) != 0) return -1;

    uint32_t cap = st->cfg.maxCtx + 16u;
    st->liveTokens = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    st->histBuf = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    st->pldIdx.head = (int32_t *)malloc((size_t)PLD_HASH_SIZE * sizeof(int32_t));
    st->pldIdx.prev = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    st->pldIdx.cap = cap;
    st->sampleCandBuf = (SampleCand *)malloc((size_t)VOCAB * sizeof(SampleCand));
    if (!st->liveTokens || !st->histBuf || !st->pldIdx.head || !st->pldIdx.prev ||
        !st->sampleCandBuf) {
        fprintf(stderr, "ERROR: out of memory allocating engine state\n");
        engine_state_free(st);
        return -1;
    }
    if (core_load_vocab(st) != 0) {
        fprintf(stderr, "ERROR: invalid vocab_decode.bin\n");
        engine_state_free(st);
        return -1;
    }
    core_load_chat_prefixes(st);
    prefix_cache_init(st, st->cfg.prefixCacheSlots);
    st->rngState = st->cfg.hasSeed ? st->cfg.seed : core_random_seed();

    if (st->ops->init(st, &st->cfg) != 0) {
        fprintf(stderr, "ERROR: backend initialization failed\n");
        engine_state_free(st);
        return -1;
    }
    if (st->ops->load_weights && st->ops->load_weights(st) != 0) {
        fprintf(stderr, "ERROR: backend weight load failed\n");
        engine_state_free(st);
        return -1;
    }
    if (st->ops->alloc && st->ops->alloc(st) != 0) {
        fprintf(stderr, "ERROR: backend allocation failed\n");
        engine_state_free(st);
        return -1;
    }
    if (st->cfg.doTrace && st->ops->trace_reset) st->ops->trace_reset(st);
    return 0;
}

void engine_state_free(EngineState *st) {
    if (!st) return;
    prefix_cache_free(st);
    if (st->ops && st->ops->shutdown) st->ops->shutdown(st);
    free(st->liveTokens);
    free(st->histBuf);
    free(st->pldIdx.head);
    free(st->pldIdx.prev);
    free(st->sampleCandBuf);
    free(st->vocab.offsets);
    free(st->vocab.blob);
    chat_prefix_free(&st->chatPrefixes);
    memset(st, 0, sizeof(*st));
}

int engine_detect_chat_prefix_len(const EngineState *st, const uint32_t *promptIds,
                                  uint32_t promptLen) {
    if (!st->bpeLoaded) return 0u;
    const ChatPrefixEntry *entry = NULL;
    uint32_t plen = chat_prefix_longest_match(&st->chatPrefixes, promptIds, promptLen, &entry);
    (void)entry;
    if (plen >= 16u && plen < promptLen) return plen;
    for (int e = 0; e < 3; e++) {
        uint32_t elen = st->effortVecLen[e];
        if (elen >= 16u && elen < promptLen &&
            memcmp(promptIds, st->effortVec[e], (size_t)elen * sizeof(uint32_t)) == 0) {
            return elen;
        }
    }
    return 0u;
}

void engine_warmup_gpu(EngineState *st) {
    if (st->ops->reset_state) st->ops->reset_state(st);
    uint32_t wTok = 0u, wOut = 0u;
    uint32_t wSlots[MAX_B];
    for (int i = 0; i < MAX_B; i++) wSlots[i] = (uint32_t)(i + 1);
    int32_t parent[MAX_B] = { -1 };
    uint32_t depth[MAX_B] = { 0 }, ancMask[MAX_B] = { 1 };
    TreeRequest req;
    memset(&req, 0, sizeof(req));
    req.source = TREE_SOURCE_MANUAL;
    req.inBatch = &wTok;
    req.parent = parent;
    req.depth = depth;
    req.ancMask = ancMask;
    req.B = 1u;
    req.activeSlot = 0;
    req.activeMSlot = 0;
    req.workSlots = wSlots;
    req.doLmHead = 1;
    req.useExactLm = use_exact_lm_for_req(&st->cfg, 0);
    TreeResult out;
    memset(&out, 0, sizeof(out));
    if (st->ops->forward_tree(st, &req, &out) == 0) wOut = out.outT[0];
    (void)wOut;
    st->liveLen = 0u;
}

int engine_prefill_prefix(EngineState *st, const uint32_t *tokens, uint32_t len,
                          int *outActiveSlot, int *outActiveMSlot, float *outLastH) {
    if (len == 0u) return 0;
    if (st->ops->reset_state) st->ops->reset_state(st);
    PrefillRequest req;
    memset(&req, 0, sizeof(req));
    req.tokens = tokens;
    req.startPos = 0u;
    req.endPos = len;
    req.matchLen = 0u;
    req.fullLen = len;
    req.activeSlot = 0;
    req.activeMSlot = 0;
    req.doLmHeadAtEnd = 0;
    req.useExactLm = 1;
    PrefillResult out;
    memset(&out, 0, sizeof(out));
    if (st->ops->prefill(st, &req, &out) != 0) return -1;
    if (outActiveSlot) *outActiveSlot = out.activeSlot;
    if (outActiveMSlot) *outActiveMSlot = out.activeMSlot;
    if (outLastH) memcpy(outLastH, out.lastH, HIDDEN * sizeof(float));
    return 0;
}

void engine_prewarm_efforts(EngineState *st) {
    PrefixCache *pc = &st->prefixCache;
    if (!st->bpeLoaded || !pc->slots || pc->maxSlots <= 0) return;
    if (st->cfg.prewarmEffort == PREWARM_OFF) return;
    if (st->cfg.prewarmEffort == PREWARM_LAZY) {
        pc->prewarmedEfforts = 0;
        pc->prewarmedPrefixes = 0;
        fprintf(stderr, "  PrefixCache: lazy mode enabled (on-demand chat-prefix caching | "
                        "slots=%d | fixed=%u | RSS=%.2f GB)\n",
                pc->maxSlots, st->chatPrefixes.count, get_rss_gb());
        fflush(stderr);
        return;
    }
    double t0 = now_ms();
    int baked = 0;
    int limit = pc->maxSlots;
    if (st->chatPrefixes.loaded) {
        for (uint32_t i = 0; i < st->chatPrefixes.count && baked < limit; i++) {
            const ChatPrefixEntry *entry = &st->chatPrefixes.entries[i];
            if (!(entry->flags & CHAT_PREFIX_FLAG_PREWARM)) continue;
            if (entry->len < 16u || entry->len >= st->cfg.maxCtx) continue;
            int activeSlot = 0, activeMSlot = 0;
            float lastH[HIDDEN];
            if (engine_prefill_prefix(st, entry->ids, entry->len, &activeSlot, &activeMSlot,
                                      lastH) != 0) {
                continue;
            }
            prefix_cache_save(st, entry->ids, entry->len, activeSlot, activeMSlot, lastH, 1);
            baked++;
        }
    }
    if (baked == 0) {
        int toBake = 3;
        if (toBake > limit) toBake = limit;
        for (int e = 0; e < toBake; e++) {
            uint32_t len = st->effortVecLen[e];
            if (len < 2u) continue;
            int activeSlot = 0, activeMSlot = 0;
            float lastH[HIDDEN];
            if (engine_prefill_prefix(st, st->effortVec[e], len, &activeSlot, &activeMSlot,
                                      lastH) != 0) {
                continue;
            }
            prefix_cache_save(st, st->effortVec[e], len, activeSlot, activeMSlot, lastH, 1);
            baked++;
        }
    }
    pc->prewarmedEfforts = baked;
    pc->prewarmedPrefixes = baked;
    st->liveLen = 0u;
    fprintf(stderr, "  PrefixCache: prewarmed %d fixed chat prefixes in %.1f ms | slots=%d | "
                    "fixed=%u | RSS=%.2f GB\n",
            baked, now_ms() - t0, pc->maxSlots, st->chatPrefixes.count, get_rss_gb());
    fflush(stderr);
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif
