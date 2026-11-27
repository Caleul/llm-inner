/*
 * Deterministic BackendOps stub for the portable core contract tests.
 * Never linked into a shipped artifact.
 */
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STUB_PREFIX_SLOTS 16

typedef struct {
    uint64_t step;
    float lastH[STUB_PREFIX_SLOTS][HIDDEN];
    float *logits;
} StubBackend;

static uint32_t stub_hash(uint32_t a, uint32_t b, uint64_t step) {
    uint64_t x = ((uint64_t)a << 32) | b;
    x ^= step * 0x9e3779b97f4a7c15ULL;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (uint32_t)(x % (uint64_t)VOCAB);
}

static float stub_unit(uint32_t seed) {
    uint32_t x = seed * 1664525u + 1013904223u;
    return (float)(x & 0xFFFFu) / 65535.0f;
}

static void stub_fill_logits(StubBackend *b, uint32_t best, uint32_t node) {
    for (uint32_t i = 0; i < VOCAB; i++) {
        b->logits[(size_t)node * VOCAB + i] = stub_unit(i + node * 131u) - 2.0f;
    }
    b->logits[(size_t)node * VOCAB + (best % VOCAB)] = 10.0f;
}

static int stub_init(EngineState *st, const EngineConfig *cfg) {
    (void)cfg;
    StubBackend *b = (StubBackend *)calloc(1, sizeof(StubBackend));
    if (!b) return -1;
    b->logits = (float *)malloc((size_t)MAX_B * VOCAB * sizeof(float));
    if (!b->logits) {
        free(b);
        return -1;
    }
    st->backend = b;
    return 0;
}

static int stub_noop(EngineState *st) {
    (void)st;
    return 0;
}

static int stub_tokenize(EngineState *st, const TokenizeRequest *req, uint32_t *ids, uint32_t cap,
                         uint32_t *outLen) {
    (void)st;
    if (!req || !req->prompt) return -1;
    uint32_t n = 0;
    const char *p = req->prompt;
    while (*p && n < cap) {
        while (*p == ' ') p++;
        if (!*p) break;
        uint32_t h = 2166136261u;
        while (*p && *p != ' ') {
            h ^= (uint8_t)*p++;
            h *= 16777619u;
        }
        ids[n++] = h % VOCAB;
    }
    *outLen = n;
    return 0;
}

static int stub_prefill(EngineState *st, const PrefillRequest *req, PrefillResult *out) {
    StubBackend *b = (StubBackend *)st->backend;
    memset(out, 0, sizeof(*out));
    out->activeSlot = 0;
    out->activeMSlot = 0;
    out->hasPred = req->doLmHeadAtEnd;
    uint32_t h = 2166136261u;
    for (uint32_t i = req->startPos; i < req->endPos; i++) {
        h ^= req->tokens[i];
        h *= 16777619u;
    }
    out->predTok = stub_hash(h, req->endPos, b->step++);
    for (uint32_t i = 0; i < HIDDEN; i++) out->lastH[i] = stub_unit(h + i);
    stub_fill_logits(b, out->predTok, 0);
    if (req->useExactLm && req->doLmHeadAtEnd) {
        out->logitsValid = 1;
        out->logits = b->logits;
    }
    return 0;
}

static int stub_forward(EngineState *st, const TreeRequest *req, TreeResult *out) {
    StubBackend *b = (StubBackend *)st->backend;
    memset(out, 0, sizeof(*out));
    uint32_t B = req->B;
    uint32_t inBatch[MAX_B];
    int32_t parent[MAX_B];
    uint32_t depth[MAX_B], ancMask[MAX_B];
    for (int i = 0; i < MAX_B; i++) {
        inBatch[i] = 0;
        parent[i] = -1;
        depth[i] = 0;
        ancMask[i] = 1u;
    }
    if (req->source == TREE_SOURCE_MTP_LINEAR) {
        B = 1u + req->mtpDepth;
        if (req->mtpDepth == 0u || B > MAX_B) return -1;
        inBatch[0] = req->curTok;
        for (uint32_t k = 0; k < req->mtpDepth; k++) {
            inBatch[1 + k] = stub_hash(req->curTok, req->curPos + k, b->step++);
            parent[1 + k] = (int32_t)k;
            depth[1 + k] = 1u + k;
            ancMask[1 + k] = (1u << (2u + k)) - 1u;
        }
    } else {
        if (!req->inBatch || !req->parent || !req->depth || !req->ancMask) return -1;
        if (B == 0u || B > MAX_B) return -1;
        memcpy(inBatch, req->inBatch, (size_t)B * sizeof(uint32_t));
        memcpy(parent, req->parent, (size_t)B * sizeof(int32_t));
        memcpy(depth, req->depth, (size_t)B * sizeof(uint32_t));
        memcpy(ancMask, req->ancMask, (size_t)B * sizeof(uint32_t));
    }
    out->B = B;
    for (uint32_t i = 0; i < B; i++) {
        out->inBatch[i] = inBatch[i];
        out->parent[i] = parent[i];
        out->depth[i] = depth[i];
        out->ancMask[i] = ancMask[i];
    }
    for (uint32_t i = 0; i < B; i++) {
        out->outT[i] = stub_hash(inBatch[i], req->curPos + i, b->step++);
        stub_fill_logits(b, out->outT[i], i);
    }
    for (int s = 0; s < STUB_PREFIX_SLOTS; s++) b->lastH[s][0] = (float)req->curPos;
    out->hidden = b->lastH[0];
    if (req->doLmHead && req->useExactLm) {
        out->logitsValid = 1;
        out->logits = b->logits;
    }
    return 0;
}

static int stub_mtp_draft(EngineState *st, const MtpDraftRequest *req, MtpDraftResult *out) {
    StubBackend *b = (StubBackend *)st->backend;
    memset(out, 0, sizeof(*out));
    uint32_t n = req->depth;
    if (n > MAX_B - 1u) n = MAX_B - 1u;
    for (uint32_t k = 0; k < n; k++) {
        out->tokens[k] = stub_hash(req->curTok, req->curPos + k, b->step++);
        out->top2[k % 3].val1 = 0.9f - 0.1f * (float)k;
        out->top2[k % 3].val2 = 0.1f * (float)k;
    }
    out->count = n;
    out->hasTop2 = 1;
    return 0;
}

static int stub_commit(EngineState *st, const CommitRequest *req) {
    (void)st;
    (void)req;
    return 0;
}

static int stub_warmup(EngineState *st, const MtpWarmupRequest *req) {
    (void)st;
    (void)req;
    return 0;
}

static int stub_catchup(EngineState *st, const MtpCatchupRequest *req) {
    (void)st;
    (void)req;
    return 0;
}

static int stub_save_prefix(EngineState *st, int slot, uint32_t len, int activeSlot,
                            int activeMSlot, const float *lastH, int pinned) {
    (void)len;
    (void)activeSlot;
    (void)activeMSlot;
    (void)pinned;
    StubBackend *b = (StubBackend *)st->backend;
    if (slot < 0 || slot >= STUB_PREFIX_SLOTS || !lastH) return -1;
    memcpy(b->lastH[slot], lastH, HIDDEN * sizeof(float));
    return 0;
}

static int stub_restore_prefix(EngineState *st, int slot, float *outLastH) {
    StubBackend *b = (StubBackend *)st->backend;
    if (slot < 0 || slot >= STUB_PREFIX_SLOTS) return -1;
    if (outLastH) memcpy(outLastH, b->lastH[slot], HIDDEN * sizeof(float));
    return 0;
}

static void stub_release_prefix(EngineState *st, int slot) {
    (void)st;
    (void)slot;
}

static size_t stub_prefix_bytes(EngineState *st) {
    (void)st;
    return 0u;
}

static int stub_reset(EngineState *st) {
    StubBackend *b = (StubBackend *)st->backend;
    memset(b->lastH, 0, sizeof(b->lastH));
    return 0;
}

static int stub_profile(EngineState *st) {
    (void)st;
    printf("  stub profile: B=1 deterministic\n");
    return 0;
}

static int stub_trace_reset(EngineState *st) {
    (void)st;
    return 0;
}

static void stub_shutdown(EngineState *st) {
    if (!st || !st->backend) return;
    StubBackend *b = (StubBackend *)st->backend;
    free(b->logits);
    free(b);
    st->backend = NULL;
}

const BackendOps *llm_backend_ops(void) {
    static const BackendOps ops = {
        .init = stub_init,
        .load_weights = stub_noop,
        .alloc = stub_noop,
        .tokenize = stub_tokenize,
        .prefill = stub_prefill,
        .forward_tree = stub_forward,
        .mtp_draft = stub_mtp_draft,
        .commit_delta = stub_commit,
        .warmup_mtp = stub_warmup,
        .mtp_catchup = stub_catchup,
        .save_prefix = stub_save_prefix,
        .restore_prefix = stub_restore_prefix,
        .release_prefix = stub_release_prefix,
        .prefix_bytes = stub_prefix_bytes,
        .reset_state = stub_reset,
        .profile = stub_profile,
        .serve_stdio = NULL,
        .draft_prefill = NULL,
        .draft_propose = NULL,
        .draft_feed = NULL,
        .draft_commit = NULL,
        .trace_reset = stub_trace_reset,
        .shutdown = stub_shutdown,
        .supports_mtp = 1,
        .supports_draft = 0,
        .supports_prefix_cache = 1,
        .supports_sampling = 1,
        .supports_serve = 0,
        .supports_tokenizer = 1,
    };
    return &ops;
}
