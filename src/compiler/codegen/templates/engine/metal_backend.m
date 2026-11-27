#include "engine.h"
#include "engine_metal_types.h"
#include "forward_pass.h"
#include "metal_prefix.h"
#include "metal_runtime.h"
#include "profiler.h"
#include "serve_stdio.h"
#include "trace.h"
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
