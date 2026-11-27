#ifndef LLM_INNER_FORWARD_PASS_H
#define LLM_INNER_FORWARD_PASS_H

#include "engine.h"
#include "engine_metal_types.h"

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
