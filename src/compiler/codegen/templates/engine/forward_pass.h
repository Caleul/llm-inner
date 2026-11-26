#ifndef LLM_INNER_FORWARD_PASS_H
#define LLM_INNER_FORWARD_PASS_H

#include "engine_types.h"

void engine_warmup_gpu(EngineContext *ctx);
void engine_run_profile(EngineContext *ctx);
void engine_prefill_prefix(
    EngineContext *ctx,
    const uint32_t *tokens,
    uint32_t len,
    int *outActiveSlot,
    int *outActiveMSlot,
    float *outLastH
);
GenerateResult engine_generate(EngineContext *ctx, const GenerateRequest *req);

#endif /* LLM_INNER_FORWARD_PASS_H */
