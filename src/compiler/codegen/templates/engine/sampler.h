#ifndef LLM_INNER_ENGINE_SAMPLER_H
#define LLM_INNER_ENGINE_SAMPLER_H

#include "engine_types.h"

uint32_t sample_from_logits(
    const float *logits,
    uint32_t vocab,
    float temperature,
    float topP,
    int topK,
    uint64_t *rngState,
    SampleCand *candBuf
);

#endif /* LLM_INNER_ENGINE_SAMPLER_H */
