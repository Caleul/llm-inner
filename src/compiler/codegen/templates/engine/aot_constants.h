#ifndef LLM_INNER_AOT_CONSTANTS_H
#define LLM_INNER_AOT_CONSTANTS_H

#include "engine_types.h"

/* Builds exact 0-ULP AOT constant buffers (~26 KB):
 *   - qNorm * (1 / sqrt(ATTN_HD)) for full-attention layers and MTP head
 *   - expf(aLog) for DeltaNet layers */
int aot_constants_build(EngineContext *ctx);

#endif /* LLM_INNER_AOT_CONSTANTS_H */
