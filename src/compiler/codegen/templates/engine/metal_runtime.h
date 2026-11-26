#ifndef LLM_INNER_METAL_RUNTIME_H
#define LLM_INNER_METAL_RUNTIME_H

#include "engine_types.h"

/* On failure the context is released and zeroed. */
int engine_init(EngineContext *ctx, const EngineConfig *cfg);
void engine_free(EngineContext *ctx);
void engine_reset_state(EngineContext *ctx);
const LmwEntry *bundle_find_entry(const EngineContext *ctx, const char *name);

#endif /* LLM_INNER_METAL_RUNTIME_H */
