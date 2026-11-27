#ifndef LLM_INNER_METAL_RUNTIME_H
#define LLM_INNER_METAL_RUNTIME_H

#include "engine.h"
#include "engine_metal_types.h"

int metal_context_init(EngineState *st, const EngineConfig *cfg);
int metal_load_weights(EngineState *st);
int metal_alloc(EngineState *st);
void metal_context_free(EngineState *st);
int metal_reset_state(EngineState *st);
const LmwEntry *bundle_find_entry(const EngineContext *ctx, const char *name);

#endif /* LLM_INNER_METAL_RUNTIME_H */
