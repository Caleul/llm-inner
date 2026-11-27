#ifndef LLM_INNER_METAL_PREFIX_H
#define LLM_INNER_METAL_PREFIX_H

#include "engine.h"

int metal_prefix_save(EngineState *st, int slot, uint32_t len, int activeSlot, int activeMSlot,
                      const float *lastH, int pinned);
int metal_prefix_restore(EngineState *st, int slot, float *outLastH);
void metal_prefix_release(EngineState *st, int slot);
size_t metal_prefix_bytes(EngineState *st);

#endif /* LLM_INNER_METAL_PREFIX_H */
