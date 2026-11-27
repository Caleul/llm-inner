#ifndef LLM_INNER_TRACE_H
#define LLM_INNER_TRACE_H

#include "engine.h"
#include "engine_metal_types.h"

#ifdef __OBJC__
#import <Metal/Metal.h>

void engine_trace_install(EngineContext *ctx);
void engine_trace_reset(EngineContext *ctx);
void engine_trace_snapshot(EngineContext *ctx, EngineTraceDelta *out);

#endif /* __OBJC__ */

#endif /* LLM_INNER_TRACE_H */
