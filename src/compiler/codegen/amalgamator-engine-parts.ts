/* Header/source part lists for the Metal artifact amalgamation. */

/* Portable headers safe for the C11 core TU. */
export const ENGINE_PORTABLE_HEADERS = [
  'common/lmw_format.h',
  'engine/chat_prefix.h',
  'engine/engine_abi.h',
  'engine/sampler.h',
  'engine/utils.h',
] as const;

/* Declarations that reference EngineContext/Metal types; backend TU only. */
export const ENGINE_METAL_HEADERS = [
  'engine/bpe_tokenizer.h',
  'engine/draft_api.h',
  'engine/engine_metal_types.h',
  'engine/qpack_format.h',
  'engine/trace.h',
  'engine/aot_constants.h',
  'engine/metal_runtime.h',
  'engine/metal_prefix.h',
  'engine/layer_ops.h',
  'engine/layer_dispatch.h',
  'engine/mtp_engine.h',
  'engine/profiler.h',
  'engine/forward_pass.h',
  'engine/serve_stdio.h',
] as const;

export const ENGINE_HEADERS = [...ENGINE_PORTABLE_HEADERS, ...ENGINE_METAL_HEADERS] as const;

/* Portable C core: no Metal, Foundation, or EngineContext access. */
export const ENGINE_CORE_SOURCES = [
  'engine/chat_prefix.c',
  'engine/utils.c',
  'engine/sampler.c',
  'engine/core/weights_asset.c',
  'engine/core/args.c',
  'engine/core/prefix_policy.c',
  'engine/core/runtime.c',
  'engine/core/engine_generate.c',
  'engine/core/main.c',
] as const;

/* Metal/Foundation translation unit. */
export const ENGINE_BACKEND_SOURCES = [
  'engine/bpe_tokenizer.m',
  'engine/trace.m',
  'engine/aot_constants.m',
  'engine/metal_runtime.m',
  'engine/layer_ops.m',
  'engine/layer_dispatch.m',
  'engine/mtp_engine.m',
  'engine/profiler.m',
  'engine/forward_pass.m',
  'engine/metal_prefix.m',
  'engine/serve_stdio.m',
  'engine/draft_api.m',
  'engine/metal_backend.m',
] as const;

/* Single-file order: portable headers/types, core, then backend. */
export const ENGINE_SOURCES = [...ENGINE_CORE_SOURCES, ...ENGINE_BACKEND_SOURCES] as const;
