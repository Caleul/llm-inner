export const ENGINE_HEADERS = [
  'common/lmw_format.h',
  'engine/bpe_tokenizer.h',
  'engine/chat_prefix.h',
  'engine/draft_api.h',
  'engine/engine_types.h',
  'engine/utils.h',
  'engine/sampler.h',
  'engine/aot_constants.h',
  'engine/metal_runtime.h',
  'engine/prefix_cache.h',
  'engine/layer_ops.h',
  'engine/layer_dispatch.h',
  'engine/mtp_engine.h',
  'engine/profiler.h',
  'engine/forward_pass.h',
  'engine/serve_stdio.h',
] as const;

export const ENGINE_SOURCES = [
  'engine/bpe_tokenizer.m',
  'engine/chat_prefix.c',
  'engine/utils.c',
  'engine/sampler.c',
  'engine/aot_constants.m',
  'engine/metal_runtime.m',
  'engine/layer_ops.m',
  'engine/layer_dispatch.m',
  'engine/mtp_engine.m',
  'engine/profiler.m',
  'engine/forward_pass.m',
  'engine/prefix_cache.m',
  'engine/serve_stdio.m',
  'engine/draft_api.m',
  'engine/main.m',
] as const;

export const REPACK_PARTS = [
  'common/lmw_format.h',
  'repack/superblock512-repack.c',
  'repack/lmhead-exact-i8-repack.c',
  'repack/bundle-weights.c',
] as const;

export function shaderPartsFor(hasDeltaNet: boolean): string[] {
  return [
    'shaders/01_common_math.metal',
    'shaders/02a_quant_sb512_core.metal',
    'shaders/02b_quant_sb512_epilogue.metal',
    'shaders/02c_small_gemv_ab.metal',
    'shaders/02d_experiments_metal.metal',
    ...(hasDeltaNet ? ['shaders/03a_deltanet_ops.metal', 'shaders/03b_deltanet_wy.metal'] : []),
    'shaders/04_attention_flash.metal',
    'shaders/05_lmhead_i8.metal',
  ];
}

export function cudaPartsFor(hasDeltaNet: boolean): string[] {
  return [
    'common/lmw_format.h',
    'cuda/cuda_common.cuh',
    'cuda/cuda_sb512_kernels.cuh',
    ...(hasDeltaNet ? ['cuda/cuda_deltanet_kernels.cuh'] : []),
    'cuda/cuda_attn_kernels.cuh',
    'cuda/experiments/cross_layer_collapse.cuh',
    'cuda/experiments/vertical_sram_megablock.cuh',
    'cuda/experiments/wide_tree_supermatrix.cuh',
    'cuda/cuda_engine_main.cu',
  ];
}
