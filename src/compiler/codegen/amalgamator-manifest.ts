/*
 * Amalgamation manifest.
 *
 * F1 splits the Metal artifact into three translation units:
 *   - engine.h        portable model config + common C declarations
 *   - engine.c        portable C core (tokenizer/chat/sampler/utils)
 *   - engine_metal.m  Metal/Foundation runtime and CLI
 *
 * Header/source order lives in amalgamator-engine-parts.ts; ENGINE_HEADERS and
 * ENGINE_SOURCES keep the original single-file order for the single layout.
 */

export * from './amalgamator-engine-parts';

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
    'shaders/02a2_quant_sb512_experiments.metal',
    'shaders/02b_quant_sb512_epilogue.metal',
    'shaders/02b2_quant_sb512_wide_epilogue.metal',
    'shaders/02c_small_gemv_ab.metal',
    'shaders/02d_experiments_metal.metal',
    ...(hasDeltaNet ? ['shaders/03a_deltanet_ops.metal', 'shaders/03b_deltanet_wy.metal'] : []),
    'shaders/04_attention_flash.metal',
    'shaders/05_lmhead_i8.metal',
    'shaders/06_qpack.metal',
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
  ];
}
