export const EXPERIMENT_IDS = {
  collapse: 'cross_layer_collapse',
  megablock: 'vertical_sram_megablock',
  wideTree: 'wide_tree_supermatrix',
  horizontalFusion: 'horizontal_fusion',
} as const;

export const METAL_SUPPORTED_OPS = [
  'rmsnorm',
  'sb512_gemv',
  'swiglu',
  'rope',
  'flash_attention',
  'deltanet',
  'exact_i8_lmhead',
  'qpack_lmhead',
  'sampling',
] as const;
export const CUDA_SUPPORTED_OPS = [
  'rmsnorm',
  'sb512_gemv',
  'swiglu',
  'rope',
  'flash_attention',
  'deltanet',
  'exact_i8_lmhead',
] as const;
export const METAL_EXPERIMENTS = ['wide_tree_supermatrix', 'horizontal_fusion'] as const;
export const CUDA_EXPERIMENTS = [
  'cross_layer_collapse',
  'vertical_sram_megablock',
  'wide_tree_supermatrix',
  'horizontal_fusion',
] as const;
