import { Injectable } from '@nestjs/common';
import { BackendContract } from '../ir/backend.contract';
import { BackendDescriptor } from '../ir/backend.dto';
import { CUDA_EXPERIMENTS, CUDA_SUPPORTED_OPS } from './backend-matrix';

@Injectable()
export class CudaBackend extends BackendContract {
  readonly descriptor: BackendDescriptor = {
    id: 'cuda',
    target: process.env.CUDA_ARCH ?? 'sm_80',
    capabilities: {
      dtypes: ['bf16', 'f16', 'q4_sb512', 'b8_embed', 'q8_lmhead'],
      flashAttention: true,
      deltanet: true,
      mtp: false,
    },
    kernelPlan: [
      'rmsnorm',
      'sb512_gemv',
      'sb512_epilogue_fusion',
      'sb512_tensor_core_mma',
      'flash_attention',
      'deltanet_chunkwise_wy',
      'aot_zero_ulp_constants',
      'swiglu',
      'exact_i8_lmhead',
      'cross_layer_collapse',
      'vertical_sram_megablock',
      'wide_tree_supermatrix',
    ],
    supportedOps: [...CUDA_SUPPORTED_OPS],
    supportedExperiments: [...CUDA_EXPERIMENTS],
    limits: {},
  };
}
