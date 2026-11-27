import { Injectable } from '@nestjs/common';
import { BackendContract } from '../ir/backend.contract';
import { BackendDescriptor } from '../ir/backend.dto';
import { METAL_EXPERIMENTS, METAL_SUPPORTED_OPS } from './backend-matrix';

@Injectable()
export class MetalBackend extends BackendContract {
  readonly descriptor: BackendDescriptor = {
    id: 'metal',
    target: `${process.platform}-${process.arch}`,
    capabilities: {
      dtypes: ['f16', 'q4_sb512', 'b8_embed', 'q8_lmhead'],
      flashAttention: true,
      deltanet: true,
      mtp: true,
    },
    kernelPlan: [
      'rmsnorm',
      'sb512_gemv',
      'sb512_epilogue_fusion',
      'sb512_mma',
      'flash_attention',
      'deltanet',
      'deltanet_chunkwise_wy',
      'aot_zero_ulp_constants',
      'swiglu',
      'exact_i8_lmhead',
      'sampling',
    ],
    supportedOps: [...METAL_SUPPORTED_OPS],
    supportedExperiments: [...METAL_EXPERIMENTS],
    limits: { wideTreeMaxVerifyBatch: 4 },
  };
}
