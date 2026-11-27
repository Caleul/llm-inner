import { cudaPartsFor } from '../codegen/amalgamator-manifest';
import { CudaAmalgamator } from '../codegen/cuda-amalgamator';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { BackendEmitter } from './backend-emitter.contract';
import { CUDA_EXPERIMENTS, CUDA_SUPPORTED_OPS } from './backend-matrix';

export class CudaBackendEmitter implements BackendEmitter {
  readonly id = 'cuda';
  readonly platformFile = 'engine_cuda.cu';
  readonly compilerArgs = ['-std=c++17', '--expt-relaxed-constexpr', '-arch=sm_80'] as const;
  readonly sourceParts = cudaPartsFor(true);
  readonly supportedOps = CUDA_SUPPORTED_OPS;
  readonly supportedExperiments = CUDA_EXPERIMENTS;

  buildEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return CudaAmalgamator.buildEngineSource(templatesDir, spec, plan);
  }
  buildEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return CudaAmalgamator.buildEngineHeader(templatesDir, spec, plan);
  }
  buildEngineCore(templatesDir: string): string {
    return CudaAmalgamator.buildEngineCore(templatesDir);
  }
  buildBackend(templatesDir: string, spec: ModelSpec): string {
    return CudaAmalgamator.buildBackend(templatesDir, spec);
  }
}
