import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { ENGINE_CORE_SOURCES, ENGINE_PORTABLE_HEADERS } from './amalgamator-engine-parts';
import { cudaPartsFor } from './amalgamator-manifest';
import { ENGINE_PREAMBLE, readPart } from './amalgamator-utils';
import { ModelConfigHeaderEmitter } from './model-config-header.emitter';

export class CudaAmalgamator {
  static buildEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    const parts = cudaPartsFor(spec.deltaNet !== null);
    return [
      ENGINE_PREAMBLE,
      ModelConfigHeaderEmitter.emit(spec, plan),
      ...ENGINE_PORTABLE_HEADERS.map((f) => readPart(templatesDir, f)),
      ...ENGINE_CORE_SOURCES.map((f) => readPart(templatesDir, f)),
      ...parts.map((f) => readPart(templatesDir, f)),
      readPart(templatesDir, 'cuda/cuda_engine_backend.cu'),
    ].join('\n');
  }

  static buildEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return [
      '/* Auto-generated llm-inner CUDA engine header: model config + portable ABI. */',
      ModelConfigHeaderEmitter.emit(spec, plan),
      ...ENGINE_PORTABLE_HEADERS.map((f) => readPart(templatesDir, f)),
    ].join('\n');
  }

  static buildEngineCore(templatesDir: string): string {
    return [
      '/* Auto-generated portable C core (no CUDA headers). */',
      '#include "engine.h"',
      ...ENGINE_CORE_SOURCES.map((f) => readPart(templatesDir, f)),
    ].join('\n');
  }

  static buildBackend(templatesDir: string, spec: ModelSpec): string {
    const parts = cudaPartsFor(spec.deltaNet !== null).filter(
      (part) => part !== 'common/lmw_format.h',
    );
    return [
      '/* Auto-generated CUDA backend (Tensor Core kernels + BackendOps). */',
      '#include "engine.h"',
      ...parts.map((f) => readPart(templatesDir, f)),
      readPart(templatesDir, 'cuda/cuda_engine_backend.cu'),
    ].join('\n');
  }
}
