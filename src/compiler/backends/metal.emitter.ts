import { ENGINE_SOURCES } from '../codegen/amalgamator-engine-parts';
import { MetalAmalgamator } from '../codegen/metal-amalgamator';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { BackendEmitter } from './backend-emitter.contract';
import { METAL_EXPERIMENTS, METAL_SUPPORTED_OPS } from './backend-matrix';

export class MetalBackendEmitter implements BackendEmitter {
  readonly id = 'metal';
  readonly platformFile = 'engine_metal.m';
  readonly compilerArgs = ['-std=c11', '-xobjective-c', '-fobjc-arc'] as const;
  readonly sourceParts = ENGINE_SOURCES;
  readonly supportedOps = METAL_SUPPORTED_OPS;
  readonly supportedExperiments = METAL_EXPERIMENTS;

  buildEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return MetalAmalgamator.buildEngineSource(templatesDir, spec, plan);
  }
  buildEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return MetalAmalgamator.buildEngineHeader(templatesDir, spec, plan);
  }
  buildEngineCore(templatesDir: string): string {
    return MetalAmalgamator.buildEngineCore(templatesDir);
  }
  buildBackend(templatesDir: string, spec: ModelSpec): string {
    return MetalAmalgamator.buildMetalBackend(templatesDir, spec);
  }
}
