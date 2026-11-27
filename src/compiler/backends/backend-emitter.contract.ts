import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export interface BackendEmitter {
  readonly id: string;
  /** Backend translation unit name (engine_metal.m / engine_cuda.cu). */
  readonly platformFile: string;
  readonly compilerArgs: readonly string[];
  readonly sourceParts: readonly string[];
  readonly supportedOps: readonly string[];
  readonly supportedExperiments: readonly string[];
  buildEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string;
  buildEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string;
  buildEngineCore(templatesDir: string): string;
  buildBackend(templatesDir: string, spec: ModelSpec): string;
}
