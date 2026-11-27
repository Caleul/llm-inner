import { defaultBackendEmitters } from '../backends/backend-emitter.registry';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { RepackAmalgamator } from './repack-amalgamator';

/**
 * Backwards-compatible facade over the explicit BackendEmitter registry.
 * F7-T03 removed the Metal/CUDA `if` from this file.
 */
export class ArtifactAmalgamator {
  static buildEngineSource(
    templatesDir: string,
    spec: ModelSpec,
    backendId = 'metal',
    plan?: LoweringPlan,
  ): string {
    return defaultBackendEmitters().resolve(backendId).buildEngineSource(templatesDir, spec, plan);
  }

  static buildEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return defaultBackendEmitters().resolve('metal').buildEngineHeader(templatesDir, spec, plan);
  }

  static buildEngineCore(templatesDir: string): string {
    return defaultBackendEmitters().resolve('metal').buildEngineCore(templatesDir);
  }

  static buildMetalBackend(templatesDir: string, spec: ModelSpec): string {
    return defaultBackendEmitters().resolve('metal').buildBackend(templatesDir, spec);
  }

  static buildCudaEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return defaultBackendEmitters().resolve('cuda').buildEngineSource(templatesDir, spec, plan);
  }

  static buildCudaEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return defaultBackendEmitters().resolve('cuda').buildEngineHeader(templatesDir, spec, plan);
  }

  static buildCudaEngineCore(templatesDir: string): string {
    return defaultBackendEmitters().resolve('cuda').buildEngineCore(templatesDir);
  }

  static buildCudaBackend(templatesDir: string, spec: ModelSpec): string {
    return defaultBackendEmitters().resolve('cuda').buildBackend(templatesDir, spec);
  }

  static buildRepackSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return RepackAmalgamator.buildSource(templatesDir, spec, plan);
  }
}
