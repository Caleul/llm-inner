import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  BackendEmitterRegistry,
  defaultBackendEmitters,
} from '../backends/backend-emitter.registry';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ArtifactLayout } from '../ir/artifact-manifest.dto';
import { BackendDescriptor } from '../ir/backend.dto';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export interface EngineSourceSet {
  readonly engineSource: string;
  readonly engineHeader: string | null;
  readonly backendSource: string | null;
  readonly engineSources: readonly string[];
}

export interface SourceSpec {
  readonly spec: ModelSpec;
  readonly checkpoint: InspectedCheckpoint;
}

type Registry = BackendEmitterRegistry;

function emitSplit(
  templatesDir: string,
  srcDir: string,
  input: SourceSpec,
  emitterId: string,
  plan: LoweringPlan,
  registry: Registry,
): EngineSourceSet {
  const emitter = registry.resolve(emitterId);
  const engineHeader = join(srcDir, 'engine.h');
  const engineCore = join(srcDir, 'engine.c');
  const backendSource = join(srcDir, emitter.platformFile);
  writeFileSync(engineHeader, emitter.buildEngineHeader(templatesDir, input.spec, plan));
  writeFileSync(engineCore, emitter.buildEngineCore(templatesDir));
  writeFileSync(backendSource, emitter.buildBackend(templatesDir, input.spec));
  return {
    engineSource: backendSource,
    engineHeader,
    backendSource,
    engineSources: [engineCore, backendSource],
  };
}

function emitSingle(
  templatesDir: string,
  srcDir: string,
  input: SourceSpec,
  emitterId: string,
  plan: LoweringPlan,
  registry: Registry,
): EngineSourceSet {
  const emitter = registry.resolve(emitterId);
  const engineSource = join(srcDir, `engine.${emitterId === 'cuda' ? 'cu' : 'm'}`);
  writeFileSync(engineSource, emitter.buildEngineSource(templatesDir, input.spec, plan));
  return { engineSource, engineHeader: null, backendSource: null, engineSources: [engineSource] };
}

export function emitEngineSources(
  templatesDir: string,
  srcDir: string,
  input: SourceSpec,
  backend: BackendDescriptor,
  plan: LoweringPlan,
  layout: ArtifactLayout,
  registry: Registry = defaultBackendEmitters(),
): EngineSourceSet {
  return layout === 'single'
    ? emitSingle(templatesDir, srcDir, input, backend.id, plan, registry)
    : emitSplit(templatesDir, srcDir, input, backend.id, plan, registry);
}
