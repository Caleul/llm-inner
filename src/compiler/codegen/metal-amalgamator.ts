import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import {
  ENGINE_BACKEND_SOURCES,
  ENGINE_CORE_SOURCES,
  ENGINE_HEADERS,
  ENGINE_METAL_HEADERS,
  ENGINE_PORTABLE_HEADERS,
  ENGINE_SOURCES,
} from './amalgamator-engine-parts';
import { ENGINE_PREAMBLE, emitEmbeddedShaders, readPart } from './amalgamator-utils';
import { ModelConfigHeaderEmitter } from './model-config-header.emitter';

export class MetalAmalgamator {
  /** Single-file Metal layout: engine.m (config + shaders + all TUs). */
  static buildEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return [
      ENGINE_PREAMBLE,
      ModelConfigHeaderEmitter.emit(spec, plan),
      emitEmbeddedShaders(templatesDir, spec.deltaNet !== null),
      ...ENGINE_HEADERS.map((f) => readPart(templatesDir, f)),
      ...ENGINE_SOURCES.map((f) => readPart(templatesDir, f)),
    ].join('\n');
  }

  /** Split layout: engine.h, a portable C core, and the Metal backend TU. */
  static buildEngineHeader(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    return [
      '/* Auto-generated llm-inner engine header: model config + common declarations. */',
      ModelConfigHeaderEmitter.emit(spec, plan),
      ...ENGINE_PORTABLE_HEADERS.map((f) => readPart(templatesDir, f)),
    ].join('\n');
  }

  static buildEngineCore(templatesDir: string): string {
    return [
      '/* Auto-generated portable C core (no Metal/Foundation). */',
      '#include "engine.h"',
      ...ENGINE_CORE_SOURCES.map((f) => readPart(templatesDir, f)),
    ].join('\n');
  }

  static buildMetalBackend(templatesDir: string, spec: ModelSpec): string {
    return [
      '/* Auto-generated Metal/Objective-C backend and CLI. */',
      '#include "engine.h"',
      ...ENGINE_METAL_HEADERS.map((f) => readPart(templatesDir, f)),
      emitEmbeddedShaders(templatesDir, spec.deltaNet !== null),
      ...ENGINE_BACKEND_SOURCES.map((f) => readPart(templatesDir, f)),
    ].join('\n');
  }
}
