import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import {
  cudaPartsFor,
  ENGINE_HEADERS,
  ENGINE_SOURCES,
  REPACK_PARTS,
  shaderPartsFor,
} from './amalgamator-manifest';
import { ModelConfigHeaderEmitter } from './model-config-header.emitter';

export class ArtifactAmalgamator {
  private static readPart(templatesDir: string, relPath: string): string {
    const body = readFileSync(join(templatesDir, relPath), 'utf8')
      .split('\n')
      .filter((line) => !/^\s*#include\s+"[^"]+"/.test(line))
      .join('\n');
    return `/* === ${relPath} === */\n${body}\n`;
  }

  private static emitEmbeddedShaders(templatesDir: string, hasDeltaNet: boolean): string {
    const combined = shaderPartsFor(hasDeltaNet)
      .map((f) => readFileSync(join(templatesDir, f), 'utf8'))
      .join('\n');
    const lines = combined.split('\n').map((line) => `  ${JSON.stringify(`${line}\n`)}`);
    return [
      '#define EMBEDDED_METAL_SHADERS llm_inner_embedded_metal_shaders',
      'static const char llm_inner_embedded_metal_shaders[] =',
      ...lines,
      ';',
      '',
    ].join('\n');
  }

  static buildEngineSource(
    templatesDir: string,
    spec: ModelSpec,
    backendId = 'metal',
    plan?: LoweringPlan,
  ): string {
    if (backendId === 'cuda') {
      return ArtifactAmalgamator.buildCudaEngineSource(templatesDir, spec, plan);
    }
    const parts = [...ENGINE_HEADERS, ...ENGINE_SOURCES];
    return [
      '/* Auto-generated amalgamated llm-inner Metal engine (model config + shaders + BPE + runtime). */',
      ModelConfigHeaderEmitter.emit(spec, plan),
      ArtifactAmalgamator.emitEmbeddedShaders(templatesDir, spec.deltaNet !== null),
      ...parts.map((f) => ArtifactAmalgamator.readPart(templatesDir, f)),
    ].join('\n');
  }

  static buildCudaEngineSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    const parts = cudaPartsFor(spec.deltaNet !== null);
    return [
      '/* Auto-generated amalgamated llm-inner CUDA engine (model config + Tensor Core kernels + runtime). */',
      ModelConfigHeaderEmitter.emit(spec, plan),
      ...parts.map((f) => ArtifactAmalgamator.readPart(templatesDir, f)),
    ].join('\n');
  }

  static buildRepackSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
    const preamble = [
      '/* Auto-generated amalgamated llm-inner weight repacker & LMW1 bundler. */',
      '#define REPACK_AMALGAMATED 1',
      '#ifdef __APPLE__',
      '#include <dispatch/dispatch.h>',
      '#endif',
      '#include <math.h>',
      '#include <stdint.h>',
      '#include <stdio.h>',
      '#include <stdlib.h>',
      '#include <string.h>',
      '#include <sys/stat.h>',
      '#include <time.h>',
      '',
      ModelConfigHeaderEmitter.emit(spec, plan),
      'static double repack_now_ms(void) {',
      '    struct timespec ts;',
      '    clock_gettime(CLOCK_MONOTONIC, &ts);',
      '    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;',
      '}',
      '',
    ].join('\n');
    const body = REPACK_PARTS.map((f) => ArtifactAmalgamator.readPart(templatesDir, f));
    return [preamble, ...body].join('\n');
  }
}
