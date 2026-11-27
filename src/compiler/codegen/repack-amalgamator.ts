import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { REPACK_PARTS } from './amalgamator-manifest';
import { readPart } from './amalgamator-utils';
import { ModelConfigHeaderEmitter } from './model-config-header.emitter';

export class RepackAmalgamator {
  static buildSource(templatesDir: string, spec: ModelSpec, plan?: LoweringPlan): string {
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
      'const uint8_t MODEL_LAYER_TYPES[NUM_LAYERS] = MODEL_LAYER_TYPES_INIT;',
      'static double repack_now_ms(void) {',
      '    struct timespec ts;',
      '    clock_gettime(CLOCK_MONOTONIC, &ts);',
      '    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;',
      '}',
      '',
    ].join('\n');
    const body = REPACK_PARTS.map((f) => readPart(templatesDir, f));
    return [preamble, ...body].join('\n');
  }
}
