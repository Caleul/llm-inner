import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { shaderPartsFor } from './amalgamator-manifest';

export const ENGINE_PREAMBLE =
  '/* Auto-generated amalgamated llm-inner Metal engine (model config + shaders + BPE + runtime). */';

export function readPart(templatesDir: string, relPath: string): string {
  const body = readFileSync(join(templatesDir, relPath), 'utf8')
    .split('\n')
    .filter((line) => !/^\s*#include\s+"[^"]+"/.test(line))
    .join('\n');
  return `/* === ${relPath} === */\n${body}\n`;
}

export function emitEmbeddedShaders(templatesDir: string, hasDeltaNet: boolean): string {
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
