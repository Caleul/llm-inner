/**
 * Artifact layout validator (F1-T06).
 *
 * Emits temp artifacts in both layouts (single and split), builds them, and
 * asserts the exact shipped file set. Any legacy/forbidden file fails.
 *
 * Usage:
 *   bun run scripts/artifact/validate-layout.ts [options]
 *
 * Options:
 *   --checkpoint=<dir>   checkpoint used for temp emission (default checkpoints/Qwen3.5-0.8B)
 *   --check=<dir>        validate an existing artifact instead of emitting
 *   --draft-lib          expect/ship bin/libllm_draft.dylib in temp artifacts
 *   --keep               keep temp artifacts
 *   --self-test          assert that a forbidden file makes validation fail
 */

import 'reflect-metadata';
import { existsSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, relative, resolve } from 'node:path';
import { exit } from 'node:process';
import { NestFactory } from '@nestjs/core';
import { BackendRegistry } from '../../src/compiler/backends/backend.registry';
import { ArtifactCodegenService } from '../../src/compiler/codegen/artifact-codegen.service';
import { CompilerModule } from '../../src/compiler/compiler.module';
import { CheckpointInspectorService } from '../../src/compiler/frontend/checkpoint-inspector.service';
import { ARTIFACT_LAYOUTS, ArtifactLayout } from '../../src/compiler/ir/artifact-manifest.dto';
import { ProfileRegistry } from '../../src/compiler/profiles/profile.registry';
import { ToolchainRegistry } from '../../src/compiler/toolchain/toolchain.registry';
import { ArtifactManifestLoader } from '../../src/runtime/worker/artifact-manifest.loader';

const FORBIDDEN: readonly string[] = [
  'plan.json',
  'chat_prefixes.bin',
  'tokenizer/spec.json',
  'src/repack.c',
  'src/engine_tests.m',
  'src/engine.compat',
  'bin/engine-tests',
  'bin/repack',
  'bin/engine.compat',
  'bin/superblock512-repack',
  'bin/lmhead-exact-i8-repack',
];
const FORBIDDEN_PREFIXES = ['chat/'];

function readOption(argv: readonly string[], name: string): string | undefined {
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i] ?? '';
    if (token.startsWith(`--${name}=`)) {
      return token.slice(name.length + 3);
    }
    if (token === `--${name}`) {
      return argv[i + 1];
    }
  }
  return undefined;
}

function listFiles(rootDir: string): string[] {
  const out: string[] = [];
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile()) {
        out.push(relative(rootDir, full).split('\\').join('/'));
      }
    }
  };
  walk(rootDir);
  return out.sort();
}

interface Validation {
  readonly files: readonly string[];
  readonly layout: ArtifactLayout;
  readonly sourceCount: number;
  readonly draftLibrary: boolean;
}

export function validateArtifact(artifactDir: string): Validation {
  const rootDir = resolve(artifactDir);
  const manifest = ArtifactManifestLoader.load(rootDir);
  const files = listFiles(rootDir);
  const layout =
    manifest.paths.layout ?? (existsSync(join(rootDir, 'src/engine.m')) ? 'single' : 'split');
  const forbidden = files.filter(
    (file) =>
      FORBIDDEN.includes(file) || FORBIDDEN_PREFIXES.some((prefix) => file.startsWith(prefix)),
  );
  if (forbidden.length > 0) {
    throw new Error(`Forbidden artifact files: ${forbidden.join(', ')}`);
  }
  const srcPrefix = 'src/';
  const sourceFiles = files.filter(
    (file) => file.startsWith(srcPrefix) && /\.(m|c|h|cu)$/.test(file),
  );
  const otherSrc = files.filter(
    (file) => file.startsWith(srcPrefix) && !sourceFiles.includes(file),
  );
  if (otherSrc.length > 0) {
    throw new Error(`Unexpected source files: ${otherSrc.join(', ')}`);
  }
  if (layout === 'single') {
    if (sourceFiles.length !== 1) {
      throw new Error(`single layout must have exactly 1 source, got ${sourceFiles.join(', ')}`);
    }
  } else {
    if (sourceFiles.length !== 3) {
      throw new Error(`split layout must have exactly 3 sources, got ${sourceFiles.join(', ')}`);
    }
    for (const required of ['src/engine.h', 'src/engine.c']) {
      if (!sourceFiles.includes(required)) {
        throw new Error(`split layout missing ${required}`);
      }
    }
    if (
      !sourceFiles.includes('src/engine_metal.m') &&
      !sourceFiles.includes('src/engine_cuda.cu')
    ) {
      throw new Error('split layout missing engine_metal.m/engine_cuda.cu');
    }
  }
  const expected = [
    'manifest.json',
    ...(existsSync(join(rootDir, 'model.weights')) ? ['model.weights'] : []),
    ...(existsSync(join(rootDir, 'tokenizer/tokenizer.json')) ? ['tokenizer/tokenizer.json'] : []),
    ...(existsSync(join(rootDir, 'tokenizer/bpe_encoder.bin'))
      ? ['tokenizer/bpe_encoder.bin']
      : []),
    ...sourceFiles,
    'bin/engine',
    ...(existsSync(join(rootDir, 'bin/libllm_draft.dylib')) ? ['bin/libllm_draft.dylib'] : []),
  ].sort();
  const missing = expected.filter((file) => !files.includes(file));
  const extra = files.filter((file) => !expected.includes(file));
  if (missing.length > 0 || extra.length > 0) {
    throw new Error(
      `Artifact tree mismatch (layout=${layout}): missing=[${missing.join(', ')}] extra=[${extra.join(', ')}]`,
    );
  }
  for (const key of [
    'engineBinary',
    'engineSource',
    'engineHeader',
    'backendSource',
    'tokenizer',
  ] as const) {
    if (key === 'tokenizer') {
      const tokenizerPath = manifest.tokenizer.path;
      if (!existsSync(tokenizerPath) && !manifest.tokenizer.entry) {
        throw new Error(`manifest tokenizer path does not exist: ${tokenizerPath}`);
      }
      if (
        manifest.tokenizer.entry &&
        manifest.paths.weightsBundle &&
        !existsSync(manifest.paths.weightsBundle)
      ) {
        throw new Error('manifest tokenizer.entry weights bundle does not exist');
      }
      continue;
    }
    const value = manifest.paths[key];
    if (value && !existsSync(value)) {
      throw new Error(`manifest paths.${key} does not exist: ${value}`);
    }
  }
  for (const source of manifest.paths.engineSources ?? []) {
    if (!existsSync(source)) {
      throw new Error(`manifest paths.engineSources entry does not exist: ${source}`);
    }
  }
  if (manifest.paths.weightsBundle && !existsSync(manifest.paths.weightsBundle)) {
    throw new Error(`manifest weightsBundle does not exist: ${manifest.paths.weightsBundle}`);
  }
  return {
    files,
    layout,
    sourceCount: sourceFiles.length,
    draftLibrary: existsSync(join(rootDir, 'bin/libllm_draft.dylib')),
  };
}

async function emitAndBuild(
  checkpointDir: string,
  layout: ArtifactLayout,
  outDir: string,
  draftLibrary: boolean,
): Promise<void> {
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const checkpoint = app.get(CheckpointInspectorService).inspect(checkpointDir);
    const backend = app.get(BackendRegistry).resolve('metal').descriptor;
    const profile = app.get(ProfileRegistry).resolve(checkpoint);
    const spec = profile.buildSpec(checkpoint);
    const manifest = app.get(ArtifactCodegenService).emit({
      checkpoint,
      profileId: profile.id,
      certified: true,
      spec,
      artifactDir: outDir,
      backend,
      layout,
      draftLibrary,
    });
    await app
      .get(ToolchainRegistry)
      .resolve(manifest.backend.id)
      .buildArtifact(outDir, true, { draftLibrary });
  } finally {
    await app.close();
  }
}

function selfTest(artifactDir: string): void {
  writeFileSync(join(artifactDir, 'plan.json'), '{}\n');
  try {
    validateArtifact(artifactDir);
  } catch (error) {
    process.stdout.write(
      `self-test: forbidden file rejected (${error instanceof Error ? error.message : String(error)})\n`,
    );
    return;
  }
  throw new Error('self-test: validator accepted an artifact with plan.json');
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const baseDir = mkdtempSync(join(tmpdir(), 'llm-inner-layout-'));
  const keep = argv.includes('--keep');
  const draftLibrary = argv.includes('--draft-lib');
  try {
    const checkpointDir = resolve(readOption(argv, 'checkpoint') ?? 'checkpoints/Qwen3.5-0.8B');
    if (argv.includes('--self-test')) {
      const outDir = join(baseDir, 'self-test');
      await emitAndBuild(checkpointDir, 'single', outDir, false);
      selfTest(outDir);
      return;
    }
    const check = readOption(argv, 'check');
    if (check) {
      const result = validateArtifact(check);
      process.stdout.write(
        `${JSON.stringify({ ok: true, artifactDir: resolve(check), ...result }, null, 2)}\n`,
      );
      return;
    }
    const results: unknown[] = [];
    for (const layout of ARTIFACT_LAYOUTS) {
      const outDir = join(baseDir, layout);
      await emitAndBuild(checkpointDir, layout, outDir, draftLibrary);
      const result = validateArtifact(outDir);
      results.push({ ok: true, artifactDir: outDir, ...result });
    }
    process.stdout.write(`${JSON.stringify({ drafts: draftLibrary, results }, null, 2)}\n`);
  } finally {
    if (keep) {
      process.stdout.write(`kept: ${baseDir}\n`);
    } else {
      rmSync(baseDir, { recursive: true, force: true });
    }
  }
}

main().catch((error: unknown) => {
  process.stderr.write(
    `layout validation failed: ${error instanceof Error ? error.message : String(error)}\n`,
  );
  exit(1);
});
