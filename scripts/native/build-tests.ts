/**
 * Native harness builder (F1-T04).
 *
 * Emits an artifact in a temp directory (or reuses --artifact), concatenates the
 * split layout into a temporary engine.m, compiles test/native/engine_tests.m
 * against it, and runs parity + gen/kl-dump/kl self-checks.
 *
 * Usage:
 *   bun run scripts/native/build-tests.ts [options]
 *
 * Options:
 *   --artifact=<dir>       reuse an existing artifact (default: emit temp artifact)
 *   --checkpoint=<dir>     checkpoint for temp emission (default checkpoints/Qwen3.5-0.8B)
 *   --layout=single|split  temp emission layout (default split)
 *   --weights=<file>       weights bundle (default <artifact>/model.weights when present)
 *   --gen=<n>              generated tokens for the KL pass (default 8)
 *   --only=<groups>        parity --only filter
 *   --skip-kl              run only the parity suite
 *   --skip-parity          only build and run KL
 *   --out-bin=<file>       copy the compiled harness to this path
 *   --keep                 keep the temp directory
 */

import 'reflect-metadata';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { exit } from 'node:process';
import { NestFactory } from '@nestjs/core';
import { BackendRegistry } from '../../src/compiler/backends/backend.registry';
import { ArtifactCodegenService } from '../../src/compiler/codegen/artifact-codegen.service';
import { CompilerModule } from '../../src/compiler/compiler.module';
import { CheckpointInspectorService } from '../../src/compiler/frontend/checkpoint-inspector.service';
import { ARTIFACT_LAYOUTS, ArtifactLayout } from '../../src/compiler/ir/artifact-manifest.dto';
import { ProfileRegistry } from '../../src/compiler/profiles/profile.registry';
import { ArtifactManifestLoader } from '../../src/runtime/worker/artifact-manifest.loader';

interface Options {
  readonly artifact?: string;
  readonly checkpoint: string;
  readonly layout: ArtifactLayout;
  readonly weights?: string;
  readonly gen: number;
  readonly only?: string;
  readonly skipKl: boolean;
  readonly skipParity: boolean;
  readonly outBin?: string;
  readonly keep: boolean;
}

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

function parseOptions(argv: readonly string[]): Options {
  const layout = readOption(argv, 'layout') ?? 'split';
  if (!(ARTIFACT_LAYOUTS as readonly string[]).includes(layout)) {
    throw new Error(`Invalid --layout="${layout}"`);
  }
  return {
    artifact: readOption(argv, 'artifact'),
    checkpoint: resolve(readOption(argv, 'checkpoint') ?? 'checkpoints/Qwen3.5-0.8B'),
    layout: layout as ArtifactLayout,
    weights: readOption(argv, 'weights'),
    gen: Number(readOption(argv, 'gen') ?? '8'),
    only: readOption(argv, 'only'),
    skipKl: argv.includes('--skip-kl'),
    skipParity: argv.includes('--skip-parity'),
    outBin: readOption(argv, 'out-bin'),
    keep: argv.includes('--keep'),
  };
}

interface StepResult {
  readonly label: string;
  readonly exitCode: number;
  readonly output: string;
}

async function runStep(label: string, args: readonly string[]): Promise<StepResult> {
  const proc = Bun.spawn([...args], { stdout: 'pipe', stderr: 'pipe' });
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  const output = `${stdout}${stderr}`.trimEnd();
  process.stdout.write(`--- ${label} (exit ${exitCode}) ---\n${output}\n`);
  return { label, exitCode, output };
}

async function emitArtifact(options: Options, outDir: string): Promise<string> {
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const checkpoint = app.get(CheckpointInspectorService).inspect(options.checkpoint);
    const backend = app.get(BackendRegistry).resolve('metal').descriptor;
    const profile = app.get(ProfileRegistry).resolve(checkpoint);
    const spec = profile.buildSpec(checkpoint);
    app.get(ArtifactCodegenService).emit({
      checkpoint,
      profileId: profile.id,
      certified: true,
      spec,
      artifactDir: outDir,
      backend,
      layout: options.layout,
      draftLibrary: false,
    });
    return outDir;
  } finally {
    await app.close();
  }
}

function writeHarnessEngine(includeDir: string, srcDir: string, layout: ArtifactLayout): void {
  const enginePath = join(includeDir, 'engine.m');
  if (layout === 'single') {
    const single = join(srcDir, 'engine.m');
    if (!existsSync(single)) {
      throw new Error(`Missing single-layout engine source: ${single}`);
    }
    writeFileSync(enginePath, `#include ${JSON.stringify(single)}\n`);
    return;
  }
  const parts = ['engine.h', 'engine.c', 'engine_metal.m'].map((name) => join(srcDir, name));
  for (const part of parts) {
    if (!existsSync(part)) {
      throw new Error(`Missing split-layout engine source: ${part}`);
    }
  }
  writeFileSync(
    enginePath,
    [
      '/* Temporary single TU concatenating the split layout for the native harness. */',
      ...parts.map((part) => `#include ${JSON.stringify(part)}`),
      '',
    ].join('\n'),
  );
}

function detectLayout(srcDir: string): ArtifactLayout {
  if (existsSync(join(srcDir, 'engine.m'))) {
    return 'single';
  }
  if (existsSync(join(srcDir, 'engine.c')) && existsSync(join(srcDir, 'engine_metal.m'))) {
    return 'split';
  }
  throw new Error(`Cannot detect engine layout in ${srcDir}`);
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const workDir = mkdtempSync(join(tmpdir(), 'llm-inner-native-'));
  let artifactDir = options.artifact ? resolve(options.artifact) : '';
  try {
    if (!artifactDir) {
      artifactDir = join(workDir, 'artifact');
      await emitArtifact(options, artifactDir);
    }
    const manifest = ArtifactManifestLoader.load(artifactDir);
    const srcDir = manifest.paths.srcDir;
    const layout = manifest.paths.layout ?? detectLayout(srcDir);
    const includeDir = join(workDir, 'include');
    const binDir = join(workDir, 'bin');
    mkdirSync(includeDir, { recursive: true });
    mkdirSync(binDir, { recursive: true });
    writeHarnessEngine(includeDir, srcDir, layout);
    const harnessSrc = resolve('test/native/engine_tests.m');
    const harnessBin = join(binDir, 'engine-tests');
    mkdirSync(binDir, { recursive: true });
    const build = await runStep('compile harness', [
      'clang',
      '-O3',
      '-mcpu=native',
      `-I${includeDir}`,
      harnessSrc,
      '-fobjc-arc',
      '-framework',
      'Metal',
      '-framework',
      'Foundation',
      '-lm',
      '-o',
      harnessBin,
    ]);
    if (build.exitCode !== 0) {
      throw new Error('Harness compilation failed');
    }
    if (options.outBin) {
      const outBin = resolve(options.outBin);
      mkdirSync(dirname(outBin), { recursive: true });
      copyFileSync(harnessBin, outBin);
      process.stdout.write(`harness copied to ${outBin}\n`);
    }
    const weights = options.weights ?? manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
    if (!existsSync(weights)) {
      throw new Error(`Weights not found: ${weights}`);
    }
    const parityArgs = [harnessBin, `--weights=${weights}`, 'parity'];
    if (options.only) {
      parityArgs.push(`--only=${options.only}`);
    }
    if (!options.skipParity) {
      const parity = await runStep('parity', parityArgs);
      if (parity.exitCode !== 0) {
        throw new Error('Parity suite failed');
      }
    }
    if (!options.skipKl) {
      const refSeq = join(workDir, 'ref.seq');
      const cmpSeq = join(workDir, 'cmp.seq');
      const refLogits = join(workDir, 'ref.logits');
      const cmpLogits = join(workDir, 'cmp.logits');
      const gen = await runStep('gen ref', [
        harnessBin,
        `--weights=${weights}`,
        'gen',
        `--out=${refSeq}`,
        `--gen=${options.gen}`,
      ]);
      const genCmp = await runStep('gen cmp', [
        harnessBin,
        `--weights=${weights}`,
        'gen',
        `--out=${cmpSeq}`,
        `--gen=${options.gen}`,
      ]);
      const dumpRef = await runStep('kl-dump ref', [
        harnessBin,
        `--weights=${weights}`,
        'kl-dump',
        `--seq=${refSeq}`,
        `--out=${refLogits}`,
      ]);
      const dumpCmp = await runStep('kl-dump cmp', [
        harnessBin,
        `--weights=${weights}`,
        'kl-dump',
        `--seq=${cmpSeq}`,
        `--out=${cmpLogits}`,
      ]);
      const kl = await runStep('kl', [
        harnessBin,
        'kl',
        `--ref=${refLogits}`,
        `--cmp=${cmpLogits}`,
      ]);
      if ([gen, genCmp, dumpRef, dumpCmp, kl].some((step) => step.exitCode !== 0)) {
        throw new Error('KL pipeline failed');
      }
      const samples = readFileSync(refSeq);
      process.stdout.write(
        `${JSON.stringify(
          {
            artifactDir,
            layout,
            weights,
            parity: 'ok',
            kl: 'ok',
            refSeqBytes: samples.length,
            seqIdentical: readFileSync(cmpSeq).equals(samples),
          },
          null,
          2,
        )}\n`,
      );
    } else {
      process.stdout.write(`${JSON.stringify({ artifactDir, layout, weights, parity: 'ok' })}\n`);
    }
  } finally {
    if (options.keep) {
      process.stdout.write(`kept: ${workDir}\n`);
    } else {
      rmSync(workDir, { recursive: true, force: true });
    }
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
