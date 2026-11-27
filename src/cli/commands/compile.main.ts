import 'reflect-metadata';
import { join } from 'node:path';
import { exit } from 'node:process';
import { BackendRegistry } from '@compiler/backends/backend.registry';
import { ArtifactCodegenService } from '@compiler/codegen/artifact-codegen.service';
import { CompilerModule } from '@compiler/compiler.module';
import { CheckpointInspectorService } from '@compiler/frontend/checkpoint-inspector.service';
import { ARTIFACT_LAYOUTS, ArtifactLayout } from '@compiler/ir/artifact-manifest.dto';
import { ProfileRegistry } from '@compiler/profiles/profile.registry';
import { ToolchainRegistry } from '@compiler/toolchain/toolchain.registry';
import { NestFactory } from '@nestjs/core';
import { parseCompileExperiments, readCliOption } from './compile-options.parser';
import { applyQuantOverrides } from './quant-options';

function readLayout(argv: readonly string[]): ArtifactLayout {
  const raw = readCliOption(argv, 'layout') ?? 'split';
  if (!(ARTIFACT_LAYOUTS as readonly string[]).includes(raw)) {
    throw new Error(`Invalid --layout="${raw}" (expected ${ARTIFACT_LAYOUTS.join('|')})`);
  }
  return raw as ArtifactLayout;
}

function readDraftLibrary(argv: readonly string[]): boolean {
  const on = argv.includes('--draft-lib');
  const off = argv.includes('--no-draft-lib');
  if (on && off) {
    throw new Error('Use either --draft-lib or --no-draft-lib, not both');
  }
  return on;
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const checkpointDir = readCliOption(argv, 'checkpoint');
  if (!checkpointDir) {
    throw new Error(
      'Usage: bun run app compiler compile --checkpoint <dir> [--out artifacts/<slug>] [--backend=metal|cuda] [--layout=single|split] [--draft-lib|--no-draft-lib] [--tokenizer-json] [--collapse] [--megablock] [--wide-tree] [--kv-live=fp16|int8] [--build] [--force]',
    );
  }
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const backends = app.get(BackendRegistry);
    const backend = backends.resolve(readCliOption(argv, 'backend'));
    const inspector = app.get(CheckpointInspectorService);
    const registry = app.get(ProfileRegistry);
    const codegen = app.get(ArtifactCodegenService);
    const checkpoint = inspector.inspect(checkpointDir);
    const profile = registry.resolve(checkpoint);
    const baseSpec = profile.buildSpec(checkpoint, readCliOption(argv, 'slug'));
    const experiments = parseCompileExperiments(argv);
    const kvLive = readCliOption(argv, 'kv-live');
    if (kvLive !== undefined && kvLive !== 'int8' && kvLive !== 'fp16') {
      throw new Error(`Invalid --kv-live="${kvLive}" (expected int8|fp16)`);
    }
    const withKv =
      kvLive === undefined
        ? baseSpec
        : { ...baseSpec, tuning: { ...baseSpec.tuning, kvLiveInt8: kvLive === 'int8' } };
    const withExperiments = experiments
      ? { ...withKv, tuning: { ...withKv.tuning, experiments } }
      : withKv;
    const spec = applyQuantOverrides(withExperiments, argv);
    const artifactDir = readCliOption(argv, 'out') ?? join('artifacts', spec.slug);
    const layout = readLayout(argv);
    const draftLibrary = readDraftLibrary(argv);
    const manifest = codegen.emit({
      checkpoint,
      profileId: profile.id,
      certified: profile.certified && backend.descriptor.id === 'metal',
      spec,
      artifactDir,
      backend: backend.descriptor,
      layout,
      draftLibrary,
      keepTokenizerJson: argv.includes('--tokenizer-json'),
    });
    const shouldBuild = argv.includes('--build') || argv.includes('--force');
    const built = shouldBuild
      ? await app
          .get(ToolchainRegistry)
          .resolve(manifest.backend.id)
          .buildArtifact(artifactDir, argv.includes('--force'), { draftLibrary })
      : null;
    process.stdout.write(`${JSON.stringify({ manifest, built }, null, 2)}\n`);
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
