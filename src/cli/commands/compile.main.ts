import 'reflect-metadata';
import { join } from 'node:path';
import { exit } from 'node:process';
import { BackendRegistry } from '@compiler/backends/backend.registry';
import { ArtifactCodegenService } from '@compiler/codegen/artifact-codegen.service';
import { CompilerModule } from '@compiler/compiler.module';
import { CheckpointInspectorService } from '@compiler/frontend/checkpoint-inspector.service';
import { ProfileRegistry } from '@compiler/profiles/profile.registry';
import { ToolchainRegistry } from '@compiler/toolchain/toolchain.registry';
import { NestFactory } from '@nestjs/core';
import { parseCompileExperiments, readCliOption } from './compile-options.parser';

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const checkpointDir = readCliOption(argv, 'checkpoint');
  if (!checkpointDir) {
    throw new Error(
      'Usage: bun run app compiler compile --checkpoint <dir> [--out artifacts/<slug>] [--backend=metal|cuda] [--collapse] [--megablock] [--wide-tree] [--build] [--force]',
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
    const spec = experiments
      ? { ...baseSpec, tuning: { ...baseSpec.tuning, experiments } }
      : baseSpec;
    const artifactDir = readCliOption(argv, 'out') ?? join('artifacts', spec.slug);
    const manifest = codegen.emit({
      checkpoint,
      profileId: profile.id,
      certified: profile.certified && backend.descriptor.id === 'metal',
      spec,
      artifactDir,
      backend: backend.descriptor,
    });
    const shouldBuild = argv.includes('--build') || argv.includes('--force');
    const built = shouldBuild
      ? await app
          .get(ToolchainRegistry)
          .resolve(manifest.backend.id)
          .buildArtifact(artifactDir, argv.includes('--force'))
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
