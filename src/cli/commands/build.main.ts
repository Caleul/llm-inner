import 'reflect-metadata';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { ToolchainRegistry } from '@compiler/toolchain/toolchain.registry';
import { NestFactory } from '@nestjs/core';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';

interface BuildCliArgs {
  readonly artifactDir: string;
  readonly backend?: string;
  readonly force: boolean;
}

function parseArgs(argv: readonly string[]): BuildCliArgs {
  let artifactDir = '';
  let backend: string | undefined;
  let force = false;
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i] ?? '';
    if (token === '--force') {
      force = true;
    } else if (token.startsWith('--artifact=')) {
      artifactDir = token.slice('--artifact='.length);
    } else if (token === '--artifact' && argv[i + 1]) {
      artifactDir = argv[i + 1] ?? '';
      i += 1;
    } else if (token.startsWith('--backend=')) {
      backend = token.slice('--backend='.length);
    } else if (token === '--backend' && argv[i + 1]) {
      backend = argv[i + 1] ?? '';
      i += 1;
    } else {
      throw new Error(`Unknown option: ${token}`);
    }
  }
  if (!artifactDir) {
    throw new Error(
      'Usage: bun run app compiler build --artifact <dir> [--backend=metal|cuda] [--force]',
    );
  }
  return { artifactDir, backend, force };
}

async function main(): Promise<void> {
  const { artifactDir, backend, force } = parseArgs(process.argv.slice(2));
  const manifest = ArtifactManifestLoader.load(artifactDir);
  const targetBackend = backend ?? manifest.backend.id;
  if (backend && backend !== manifest.backend.id) {
    throw new Error(
      `Artifact was compiled for backend "${manifest.backend.id}", cannot build for "${backend}" without recompiling (--backend=${backend})`,
    );
  }
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const toolchain = app.get(ToolchainRegistry).resolve(targetBackend);
    const result = await toolchain.buildArtifact(artifactDir, force);
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
