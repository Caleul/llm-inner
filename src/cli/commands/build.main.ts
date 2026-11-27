import 'reflect-metadata';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { ToolchainRegistry } from '@compiler/toolchain/toolchain.registry';
import { NestFactory } from '@nestjs/core';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';

interface BuildCliArgs {
  readonly artifactDir: string;
  readonly backend?: string;
  readonly force: boolean;
  readonly draftLibrary?: boolean;
}

function parseArgs(argv: readonly string[]): BuildCliArgs {
  let artifactDir = '';
  let backend: string | undefined;
  let force = false;
  let draftLibrary: boolean | undefined;
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i] ?? '';
    if (token === '--force') {
      force = true;
    } else if (token === '--draft-lib') {
      draftLibrary = true;
    } else if (token === '--no-draft-lib') {
      draftLibrary = false;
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
      'Usage: bun run app compiler build --artifact <dir> [--backend=metal|cuda] [--draft-lib|--no-draft-lib] [--force]',
    );
  }
  return { artifactDir, backend, force, draftLibrary };
}

function updateDraftDeclaration(artifactDir: string, enabled: boolean): void {
  const manifestPath = join(artifactDir, 'manifest.json');
  const raw = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
    paths: Record<string, unknown>;
  };
  if (enabled) {
    raw.paths.draftLibrary = join('bin', 'libllm_draft.dylib');
  } else {
    raw.paths.draftLibrary = undefined;
    delete raw.paths.draftLibrary;
  }
  writeFileSync(manifestPath, `${JSON.stringify(raw, null, 2)}\n`);
}

async function main(): Promise<void> {
  const { artifactDir, backend, force, draftLibrary } = parseArgs(process.argv.slice(2));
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
    const result = await toolchain.buildArtifact(artifactDir, force, { draftLibrary });
    if (draftLibrary !== undefined) {
      updateDraftDeclaration(artifactDir, draftLibrary);
    }
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
