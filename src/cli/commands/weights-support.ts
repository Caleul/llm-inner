import { existsSync } from 'node:fs';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { ArtifactManifest } from '@compiler/ir/artifact-manifest.dto';
import { LoweringPlan } from '@compiler/ir/lowering-plan.dto';
import { PassPipelineService } from '@compiler/passes/pass-pipeline.service';
import { RepackToolBuilder } from '@compiler/weights/repack-tool.builder';
import { NestFactory } from '@nestjs/core';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';

export const WEIGHTS_USAGE =
  'Usage: bun run app compiler weights --checkpoint <dir> --artifact <dir> [--layer=0|--all] [--out=file] [--out-dir=dir] [--bundle=file]\n' +
  '       bun run app compiler weights bundle --artifact <dir> --in-dir=<dir> --out=<file>';

export function readOption(argv: readonly string[], name: string): string | undefined {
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

export function resolveRepackBinary(
  manifest: ArtifactManifest,
  plan: LoweringPlan,
): string | Promise<string> {
  const declared = manifest.paths.repackBinary;
  if (declared && existsSync(declared)) {
    return declared;
  }
  return RepackToolBuilder.build({ spec: manifest.spec, plan });
}

export async function runBundle(argv: readonly string[]): Promise<void> {
  const artifactDir = readOption(argv, 'artifact');
  const inDir = readOption(argv, 'in-dir');
  const out = readOption(argv, 'out');
  if (!artifactDir || !inDir || !out) {
    throw new Error(WEIGHTS_USAGE);
  }
  const manifest = ArtifactManifestLoader.load(artifactDir);
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const plan = app.get(PassPipelineService).run(manifest.spec, manifest.backend);
    const repack = await resolveRepackBinary(manifest, plan);
    const code = await Bun.spawn([repack, 'bundle', `--in-dir=${inDir}`, `--out=${out}`], {
      stdio: ['inherit', 'inherit', 'inherit'],
    }).exited;
    if (code !== 0) {
      throw new Error(`Bundle failed (repack exit ${code})`);
    }
    process.stdout.write(`${JSON.stringify({ inDir, out }, null, 2)}\n`);
  } finally {
    await app.close();
  }
}

export function fail(error: unknown): never {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
}
