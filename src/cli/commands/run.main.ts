import 'reflect-metadata';
import { existsSync } from 'node:fs';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { BitExactVerifier } from '@compiler/toolchain/bitexact.verifier';
import { NativeArgsMapper } from '@compiler/toolchain/native-args.mapper';
import { RunArgsBuilder } from '@compiler/toolchain/run-args.builder';
import { RunConfigSchema } from '@compiler/toolchain/run-config.dto';
import { ToolchainRegistry } from '@compiler/toolchain/toolchain.registry';
import { NestFactory } from '@nestjs/core';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';

async function main(): Promise<void> {
  const partial = RunArgsBuilder.parsePartial(process.argv.slice(2));
  if (!partial.artifactDir) {
    throw new Error('Usage: bun run app compiler run --artifact <dir> [options]');
  }
  const manifest = ArtifactManifestLoader.load(partial.artifactDir);
  const config = RunConfigSchema.parse({
    ...manifest.tuning,
    ...partial,
    artifactDir: partial.artifactDir,
    options: { ...manifest.tuning.options, ...(partial.options ?? {}) },
  });
  if (config.verifyBaselinePath && !config.outPath) {
    throw new Error('--verify-baseline requires --out=<report.json>');
  }
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const toolchain = app.get(ToolchainRegistry).resolve(manifest.backend.id);
    const binaryPath = manifest.paths.engineBinary;
    if (config.rebuild || !existsSync(binaryPath)) {
      await toolchain.buildArtifact(config.artifactDir, config.rebuild);
    }
    const code = await toolchain.executeBinary(
      binaryPath,
      NativeArgsMapper.toEngineArgs(config, manifest),
    );
    if (code !== 0) {
      throw new Error(`Engine exited with code ${code}`);
    }
    if (config.verifyBaselinePath && config.outPath) {
      const baseline = ArtifactManifestLoader.loadBenchmarkReport(config.verifyBaselinePath);
      const candidate = ArtifactManifestLoader.loadBenchmarkReport(config.outPath);
      const result = BitExactVerifier.verify(baseline, candidate);
      process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
      if (!result.exact) {
        exit(2);
      }
    }
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
