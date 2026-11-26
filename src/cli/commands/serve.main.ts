import 'reflect-metadata';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { ToolchainRegistry } from '@compiler/toolchain/toolchain.registry';
import { NestFactory } from '@nestjs/core';
import { OpenAiHttpServer } from '@runtime/http/openai-http.server';
import { ServeArgsParser } from '@runtime/http/serve-args.parser';
import { ServeConfigResolver } from '@runtime/http/serve-config.resolver';
import { TokenizerLoader } from '@runtime/tokenizer/tokenizer.loader';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';
import { NativeWorkerAdapter } from '@runtime/worker/native-worker.adapter';

async function main(): Promise<void> {
  const partial = ServeArgsParser.parsePartial(process.argv.slice(2));
  if (!partial.artifactDir) {
    throw new Error('Usage: bun run app compiler serve --artifact <dir> [options]');
  }
  const manifest = ArtifactManifestLoader.load(partial.artifactDir);
  const config = ServeConfigResolver.resolve(partial, manifest);
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  const binaryPath = manifest.paths.engineBinary;
  try {
    if (config.rebuild || !existsSync(binaryPath)) {
      const toolchain = app.get(ToolchainRegistry).resolve(manifest.backend.id);
      await toolchain.buildArtifact(partial.artifactDir, config.rebuild);
    }
  } finally {
    await app.close();
  }

  const tokenizer = TokenizerLoader.loadFromArtifact(manifest);
  const worker = new NativeWorkerAdapter();
  const weightsPath = manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
  const ready = await worker.start(binaryPath, [
    `--weights=${resolve(weightsPath)}`,
    ...(manifest.paths.shadersDir ? [`--shaders-dir=${resolve(manifest.paths.shadersDir)}`] : []),
    `--mode=${config.mode}`,
    `--lmhead=${config.lmhead}`,
    `--max-ctx=${config.maxCtx}`,
    `--prefill-b=${config.prefillB}`,
    `--prefix-cache=${config.prefixCache}`,
    `--prewarm-effort=${config.prewarmEffort}`,
    ...(config.mlock ? ['--mlock'] : []),
    ...(config.mlockKv ? ['--mlock-kv'] : []),
    ...Object.entries(config.options).map(([key, value]) => `--${key}=${String(value)}`),
  ]);

  const http = new OpenAiHttpServer(config, manifest, tokenizer, worker);
  http.start();
  const modelName = config.modelNameOverride ?? manifest.model.name;
  process.stdout.write(
    `llm-inner OpenAI server listening at http://${config.host}:${config.port} (model=${modelName}, family=${manifest.model.family}, backend=${manifest.backend.id}, maxCtx=${ready.maxCtx}, prefillB=${config.prefillB}, prefixCache=${ready.prefixCacheSlots ?? config.prefixCache}, prewarm=${config.prewarmEffort}, mlock=${ready.mlock ?? false}, rss=${ready.rssGB.toFixed(2)} GB)\n`,
  );

  const shutdown = (): void => {
    http.stop();
    worker.shutdown();
    exit(0);
  };
  process.on('SIGINT', shutdown);
  process.on('SIGTERM', shutdown);
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
