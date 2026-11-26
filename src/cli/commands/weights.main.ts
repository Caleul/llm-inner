import 'reflect-metadata';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { CheckpointInspectorService } from '@compiler/frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from '@compiler/frontend/safetensors-index.service';
import { ProfileRegistry } from '@compiler/profiles/profile.registry';
import { countDiff } from '@compiler/weights/byte-diff';
import { readLmwEntry } from '@compiler/weights/lmw-reader';
import { QwenLayerBinder } from '@compiler/weights/qwen-layer.binder';
import { QwenLayerWriter } from '@compiler/weights/qwen-layer.writer';
import { QwenWeightPacker } from '@compiler/weights/qwen-weight.packer';
import { SafetensorsTensorReader } from '@compiler/weights/safetensors-tensor.reader';
import { NestFactory } from '@nestjs/core';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';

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

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const checkpointDir = readOption(argv, 'checkpoint');
  const artifactDir = readOption(argv, 'artifact');
  if (!checkpointDir || !artifactDir) {
    throw new Error(
      'Usage: bun run app compiler weights --checkpoint <dir> --artifact <dir> [--layer=0|--all] [--out=file] [--out-dir=dir] [--bundle=file]',
    );
  }
  const manifest = ArtifactManifestLoader.load(artifactDir);
  const weightsPath = manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const inspector = app.get(CheckpointInspectorService);
    const registry = app.get(ProfileRegistry);
    const indexService = app.get(SafetensorsIndexService);
    const checkpoint = inspector.inspect(checkpointDir);
    const spec = registry.resolve(checkpoint).buildSpec(checkpoint);
    const index = indexService.inspect(checkpointDir);
    const reader = new SafetensorsTensorReader(index);
    if (argv.includes('--all')) {
      const outDir = readOption(argv, 'out-dir') ?? join(artifactDir, 'weights-repacked');
      const bundleOut = readOption(argv, 'bundle') ?? join(artifactDir, 'model.repacked.weights');
      const repack = manifest.paths.repackBinary ?? join(manifest.paths.binDir, 'repack');
      await new QwenWeightPacker(
        reader,
        index,
        spec,
        weightsPath,
        repack,
        checkpoint.tokenizerPath,
      ).packAll(outDir, bundleOut);
      process.stdout.write(`${JSON.stringify({ outDir, bundleOut }, null, 2)}\n`);
      return;
    }
    const layer = Number(readOption(argv, 'layer') ?? '0');
    const existing = readLmwEntry(weightsPath, `layer_${String(layer).padStart(2, '0')}.bin`);
    const binding = QwenLayerBinder.bind(index, spec, layer);
    const writer = new QwenLayerWriter(reader);
    const encoded = writer.encode(binding, writer.readCodebooks(binding, existing));
    const outPath = readOption(argv, 'out');
    if (outPath) {
      writeFileSync(outPath, encoded);
    }
    const diff = countDiff(encoded, existing);
    process.stdout.write(
      `${JSON.stringify(
        {
          layer,
          kind: binding.kind,
          existingBytes: existing.length,
          encodedBytes: encoded.length,
          diffBytes: diff,
          diffPct: (diff / Math.max(existing.length, 1)) * 100,
          outPath: outPath ?? null,
        },
        null,
        2,
      )}\n`,
    );
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
