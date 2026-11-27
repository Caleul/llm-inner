import 'reflect-metadata';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { CompilerModule } from '@compiler/compiler.module';
import { CheckpointInspectorService } from '@compiler/frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from '@compiler/frontend/safetensors-index.service';
import { PassPipelineService } from '@compiler/passes/pass-pipeline.service';
import { ProfileRegistry } from '@compiler/profiles/profile.registry';
import { countDiff } from '@compiler/weights/byte-diff';
import { readLmwEntry } from '@compiler/weights/lmw-reader';
import { QwenLayerWriter } from '@compiler/weights/qwen-layer.writer';
import { SafetensorsTensorReader } from '@compiler/weights/safetensors-tensor.reader';
import { WeightBundlePacker } from '@compiler/weights/weight-bundle.packer';
import { buildWeightPlan } from '@compiler/weights/weight-plan.builder';
import { NestFactory } from '@nestjs/core';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';
import { applyQuantOverrides } from './quant-options';
import { fail, readOption, resolveRepackBinary, runBundle, WEIGHTS_USAGE } from './weights-support';

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const subcommand = argv[0] && !argv[0].startsWith('--') ? argv[0] : undefined;
  const options = subcommand ? argv.slice(1) : argv;
  if (subcommand === 'bundle') {
    await runBundle(options);
    return;
  }
  if (subcommand && subcommand !== 'layer') {
    throw new Error(`Unknown weights subcommand "${subcommand}"\n${WEIGHTS_USAGE}`);
  }
  const checkpointDir = readOption(options, 'checkpoint');
  const artifactDir = readOption(options, 'artifact');
  if (!checkpointDir || !artifactDir) {
    throw new Error(WEIGHTS_USAGE);
  }
  const manifest = ArtifactManifestLoader.load(artifactDir);
  const weightsPath = manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const inspector = app.get(CheckpointInspectorService);
    const registry = app.get(ProfileRegistry);
    const indexService = app.get(SafetensorsIndexService);
    const checkpoint = inspector.inspect(checkpointDir);
    const spec = applyQuantOverrides(registry.resolve(checkpoint).buildSpec(checkpoint), options);
    const index = indexService.inspect(checkpointDir);
    const reader = new SafetensorsTensorReader(index);
    if (options.includes('--all')) {
      const outDir = readOption(options, 'out-dir') ?? join(artifactDir, 'weights-repacked');
      const bundleOut =
        readOption(options, 'bundle') ?? join(artifactDir, 'model.repacked.weights');
      const plan = app.get(PassPipelineService).run(spec, manifest.backend);
      const repack = await resolveRepackBinary(manifest, plan);
      await new WeightBundlePacker(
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
    const layer = Number(readOption(options, 'layer') ?? '0');
    const existing = readLmwEntry(weightsPath, `layer_${String(layer).padStart(2, '0')}.bin`);
    const plan = buildWeightPlan(spec, index);
    const layerPlan = plan.layers[layer];
    if (!layerPlan) {
      throw new Error(`Layer ${layer} is outside the weight plan`);
    }
    const writer = new QwenLayerWriter(reader);
    const encoded = writer.encode(layerPlan, writer.readCodebooks(layerPlan, existing));
    const outPath = readOption(options, 'out');
    if (outPath) {
      writeFileSync(outPath, encoded);
    }
    const diff = countDiff(encoded, existing);
    process.stdout.write(
      `${JSON.stringify({
        layer,
        kind: layerPlan.kind,
        existingBytes: existing.length,
        encodedBytes: encoded.length,
        diffBytes: diff,
        diffPct: (diff / Math.max(existing.length, 1)) * 100,
        outPath: outPath ?? null,
      })}\n`,
    );
  } finally {
    await app.close();
  }
}

main().catch(fail);
