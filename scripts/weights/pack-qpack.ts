/** Pack qpack lm_head/embedding matrices from a checkpoint for F3-T06 experiments. */
import 'reflect-metadata';
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { NestFactory } from '@nestjs/core';
import { CompilerModule } from '../../src/compiler/compiler.module';
import { CheckpointInspectorService } from '../../src/compiler/frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from '../../src/compiler/frontend/safetensors-index.service';
import { ProfileRegistry } from '../../src/compiler/profiles/profile.registry';
import { QpackEmbeddingPacker } from '../../src/compiler/weights/quant/qpack-embedding.packer';
import { QpackLmHeadPacker } from '../../src/compiler/weights/quant/qpack-lmhead.packer';
import { parseBits, readOption } from './qpack-cli';

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const checkpointDir = readOption(argv, 'checkpoint');
  const outDir = readOption(argv, 'out-dir');
  if (!checkpointDir || !outDir) {
    throw new Error(
      'usage: pack-qpack --checkpoint=<dir> --out-dir=<dir> [--lmhead-bits=6] [--embed-bits=6]',
    );
  }
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const checkpoint = app.get(CheckpointInspectorService).inspect(checkpointDir);
    const spec = app.get(ProfileRegistry).resolve(checkpoint).buildSpec(checkpoint);
    const index = app.get(SafetensorsIndexService).inspect(checkpointDir);
    mkdirSync(outDir, { recursive: true });
    const result: Record<string, unknown> = {};
    const lmBits = readOption(argv, 'lmhead-bits');
    if (lmBits !== undefined) {
      const bits = parseBits(lmBits);
      const path = resolve(outDir, 'lm_head_qpack.bin');
      result.lmHead = { bits, bytes: QpackLmHeadPacker.pack(index, spec, path, bits) };
    }
    const embBits = readOption(argv, 'embed-bits');
    if (embBits !== undefined) {
      const bits = parseBits(embBits);
      const path = resolve(outDir, 'embed_qpack.bin');
      result.embed = { bits, bytes: QpackEmbeddingPacker.pack(index, path, bits) };
    }
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
