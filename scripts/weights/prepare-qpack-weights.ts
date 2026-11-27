/** Build a loose weights dir with qpack lm_head/embedding from a checkpoint. */
import 'reflect-metadata';
import { mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { NestFactory } from '@nestjs/core';
import { CompilerModule } from '../../src/compiler/compiler.module';
import { CheckpointInspectorService } from '../../src/compiler/frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from '../../src/compiler/frontend/safetensors-index.service';
import { ProfileRegistry } from '../../src/compiler/profiles/profile.registry';
import { copyLmwEntry } from '../../src/compiler/weights/lmw-copy';
import { readLmwToc } from '../../src/compiler/weights/lmw-toc';
import { QpackEmbeddingPacker } from '../../src/compiler/weights/quant/qpack-embedding.packer';
import { QpackLmHeadPacker } from '../../src/compiler/weights/quant/qpack-lmhead.packer';
import { parseBits, readOption } from './qpack-cli';

const SKIP = new Set([
  'embed_i8.bin',
  'embed_fp16.bin',
  'embed_qpack.bin',
  'lm_head_exact_i8.bin',
  'lm_head_qpack.bin',
]);

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const bundle = readOption(argv, 'bundle');
  const checkpointDir = readOption(argv, 'checkpoint');
  const outDir = readOption(argv, 'out-dir');
  const lmBits = readOption(argv, 'lmhead-bits') ?? '6';
  const embBits = readOption(argv, 'embed-bits') ?? '6';
  if (!bundle || !checkpointDir || !outDir) {
    throw new Error(
      'usage: prepare-qpack-weights --bundle= --checkpoint= --out-dir= [--lmhead-bits] [--embed-bits]',
    );
  }
  mkdirSync(outDir, { recursive: true });
  const entries = readLmwToc(bundle);
  for (const entry of entries) {
    if (!SKIP.has(entry.name)) {
      copyLmwEntry(bundle, entry.name, join(outDir, entry.name));
    }
  }
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const checkpoint = app.get(CheckpointInspectorService).inspect(checkpointDir);
    const spec = app.get(ProfileRegistry).resolve(checkpoint).buildSpec(checkpoint);
    const index = app.get(SafetensorsIndexService).inspect(checkpointDir);
    const lm = QpackLmHeadPacker.pack(
      index,
      spec,
      resolve(outDir, 'lm_head_qpack.bin'),
      parseBits(lmBits),
    );
    const emb = QpackEmbeddingPacker.pack(
      index,
      resolve(outDir, 'embed_qpack.bin'),
      parseBits(embBits),
    );
    process.stdout.write(
      `${JSON.stringify({ outDir, copied: entries.length - SKIP.size, lmHeadBytes: lm, embedBytes: emb }, null, 2)}\n`,
    );
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
