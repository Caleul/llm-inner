import 'reflect-metadata';
import { exit } from 'node:process';
import { CompilerModule } from '@compiler/compiler.module';
import { CheckpointInspectorService } from '@compiler/frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from '@compiler/frontend/safetensors-index.service';
import { ProfileRegistry } from '@compiler/profiles/profile.registry';
import { NestFactory } from '@nestjs/core';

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
  if (!checkpointDir) {
    throw new Error(
      'Usage: bun run app compiler inspect --checkpoint <checkpoint-dir> [--tensors]',
    );
  }
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  try {
    const inspector = app.get(CheckpointInspectorService);
    const registry = app.get(ProfileRegistry);
    const checkpoint = inspector.inspect(checkpointDir);
    const profile = registry.resolve(checkpoint);
    const spec = profile.buildSpec(checkpoint, readOption(argv, 'slug'));
    const tensors = argv.includes('--tensors')
      ? app.get(SafetensorsIndexService).summarize(checkpointDir)
      : undefined;
    process.stdout.write(
      `${JSON.stringify({ profile: { id: profile.id, certified: profile.certified }, checkpoint: { tensorCount: checkpoint.tensorCount, shardCount: checkpoint.shardCount }, ...(tensors ? { tensors } : {}), spec }, null, 2)}\n`,
    );
  } finally {
    await app.close();
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
