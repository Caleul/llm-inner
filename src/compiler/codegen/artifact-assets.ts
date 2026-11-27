import { copyFileSync, existsSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';

export interface TokenizerAssets {
  /** LMW1 bundle that carries bpe_encoder.bin (single binary shared with the engine). */
  readonly path: string;
  readonly entry: string;
  readonly fallbackPath?: string;
}

/**
 * F7-T02: the tokenizer ships once, inside model.weights (`bpe_encoder.bin`).
 * `--tokenizer-json` optionally keeps tokenizer.json as a loader fallback.
 */
export function writeAssets(
  rootDir: string,
  checkpoint: InspectedCheckpoint,
  keepJson: boolean,
): TokenizerAssets {
  if (!existsSync(checkpoint.tokenizerPath)) {
    throw new Error(`Missing tokenizer.json: ${checkpoint.tokenizerPath}`);
  }
  let fallbackPath: string | undefined;
  if (keepJson) {
    const dir = join(rootDir, 'tokenizer');
    mkdirSync(dir, { recursive: true });
    fallbackPath = join(dir, 'tokenizer.json');
    copyFileSync(checkpoint.tokenizerPath, fallbackPath);
  }
  return {
    path: join(rootDir, 'model.weights'),
    entry: 'bpe_encoder.bin',
    ...(fallbackPath ? { fallbackPath } : {}),
  };
}
