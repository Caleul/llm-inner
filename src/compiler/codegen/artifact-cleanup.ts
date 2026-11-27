import { rmSync } from 'node:fs';
import { join } from 'node:path';

const OBSOLETE_ROOT = [
  'plan.json',
  'chat',
  'chat_prefixes.bin',
  'tokenizer/spec.json',
  'tokenizer/tokenizer.json',
];
const OBSOLETE_BIN = [
  'engine-tests',
  'repack',
  'engine.compat',
  'superblock512-repack',
  'lmhead-exact-i8-repack',
];

/** F1-T01/T05: drop legacy runtime/build files on every emit. */
export function removeObsoleteArtifactFiles(
  rootDir: string,
  binDir: string,
  draftLibrary: boolean,
): void {
  for (const entry of OBSOLETE_ROOT) {
    rmSync(join(rootDir, entry), { recursive: true, force: true });
  }
  for (const entry of OBSOLETE_BIN) {
    rmSync(join(binDir, entry), { force: true });
  }
  if (!draftLibrary) {
    rmSync(join(binDir, 'libllm_draft.dylib'), { force: true });
  }
}
