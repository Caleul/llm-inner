import { rmSync } from 'node:fs';
import { join } from 'node:path';
import { copyLmwEntry } from './lmw-copy';

const OPTIONAL_ENTRIES = new Set(['holdout_prompts.bin']);

/** Copy auxiliary LMW entries; the holdout set is optional for draft artifacts. */
export function copyLmwEntries(bundlePath: string, outDir: string, names: readonly string[]): void {
  for (const name of names) {
    try {
      copyLmwEntry(bundlePath, name, join(outDir, name));
    } catch (error) {
      if (!OPTIONAL_ENTRIES.has(name)) {
        throw error;
      }
      rmSync(join(outDir, name), { force: true });
      process.stdout.write(`skip optional ${name} (not present in source bundle)\n`);
    }
  }
}
