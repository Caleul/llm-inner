import { closeSync, openSync, readSync, writeSync } from 'node:fs';
import { LMW_MAGIC } from './lmw-format';

export function copyLmwEntry(bundlePath: string, entryName: string, outPath: string): number {
  const input = openSync(bundlePath, 'r');
  const output = openSync(outPath, 'w');
  try {
    const header = Buffer.allocUnsafe(16);
    readSync(input, header, 0, 16, 0);
    if (header.readUInt32LE(0) !== LMW_MAGIC) {
      throw new Error(`Invalid LMW bundle: ${bundlePath}`);
    }
    const count = header.readUInt32LE(8);
    for (let i = 0; i < count; i += 1) {
      const toc = Buffer.allocUnsafe(80);
      readSync(input, toc, 0, 80, 16 + i * 80);
      const name = toc.subarray(0, 64).toString('utf8').replace(/\0.*$/, '');
      if (name !== entryName) {
        continue;
      }
      const offset = Number(toc.readBigUInt64LE(64));
      const size = Number(toc.readBigUInt64LE(72));
      const chunk = Buffer.allocUnsafe(8 * 1024 * 1024);
      let copied = 0;
      while (copied < size) {
        const length = Math.min(chunk.length, size - copied);
        readSync(input, chunk, 0, length, offset + copied);
        writeSync(output, chunk, 0, length);
        copied += length;
      }
      return size;
    }
    throw new Error(`LMW entry "${entryName}" not found`);
  } finally {
    closeSync(input);
    closeSync(output);
  }
}
