import { closeSync, openSync, readSync } from 'node:fs';
import { LMW_MAGIC } from './lmw-format';

export interface LmwTocEntry {
  readonly name: string;
  readonly offset: number;
  readonly size: number;
}

export function readLmwToc(bundlePath: string): LmwTocEntry[] {
  const fd = openSync(bundlePath, 'r');
  try {
    const header = Buffer.allocUnsafe(16);
    if (readSync(fd, header, 0, 16, 0) !== 16 || header.readUInt32LE(0) !== LMW_MAGIC) {
      throw new Error(`Invalid LMW bundle: ${bundlePath}`);
    }
    const count = header.readUInt32LE(8);
    const entries: LmwTocEntry[] = [];
    for (let i = 0; i < count; i += 1) {
      const toc = Buffer.allocUnsafe(80);
      if (readSync(fd, toc, 0, 80, 16 + i * 80) !== 80) {
        throw new Error(`Truncated LMW TOC: ${bundlePath}`);
      }
      entries.push({
        name: toc.subarray(0, 64).toString('utf8').replace(/\0.*$/, ''),
        offset: Number(toc.readBigUInt64LE(64)),
        size: Number(toc.readBigUInt64LE(72)),
      });
    }
    return entries;
  } finally {
    closeSync(fd);
  }
}
