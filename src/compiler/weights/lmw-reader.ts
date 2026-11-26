import { closeSync, openSync, readSync } from 'node:fs';
import { LMW_MAGIC } from './lmw-format';

export function readLmwEntry(bundlePath: string, entryName: string): Buffer {
  const fd = openSync(bundlePath, 'r');
  try {
    const header = Buffer.allocUnsafe(16);
    if (readSync(fd, header, 0, 16, 0) !== 16) {
      throw new Error(`Invalid LMW bundle: ${bundlePath}`);
    }
    if (header.readUInt32LE(0) !== LMW_MAGIC) {
      throw new Error(`Invalid LMW magic: ${bundlePath}`);
    }
    const count = header.readUInt32LE(8);
    for (let i = 0; i < count; i += 1) {
      const toc = Buffer.allocUnsafe(80);
      if (readSync(fd, toc, 0, 80, 16 + i * 80) !== 80) {
        throw new Error(`Truncated LMW TOC: ${bundlePath}`);
      }
      const name = toc.subarray(0, 64).toString('utf8').replace(/\0.*$/, '');
      if (name !== entryName) {
        continue;
      }
      const offset = Number(toc.readBigUInt64LE(64));
      const size = Number(toc.readBigUInt64LE(72));
      const data = Buffer.allocUnsafe(size);
      if (readSync(fd, data, 0, size, offset) !== size) {
        throw new Error(`Truncated LMW entry "${entryName}"`);
      }
      return data;
    }
    throw new Error(`LMW entry "${entryName}" not found in ${bundlePath}`);
  } finally {
    closeSync(fd);
  }
}
