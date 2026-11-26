import { closeSync, openSync, readSync } from 'node:fs';
import { SafetensorsHeader, SafetensorsHeaderEntrySchema } from './safetensors.dto';

export function readSafetensorsHeader(path: string): SafetensorsHeader {
  const fd = openSync(path, 'r');
  try {
    const sizeBuf = Buffer.allocUnsafe(8);
    if (readSync(fd, sizeBuf, 0, 8, 0) !== 8) {
      throw new Error(`Invalid safetensors header: ${path}`);
    }
    const headerSize = Number(sizeBuf.readBigUInt64LE(0));
    if (headerSize <= 0 || headerSize > 16 * 1024 * 1024) {
      throw new Error(`Invalid safetensors header size in ${path}: ${headerSize}`);
    }
    const headerBuf = Buffer.allocUnsafe(headerSize);
    if (readSync(fd, headerBuf, 0, headerSize, 8) !== headerSize) {
      throw new Error(`Truncated safetensors header: ${path}`);
    }
    const raw = JSON.parse(headerBuf.toString('utf8')) as Record<string, unknown>;
    const header: SafetensorsHeader = {};
    for (const [name, value] of Object.entries(raw)) {
      if (name !== '__metadata__') {
        header[name] = SafetensorsHeaderEntrySchema.parse(value);
      }
    }
    return header;
  } finally {
    closeSync(fd);
  }
}
