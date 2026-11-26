import { closeSync, openSync, readSync } from 'node:fs';
import { join } from 'node:path';
import { TensorIndex, TensorInfo } from '../ir/tensor-index.dto';

export function readSafetensorsRange(
  index: TensorIndex,
  name: string,
  byteOffset: number,
  length: number,
): Buffer {
  const info: TensorInfo | undefined = index.tensors.find((tensor) => tensor.name === name);
  if (!info) {
    throw new Error(`Unknown tensor "${name}"`);
  }
  const tensorBytes = info.dataOffsets[1] - info.dataOffsets[0];
  if (byteOffset < 0 || length < 0 || byteOffset + length > tensorBytes) {
    throw new Error(`Range out of bounds for "${name}"`);
  }
  const fd = openSync(join(index.checkpointDir, info.shard), 'r');
  try {
    const sizeBuf = Buffer.allocUnsafe(8);
    if (readSync(fd, sizeBuf, 0, 8, 0) !== 8) {
      throw new Error(`Invalid safetensors header for ${info.shard}`);
    }
    const headerSize = Number(sizeBuf.readBigUInt64LE(0));
    const start = 8 + headerSize + info.dataOffsets[0] + byteOffset;
    const data = Buffer.allocUnsafe(length);
    if (readSync(fd, data, 0, length, start) !== length) {
      throw new Error(`Truncated tensor range "${name}"`);
    }
    return data;
  } finally {
    closeSync(fd);
  }
}
