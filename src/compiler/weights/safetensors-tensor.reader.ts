import { closeSync, openSync, readSync } from 'node:fs';
import { join } from 'node:path';
import { TensorIndex, TensorInfo } from '../ir/tensor-index.dto';

export interface TensorPayload {
  readonly info: TensorInfo;
  readonly data: Buffer;
}

export interface FloatTensorPayload {
  readonly info: TensorInfo;
  readonly values: Float32Array;
}

function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) {
    return sign * fraction * 2 ** -24;
  }
  if (exponent === 31) {
    return fraction === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
  }
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export class SafetensorsTensorReader {
  private readonly byName: ReadonlyMap<string, TensorInfo>;

  constructor(private readonly index: TensorIndex) {
    this.byName = new Map(index.tensors.map((tensor) => [tensor.name, tensor]));
  }

  tensor(name: string): TensorInfo {
    const tensor = this.byName.get(name);
    if (!tensor) {
      throw new Error(`Unknown tensor "${name}"`);
    }
    return tensor;
  }

  read(name: string): TensorPayload {
    const info = this.tensor(name);
    const path = join(this.index.checkpointDir, info.shard);
    const fd = openSync(path, 'r');
    try {
      const sizeBuf = Buffer.allocUnsafe(8);
      if (readSync(fd, sizeBuf, 0, 8, 0) !== 8) {
        throw new Error(`Invalid safetensors header: ${path}`);
      }
      const headerSize = Number(sizeBuf.readBigUInt64LE(0));
      const start = 8 + headerSize + info.dataOffsets[0];
      const length = info.dataOffsets[1] - info.dataOffsets[0];
      const data = Buffer.allocUnsafe(length);
      if (readSync(fd, data, 0, length, start) !== length) {
        throw new Error(`Truncated tensor "${name}"`);
      }
      return { info, data };
    } finally {
      closeSync(fd);
    }
  }

  readFloat32(name: string): FloatTensorPayload {
    const payload = this.read(name);
    const { dtype, shape } = payload.info;
    const elements = shape.reduce((total, value) => total * value, 1);
    const values = new Float32Array(elements);
    if (dtype === 'F32') {
      for (let i = 0; i < elements; i += 1) {
        values[i] = payload.data.readFloatLE(i * 4);
      }
    } else if (dtype === 'BF16') {
      const view = new Uint32Array(values.buffer);
      for (let i = 0; i < elements; i += 1) {
        view[i] = payload.data.readUInt16LE(i * 2) << 16;
      }
    } else if (dtype === 'F16') {
      for (let i = 0; i < elements; i += 1) {
        values[i] = halfToFloat(payload.data.readUInt16LE(i * 2));
      }
    } else {
      throw new Error(`Unsupported tensor dtype "${dtype}" for "${name}"`);
    }
    return { info: payload.info, values };
  }
}
