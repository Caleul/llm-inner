import { floatToHalf, halfToFloat } from '../half-float';
import {
  QuantCodec,
  QuantDecodedMatrix,
  QuantEncoded,
  QuantEncodeInput,
} from './quant-codec.types';

const MAGIC = 0x4d363146;
const HEADER = 16;

export class F16MatrixCodec implements QuantCodec {
  readonly id = 'f16' as const;
  readonly label = 'IEEE FP16 matrix';
  readonly bytesPerWeight = 2;
  readonly requiresCodebook = false;
  readonly roles = ['layer', 'lmhead', 'embed'] as const;
  readonly meta = { dtype: 'f16', storage: 'row-major' };

  encode(input: QuantEncodeInput): QuantEncoded {
    const out = Buffer.allocUnsafe(HEADER + input.rows * input.cols * 2);
    out.writeUInt32LE(MAGIC, 0);
    out.writeUInt32LE(input.rows, 4);
    out.writeUInt32LE(input.cols, 8);
    out.writeUInt32LE(1, 12);
    for (let i = 0; i < input.rows * input.cols; i += 1) {
      out.writeUInt16LE(floatToHalf(input.values[i] ?? 0), HEADER + i * 2);
    }
    return { buffer: out, bytes: out.length, bitsPerWeight: 16 };
  }

  decode(buffer: Buffer): QuantDecodedMatrix {
    if (buffer.readUInt32LE(0) !== MAGIC) {
      throw new Error('Invalid f16 matrix magic');
    }
    const rows = buffer.readUInt32LE(4);
    const cols = buffer.readUInt32LE(8);
    if (buffer.length < HEADER + rows * cols * 2) {
      throw new Error('Truncated f16 matrix');
    }
    const values = new Float32Array(rows * cols);
    for (let i = 0; i < values.length; i += 1) {
      values[i] = halfToFloat(buffer.readUInt16LE(HEADER + i * 2));
    }
    return { rows, cols, values };
  }

  decodeSnippet(lang: 'c' | 'metal' | 'cuda' | 'ts'): string {
    return `/* f16: IEEE half row-major (${lang}) */`;
  }
}
