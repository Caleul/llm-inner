import { floatToHalf, halfToFloat } from '../half-float';
import {
  QuantCodec,
  QuantDecodedMatrix,
  QuantEncoded,
  QuantEncodeInput,
} from './quant-codec.types';

const MAGIC = 0x314d3851;
const HEADER = 32;
const GROUP = 64;

export class Q8MatrixCodec implements QuantCodec {
  readonly id = 'q8' as const;
  readonly label = 'Q8 per-group int8';
  readonly bytesPerWeight = 1.03125;
  readonly requiresCodebook = false;
  readonly roles = ['layer', 'lmhead', 'embed'] as const;
  readonly meta = { groupSize: GROUP, scale: 'f16', symmetric: true, storage: 'int8+group-scale' };

  encode(input: QuantEncodeInput): QuantEncoded {
    const group = input.groupSize ?? GROUP;
    if (input.cols % group !== 0) {
      throw new Error(`q8 columns ${input.cols} are not a multiple of ${group}`);
    }
    const nGrp = input.cols / group;
    const dataOff = HEADER;
    const scaleOff = dataOff + input.rows * input.cols;
    const out = Buffer.allocUnsafe(scaleOff + input.rows * nGrp * 2);
    out.writeUInt32LE(MAGIC, 0);
    out.writeUInt32LE(input.rows, 4);
    out.writeUInt32LE(input.cols, 8);
    out.writeUInt32LE(group, 12);
    out.writeUInt32LE(dataOff, 16);
    out.writeUInt32LE(scaleOff, 20);
    out.writeUInt32LE(1, 24);
    let scalePos = scaleOff;
    for (let r = 0; r < input.rows; r += 1) {
      for (let g = 0; g < nGrp; g += 1) {
        const base = r * input.cols + g * group;
        let maxAbs = 0;
        for (let k = 0; k < group; k += 1) {
          const abs = Math.abs(input.values[base + k] ?? 0);
          if (abs > maxAbs) {
            maxAbs = abs;
          }
        }
        const scaleBits = floatToHalf(maxAbs / 127);
        const scale = halfToFloat(scaleBits);
        const inv = scale === 0 ? 0 : 1 / scale;
        out.writeUInt16LE(scaleBits, scalePos);
        scalePos += 2;
        for (let k = 0; k < group; k += 1) {
          const value = Math.round((input.values[base + k] ?? 0) * inv);
          out[dataOff + base + k] = Math.max(-127, Math.min(127, value)) & 0xff;
        }
      }
    }
    return {
      buffer: out,
      bytes: out.length,
      bitsPerWeight: (out.length * 8) / (input.rows * input.cols),
    };
  }

  decode(buffer: Buffer): QuantDecodedMatrix {
    if (buffer.readUInt32LE(0) !== MAGIC) {
      throw new Error('Invalid q8 matrix magic');
    }
    const rows = buffer.readUInt32LE(4);
    const cols = buffer.readUInt32LE(8);
    const group = buffer.readUInt32LE(12);
    const dataOff = buffer.readUInt32LE(16);
    const scaleOff = buffer.readUInt32LE(20);
    const nGrp = cols / group;
    const values = new Float32Array(rows * cols);
    for (let r = 0; r < rows; r += 1) {
      for (let g = 0; g < nGrp; g += 1) {
        const scale = halfToFloat(buffer.readUInt16LE(scaleOff + (r * nGrp + g) * 2));
        for (let k = 0; k < group; k += 1) {
          const idx = r * cols + g * group + k;
          const code = ((buffer[dataOff + idx] ?? 0) << 24) >> 24;
          values[idx] = code * scale;
        }
      }
    }
    return { rows, cols, values };
  }

  decodeSnippet(lang: 'c' | 'metal' | 'cuda' | 'ts'): string {
    return `/* q8: int8 code * f16 group scale (${lang}) */`;
  }
}
