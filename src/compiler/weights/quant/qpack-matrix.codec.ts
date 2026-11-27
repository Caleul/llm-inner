import { floatToHalf } from '../half-float';
import { fitQpackCodebook } from './qpack-codebook';
import { decodeQpackRow, encodeQpackRow } from './qpack-codec';
import {
  QPACK_SB,
  qpackDataOff,
  qpackLevels,
  qpackRowBytes,
  readQpackHeader,
  writeQpackHeader,
} from './qpack-format';
import { collectSamples } from './qpack-samples';
import {
  QuantCodec,
  QuantDecodedMatrix,
  QuantEncoded,
  QuantEncodeInput,
} from './quant-codec.types';

export class QpackMatrixCodec implements QuantCodec {
  readonly bytesPerWeight: number;
  readonly requiresCodebook = true;
  readonly roles = ['lmhead', 'embed'] as const;
  readonly meta: Readonly<Record<string, unknown>>;
  readonly label: string;
  readonly id: 'qpack_q6' | 'qpack_q5' | 'qpack_q4' | 'qpack_q3' | 'qpack_q2';

  constructor(readonly bits: 2 | 3 | 4 | 5 | 6) {
    this.id = `qpack_q${bits}` as const;
    this.label = `QPack q${bits} (${qpackLevels(bits)} levels)`;
    this.bytesPerWeight = qpackRowBytes(512, bits) / 512;
    this.meta = { bits, groupSize: 64, superblock: 512, levels: qpackLevels(bits), scale: 'f16' };
  }

  encode(input: QuantEncodeInput): QuantEncoded {
    if (input.cols % QPACK_SB !== 0) {
      throw new Error(`qpack columns ${input.cols} are not a multiple of ${QPACK_SB}`);
    }
    const levels = qpackLevels(this.bits);
    const centers =
      input.codebook ??
      fitQpackCodebook(levels, collectSamples(input.values, input.rows, input.cols));
    const dataOff = qpackDataOff(this.bits);
    const rowBytes = qpackRowBytes(input.cols, this.bits);
    const out = Buffer.alloc(dataOff + input.rows * rowBytes);
    const cbOff = 64;
    writeQpackHeader(out, {
      rows: input.rows,
      cols: input.cols,
      bits: this.bits,
      levels,
      totalPacked: 0,
      cbOff,
      dataOff,
      fineCOff: 0,
      fineOffOff: 0,
      tokIdsOff: 0,
      flags: 0,
      rowBytes,
    });
    for (let c = 0; c < levels; c += 1) {
      out.writeUInt16LE(floatToHalf(centers[c] ?? 0), cbOff + c * 2);
    }
    for (let r = 0; r < input.rows; r += 1) {
      encodeQpackRow(
        input.values,
        r * input.cols,
        input.cols,
        this.bits,
        centers,
        out,
        dataOff + r * rowBytes,
      );
    }
    return {
      buffer: out,
      bytes: out.length,
      bitsPerWeight: (out.length * 8) / (input.rows * input.cols),
      codebook: centers,
    };
  }

  decode(buffer: Buffer): QuantDecodedMatrix {
    const header = readQpackHeader(buffer);
    const values = new Float32Array(header.rows * header.cols);
    for (let r = 0; r < header.rows; r += 1) {
      values.set(decodeQpackRow(buffer, header, r), r * header.cols);
    }
    return { rows: header.rows, cols: header.cols, values };
  }

  decodeSnippet(lang: 'c' | 'metal' | 'cuda' | 'ts'): string {
    return `/* ${this.id}: ${qpackLevels(this.bits)}-level f16 codebook * f16/64 scale (${lang}) */`;
  }
}
