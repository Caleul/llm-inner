import { fitSb512Codebook } from '../sb512-codebook';
import { encodeSb512Matrix } from '../sb512-codec';
import { decodeSb512Matrix, writeSb512Matrix } from '../sb512-io';
import {
  QuantCodec,
  QuantDecodedMatrix,
  QuantEncoded,
  QuantEncodeInput,
} from './quant-codec.types';

export class Sb512Q4Codec implements QuantCodec {
  readonly id = 'sb512_q4' as const;
  readonly label = 'SB512 q4 codebook';
  readonly bytesPerWeight = 272 / 512;
  readonly requiresCodebook = true;
  readonly roles = ['layer'] as const;
  readonly meta = {
    superblockWeights: 512,
    superblockBytes: 272,
    groupSize: 64,
    levels: 16,
    scale: 'f16',
    codebook: 'f16',
  };

  encode(input: QuantEncodeInput): QuantEncoded {
    const codebook = input.codebook ?? fitSb512Codebook(input.rows, input.cols, input.values);
    const encoded = encodeSb512Matrix(input.rows, input.cols, input.values, codebook);
    const buffer = writeSb512Matrix(encoded);
    return {
      buffer,
      bytes: buffer.length,
      bitsPerWeight: (buffer.length * 8) / (input.rows * input.cols),
      codebook,
    };
  }

  decode(buffer: Buffer): QuantDecodedMatrix {
    const rows = buffer.readUInt32LE(0);
    const cols = buffer.readUInt32LE(4);
    return { rows, cols, values: decodeSb512Matrix(buffer, 0) };
  }

  decodeSnippet(lang: 'c' | 'metal' | 'cuda' | 'ts'): string {
    return `/* sb512_q4: 16-level f16 codebook * f16/64 scale (${lang}) */`;
  }
}
