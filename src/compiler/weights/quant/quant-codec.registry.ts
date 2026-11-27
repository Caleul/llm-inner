import { QuantCodecId } from '../../ir/quant-codec.dto';
import { F16MatrixCodec } from './f16-matrix.codec';
import { Q8MatrixCodec } from './q8-matrix.codec';
import { QpackMatrixCodec } from './qpack-matrix.codec';
import { QuantCodec } from './quant-codec.types';
import { Sb512Q4Codec } from './sb512-q4.codec';

export class QuantCodecRegistry {
  private readonly codecs = new Map<QuantCodecId, QuantCodec>();

  constructor(codecs: readonly QuantCodec[] = []) {
    for (const codec of codecs) {
      this.register(codec);
    }
  }

  register(codec: QuantCodec): void {
    this.codecs.set(codec.id, codec);
  }

  has(id: QuantCodecId): boolean {
    return this.codecs.has(id);
  }

  get(id: QuantCodecId): QuantCodec {
    const codec = this.codecs.get(id);
    if (!codec) {
      throw new Error(`Unsupported QuantCodec "${id}" (registered: ${this.list().join(', ')})`);
    }
    return codec;
  }

  list(): QuantCodecId[] {
    return [...this.codecs.keys()].sort();
  }
}

export const quantCodecRegistry = new QuantCodecRegistry([
  new Sb512Q4Codec(),
  new Q8MatrixCodec(),
  new F16MatrixCodec(),
  new QpackMatrixCodec(6),
  new QpackMatrixCodec(5),
  new QpackMatrixCodec(4),
  new QpackMatrixCodec(3),
  new QpackMatrixCodec(2),
]);
