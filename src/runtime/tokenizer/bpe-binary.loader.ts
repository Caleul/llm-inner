import { readFileSync } from 'node:fs';
import { BpeTokenizer } from './bpe.tokenizer';
import { parseBpeBinary } from './bpe-binary.parser';

export class BpeBinaryLoader {
  static loadFromBuffer(buf: Buffer): BpeTokenizer {
    const { doc, options } = parseBpeBinary(buf);
    return new BpeTokenizer(doc, options);
  }

  static loadFromFile(path: string): BpeTokenizer {
    return BpeBinaryLoader.loadFromBuffer(readFileSync(path));
  }
}
