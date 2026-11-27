import { BpeByteMap } from './bpe-byte-map';
import { BpeMerger } from './bpe-merger';

export type Normalizer = 'none' | 'NFC' | 'NFKC';

export interface PlainEncoderInput {
  readonly text: string;
  readonly preTokenizer: RegExp | null;
  readonly normalizer: Normalizer;
  readonly merger: BpeMerger;
  readonly vocab: ReadonlyMap<string, number>;
  readonly ids: number[];
}

function emitPiece(text: string, input: PlainEncoderInput): void {
  let encoded = '';
  for (const byte of new TextEncoder().encode(text)) {
    encoded += BpeByteMap.BYTE_TO_CHAR[byte] ?? '';
  }
  for (const piece of input.merger.split(encoded)) {
    const id = input.vocab.get(piece);
    if (id !== undefined) {
      input.ids.push(id);
    }
  }
}

export function encodePlain(input: PlainEncoderInput): void {
  const { text, preTokenizer, normalizer } = input;
  if (!text) {
    return;
  }
  const normalized = normalizer === 'none' ? text : text.normalize(normalizer);
  if (!preTokenizer) {
    emitPiece(normalized, input);
    return;
  }
  for (const match of normalized.matchAll(preTokenizer)) {
    emitPiece(match[0], input);
  }
}
