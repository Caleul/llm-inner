import { BpeByteMap } from './bpe-byte-map';
import { HfTokenizerJson } from './tokenizer.types';

const EMPTY_RANK = 0xffffffff;

export interface MergeSlot {
  readonly rank: number;
  readonly leftId: number;
  readonly rightId: number;
  readonly mergedId: number;
}

/** Rebuild the HF vocab/merges from the byte table + ranked merge slots. */
export function buildDoc(buf: Buffer, slots: readonly MergeSlot[]): HfTokenizerJson {
  const idToPiece: string[] = [];
  for (let i = 0; i < 256; i += 1) {
    const id = buf.readUInt32LE(24 + i * 4);
    if (id !== EMPTY_RANK) {
      idToPiece[id] = BpeByteMap.BYTE_TO_CHAR[i] ?? '';
    }
  }
  const merges: string[] = [];
  for (const slot of slots) {
    const left = idToPiece[slot.leftId] ?? '';
    const right = idToPiece[slot.rightId] ?? '';
    idToPiece[slot.mergedId] = `${left}${right}`;
    merges.push(`${left} ${right}`);
  }
  const vocab: Record<string, number> = {};
  idToPiece.forEach((piece, id) => {
    if (piece !== undefined && !(piece in vocab)) {
      vocab[piece] = id;
    }
  });
  return { model: { vocab, merges } };
}
