import { readFileSync, writeFileSync } from 'node:fs';
import { BpeByteMap } from '../../runtime/tokenizer/bpe-byte-map';
import { HfTokenizerJson } from '../../runtime/tokenizer/tokenizer.types';

export class VocabDecodeSerializer {
  static serialize(doc: HfTokenizerJson, vocabSize: number): Buffer {
    const idToPiece: string[] = [];
    for (const [piece, id] of Object.entries(doc.model.vocab)) {
      idToPiece[id] = piece;
    }
    const specialIds = new Set((doc.added_tokens ?? []).map((token) => token.id));
    for (const token of doc.added_tokens ?? []) {
      idToPiece[token.id] = token.content;
    }
    const encoder = new TextEncoder();
    const parts: Buffer[] = [];
    const offsets: number[] = [0];
    let total = 0;
    for (let id = 0; id < vocabSize; id += 1) {
      const piece = idToPiece[id] ?? '';
      let bytes: Uint8Array;
      if (specialIds.has(id)) {
        bytes = encoder.encode(piece);
      } else {
        const raw: number[] = [];
        for (const char of piece) {
          const byte = BpeByteMap.CHAR_TO_BYTE.get(char);
          if (byte !== undefined) {
            raw.push(byte);
          }
        }
        bytes = Uint8Array.from(raw);
      }
      total += bytes.length;
      offsets.push(total);
      parts.push(Buffer.from(bytes));
    }
    const header = Buffer.alloc(8);
    header.writeUInt32LE(vocabSize, 0);
    header.writeUInt32LE(total, 4);
    const offsetBuffer = Buffer.alloc((vocabSize + 1) * 4);
    for (let i = 0; i < offsets.length; i += 1) {
      offsetBuffer.writeUInt32LE(offsets[i] ?? 0, i * 4);
    }
    return Buffer.concat([header, offsetBuffer, ...parts]);
  }

  static serializeFile(tokenizerPath: string, vocabSize: number, outPath: string): number {
    const doc = JSON.parse(readFileSync(tokenizerPath, 'utf8')) as HfTokenizerJson;
    const buffer = VocabDecodeSerializer.serialize(doc, vocabSize);
    writeFileSync(outPath, buffer);
    return buffer.length;
  }
}
