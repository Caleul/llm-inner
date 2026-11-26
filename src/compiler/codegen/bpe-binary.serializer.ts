import { readFileSync, writeFileSync } from 'node:fs';
import { BpeByteMap } from '../../runtime/tokenizer/bpe-byte-map';
import { HfTokenizerJson } from '../../runtime/tokenizer/tokenizer.types';
import { ChatTemplateKind } from '../ir/model-spec.dto';
import { EMPTY_RANK, writeMergeTable } from './bpe-merge-table';

const BPE_MAGIC = 0x42504531;
const BPE_VERSION = 2;
/** Role/turn tokens (`special: true`); only recognized in template markup. */
const SPECIAL_CONTROL = 1;
const TEMPLATE_CODE: Record<ChatTemplateKind, number> = { chatml: 0, llama3: 1, raw: 2 };

export class BpeBinarySerializer {
  static serialize(doc: HfTokenizerJson, chatTemplate: ChatTemplateKind): Buffer {
    const vocab = doc.model.vocab;
    const cap = 1 << Math.ceil(Math.log2(Math.max(1024, doc.model.merges.length * 2)));
    const enc = new TextEncoder();
    const specials = [...(doc.added_tokens ?? [])]
      .sort((a, b) => b.content.length - a.content.length)
      .map((t) => ({
        id: t.id,
        bytes: enc.encode(t.content),
        flags: t.special === false ? 0 : SPECIAL_CONTROL,
      }));
    const blobBytes = specials.reduce((acc, s) => acc + s.bytes.length, 0);
    const hdrSz = 24 + 256 * 4;
    const specOff = hdrSz + cap * 16;
    const blobOff = specOff + specials.length * 16;
    const out = Buffer.alloc(blobOff + blobBytes);
    out.writeUInt32LE(BPE_MAGIC, 0);
    out.writeUInt32LE(BPE_VERSION, 4);
    out.writeUInt32LE(cap, 8);
    out.writeUInt32LE(specials.length, 12);
    out.writeUInt32LE(blobBytes, 16);
    out.writeUInt32LE(TEMPLATE_CODE[chatTemplate], 20);
    for (let b = 0; b < 256; b += 1) {
      out.writeUInt32LE((vocab[BpeByteMap.BYTE_TO_CHAR[b] ?? ''] ?? EMPTY_RANK) >>> 0, 24 + b * 4);
    }
    writeMergeTable(out, hdrSz, cap, vocab, doc.model.merges);
    let cursor = 0;
    for (let i = 0; i < specials.length; i += 1) {
      const s = specials[i];
      if (!s) {
        continue;
      }
      out.writeUInt32LE(s.id >>> 0, specOff + i * 16);
      out.writeUInt32LE(cursor >>> 0, specOff + i * 16 + 4);
      out.writeUInt32LE(s.bytes.length >>> 0, specOff + i * 16 + 8);
      out.writeUInt32LE(s.flags, specOff + i * 16 + 12);
      out.set(s.bytes, blobOff + cursor);
      cursor += s.bytes.length;
    }
    return out;
  }

  static serializeFile(tokenizerPath: string, chatTemplate: ChatTemplateKind, outPath: string) {
    const doc = JSON.parse(readFileSync(tokenizerPath, 'utf8')) as HfTokenizerJson;
    const buf = BpeBinarySerializer.serialize(doc, chatTemplate);
    writeFileSync(outPath, buf);
    return buf.length;
  }
}
