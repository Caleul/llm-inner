import { writeFileSync } from 'node:fs';
import type { ChatPrefixVector } from '../ir/chat-prefix.dto';

const MAGIC = 0x31504843;
const VERSION = 1;
const FLAG_PREWARM = 1;

function pad4(value: number): number {
  return (4 - (value % 4)) % 4;
}

export class ChatPrefixSerializer {
  static serialize(entries: readonly ChatPrefixVector[]): Buffer {
    const names = entries.map((entry) => Buffer.from(`${entry.name}\0`, 'utf8'));
    let size = 12;
    for (let i = 0; i < entries.length; i += 1) {
      size += 12 + (names[i]?.length ?? 0) + pad4(names[i]?.length ?? 0);
      size += (entries[i]?.ids.length ?? 0) * 4;
    }
    const out = Buffer.alloc(size);
    out.writeUInt32LE(MAGIC, 0);
    out.writeUInt32LE(VERSION, 4);
    out.writeUInt32LE(entries.length, 8);
    let off = 12;
    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      const name = names[i];
      if (!entry || !name) {
        continue;
      }
      const flags = entry.prewarm ? FLAG_PREWARM : 0;
      out.writeUInt32LE(name.length, off);
      out.writeUInt32LE(entry.ids.length, off + 4);
      out.writeUInt32LE(flags, off + 8);
      off += 12;
      name.copy(out, off);
      off += name.length + pad4(name.length);
      for (const id of entry.ids) {
        out.writeUInt32LE(id >>> 0, off);
        off += 4;
      }
    }
    return out;
  }

  static serializeFile(entries: readonly ChatPrefixVector[], outPath: string): number {
    const buffer = ChatPrefixSerializer.serialize(entries);
    writeFileSync(outPath, buffer);
    return buffer.length;
  }
}
