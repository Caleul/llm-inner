import { QWEN2_PRE_TOKENIZER } from '../../shared/tokenizer-patterns';
import { buildDoc, MergeSlot } from './bpe-binary.vocab';
import { BpeTokenizerOptions, HfTokenizerJson } from './tokenizer.types';

const MAGIC = 0x42504531;
const EMPTY_RANK = 0xffffffff;

interface Header {
  readonly version: number;
  readonly cap: number;
  readonly numSpecials: number;
  readonly blobBytes: number;
  readonly hdrBytes: number;
}

function parseHeader(buf: Buffer): Header {
  if (buf.length < 24 + 256 * 4 || buf.readUInt32LE(0) !== MAGIC) {
    throw new Error('Invalid bpe_encoder.bin header');
  }
  const version = buf.readUInt32LE(4);
  const cap = buf.readUInt32LE(8);
  const numSpecials = buf.readUInt32LE(12);
  const blobBytes = buf.readUInt32LE(16);
  const hdrBytes = 24 + 256 * 4;
  const planOff = hdrBytes + cap * 16 + numSpecials * 16 + blobBytes;
  if (version < 1 || version > 3 || cap === 0 || (cap & (cap - 1)) !== 0 || planOff > buf.length) {
    throw new Error(`Unsupported bpe_encoder.bin v${version}`);
  }
  return { version, cap, numSpecials, blobBytes, hdrBytes };
}

type AddedToken = NonNullable<HfTokenizerJson['added_tokens']>[number];

function readSpecials(buf: Buffer, h: Header): AddedToken[] {
  const specOff = h.hdrBytes + h.cap * 16;
  const blobOff = specOff + h.numSpecials * 16;
  const out: AddedToken[] = [];
  for (let i = 0; i < h.numSpecials; i += 1) {
    const base = specOff + i * 16;
    const strOff = buf.readUInt32LE(base + 4);
    const strLen = buf.readUInt32LE(base + 8);
    const flags = buf.readUInt32LE(base + 12);
    out.push({
      id: buf.readUInt32LE(base),
      content: buf.subarray(blobOff + strOff, blobOff + strOff + strLen).toString('utf8'),
      special: h.version < 2 ? true : (flags & 1) !== 0,
    });
  }
  return out;
}

function readSlots(buf: Buffer, h: Header): MergeSlot[] {
  const slots: MergeSlot[] = [];
  for (let i = 0; i < h.cap; i += 1) {
    const off = h.hdrBytes + i * 16;
    const rank = buf.readUInt32LE(off + 8);
    if (rank === EMPTY_RANK) {
      continue;
    }
    const key = buf.readBigUInt64LE(off);
    slots.push({
      rank,
      leftId: Number(key >> 32n),
      rightId: Number(key & 0xffffffffn),
      mergedId: buf.readUInt32LE(off + 12),
    });
  }
  return slots.sort((a, b) => a.rank - b.rank);
}

function parseOptions(buf: Buffer, h: Header): BpeTokenizerOptions {
  if (h.version < 3) {
    return { preTokenizerPattern: QWEN2_PRE_TOKENIZER, normalizer: 'NFC' };
  }
  const planOff = h.hdrBytes + h.cap * 16 + h.numSpecials * 16 + h.blobBytes;
  const pretokId = buf.readUInt32LE(planOff);
  const normalizer = (['none', 'NFC', 'NFKC'] as const)[buf.readUInt32LE(planOff + 4)] ?? 'NFC';
  const len = buf.readUInt32LE(planOff + 8);
  const pattern =
    len > 0 && planOff + 16 + len <= buf.length
      ? buf.subarray(planOff + 16, planOff + 16 + len).toString('utf8')
      : QWEN2_PRE_TOKENIZER;
  if (pretokId === 3) {
    return { preTokenizerId: 'none', normalizer };
  }
  return { preTokenizerPattern: pattern, normalizer };
}

export function parseBpeBinary(buf: Buffer): {
  doc: HfTokenizerJson;
  options: BpeTokenizerOptions;
} {
  const header = parseHeader(buf);
  const slots = readSlots(buf, header);
  return {
    doc: { ...buildDoc(buf, slots), added_tokens: readSpecials(buf, header) },
    options: parseOptions(buf, header),
  };
}
