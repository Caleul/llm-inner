import { HfTokenizerJson } from '../../runtime/tokenizer/tokenizer.types';

export const EMPTY_RANK = 0xffffffff;
const MASK64 = 0xffffffffffffffffn;

/** Same hash as bpe_pair_hash in the engine's tokenizer. */
function pairHash(key: bigint): bigint {
  let k = (key ^ (key >> 33n)) & MASK64;
  k = (k * 0xff51afd7ed558ccdn) & MASK64;
  k = (k ^ (k >> 33n)) & MASK64;
  k = (k * 0xc4ceb9fe1a85ec53n) & MASK64;
  return (k ^ (k >> 33n)) & MASK64;
}

/** Open-addressed merge table: slot = {u64 pairKey, u32 rank, u32 mergedId}. */
export function writeMergeTable(
  out: Buffer,
  hdrSz: number,
  cap: number,
  vocab: Record<string, number>,
  merges: HfTokenizerJson['model']['merges'],
): void {
  const mask = BigInt(cap - 1);
  for (let i = 0; i < cap; i += 1) {
    out.writeUInt32LE(EMPTY_RANK, hdrSz + i * 16 + 8);
  }
  for (let rank = 0; rank < merges.length; rank += 1) {
    const entry = merges[rank];
    if (!entry) {
      continue;
    }
    const [a, b] = typeof entry === 'string' ? entry.split(' ') : entry;
    const lId = a ? vocab[a] : undefined;
    const rId = b ? vocab[b] : undefined;
    const mId = a && b ? vocab[a + b] : undefined;
    if (lId === undefined || rId === undefined || mId === undefined) {
      continue;
    }
    const key = (BigInt(lId) << 32n) | BigInt(rId);
    let idx = Number(pairHash(key) & mask);
    while (out.readUInt32LE(hdrSz + idx * 16 + 8) !== EMPTY_RANK) {
      idx = (idx + 1) & (cap - 1);
    }
    const off = hdrSz + idx * 16;
    out.writeBigUInt64LE(key, off);
    out.writeUInt32LE(rank >>> 0, off + 8);
    out.writeUInt32LE(mId >>> 0, off + 12);
  }
}
