export const QPACK_MAGIC = 0x314b5051;
export const QPACK_VERSION = 1;
export const QPACK_HEADER_BYTES = 64;
export const QPACK_GROUP = 64;
export const QPACK_SB = 512;
export const QPACK_FLAG_CLUSTERED = 1;

export const qpackLevels = (bits: number): number => 1 << bits;
export const qpackCodesPerSb = (bits: number): number => (QPACK_SB * bits) / 8;
export const qpackRowBytes = (cols: number, bits: number): number =>
  (cols / QPACK_SB) * (8 * 2 + qpackCodesPerSb(bits));

export const qpackDataOff = (bits: number): number => {
  const raw = QPACK_HEADER_BYTES + qpackLevels(bits) * 2;
  return (raw + 15) & ~15;
};

export interface QpackHeader {
  readonly rows: number;
  readonly cols: number;
  readonly bits: number;
  readonly levels: number;
  readonly totalPacked: number;
  readonly cbOff: number;
  readonly dataOff: number;
  readonly fineCOff: number;
  readonly fineOffOff: number;
  readonly tokIdsOff: number;
  readonly flags: number;
  readonly rowBytes: number;
}

export function writeQpackHeader(out: Buffer, header: QpackHeader): void {
  out.writeUInt32LE(QPACK_MAGIC, 0);
  out.writeUInt32LE(QPACK_VERSION, 4);
  out.writeUInt32LE(header.rows, 8);
  out.writeUInt32LE(header.cols, 12);
  out.writeUInt32LE(header.bits, 16);
  out.writeUInt32LE(QPACK_GROUP, 20);
  out.writeUInt32LE(header.levels, 24);
  out.writeUInt32LE(header.totalPacked, 28);
  out.writeUInt32LE(QPACK_HEADER_BYTES, 32);
  out.writeUInt32LE(header.cbOff, 36);
  out.writeUInt32LE(header.dataOff, 40);
  out.writeUInt32LE(header.fineCOff, 44);
  out.writeUInt32LE(header.fineOffOff, 48);
  out.writeUInt32LE(header.tokIdsOff, 52);
  out.writeUInt32LE(header.flags, 56);
}

export function readQpackHeader(buffer: Buffer): QpackHeader {
  if (buffer.readUInt32LE(0) !== QPACK_MAGIC) {
    throw new Error('Invalid QPACK magic');
  }
  const rows = buffer.readUInt32LE(8);
  const cols = buffer.readUInt32LE(12);
  const bits = buffer.readUInt32LE(16);
  if (bits < 2 || bits > 8 || cols % QPACK_SB !== 0) {
    throw new Error(`Invalid QPACK shape rows=${rows} cols=${cols} bits=${bits}`);
  }
  return {
    rows,
    cols,
    bits,
    levels: buffer.readUInt32LE(24),
    totalPacked: buffer.readUInt32LE(28),
    cbOff: buffer.readUInt32LE(36),
    dataOff: buffer.readUInt32LE(40),
    fineCOff: buffer.readUInt32LE(44),
    fineOffOff: buffer.readUInt32LE(48),
    tokIdsOff: buffer.readUInt32LE(52),
    flags: buffer.readUInt32LE(56),
    rowBytes: qpackRowBytes(cols, bits),
  };
}
