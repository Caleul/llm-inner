import {
  MatrixLayout,
  SB512_BYTES,
  SB512_MATRIX_HEADER,
  SB512_WEIGHTS,
} from './layer-layout.types';

export interface Cursor {
  off: number;
}

export const align16 = (value: number): number => (value + 15) & ~15;

export function floats(cursor: Cursor, count: number): number {
  const offset = cursor.off;
  cursor.off += count * 4;
  return offset;
}

export function matrix(cursor: Cursor, rows: number, cols: number): MatrixLayout {
  const offset = align16(cursor.off);
  const nSB = cols / SB512_WEIGHTS;
  if (!Number.isInteger(nSB)) {
    throw new Error(`Matrix ${rows}x${cols} is not SB512-compatible`);
  }
  const bytes = SB512_MATRIX_HEADER + rows * nSB * SB512_BYTES;
  const out = {
    rows,
    cols,
    nSB,
    offset,
    cbOff: offset + 16,
    sbOff: offset + SB512_MATRIX_HEADER,
    bytes,
  };
  cursor.off = offset + bytes;
  return out;
}

export function emptyMatrix(): MatrixLayout {
  return { rows: 0, cols: 0, nSB: 0, offset: 0, cbOff: 0, sbOff: 0, bytes: 0 };
}
