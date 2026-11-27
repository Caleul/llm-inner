import { floatToHalf } from '../half-float';

export function writeFineClusters(
  out: Buffer,
  acc: Float64Array,
  cFine: number,
  rows: number,
  cols: number,
  fineCOff: number,
  fineOffOff: number,
): void {
  for (let c = 0; c < cFine; c += 1) {
    const size = Math.max(1, Math.floor(((c + 1) * rows) / cFine) - Math.floor((c * rows) / cFine));
    for (let d = 0; d < cols; d += 1) {
      out.writeUInt16LE(
        floatToHalf((acc[c * cols + d] ?? 0) / size),
        fineCOff + (c * cols + d) * 2,
      );
    }
    out.writeUInt32LE(Math.floor((c * rows) / cFine), fineOffOff + c * 4);
  }
  out.writeUInt32LE(rows, fineOffOff + cFine * 4);
}

export function writeTokenIds(out: Buffer, rows: number, offset: number): void {
  for (let r = 0; r < rows; r += 1) {
    out.writeUInt32LE(r, offset + r * 4);
  }
}
