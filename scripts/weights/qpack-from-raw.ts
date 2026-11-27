/** Pack a raw f32 matrix (e.g. GPTQ output) into a QPack lm_head/embedding file. */
import { readFileSync, writeFileSync } from 'node:fs';
import { floatToHalf } from '../../src/compiler/weights/half-float';
import {
  qpackLevels,
  readQpackHeader,
  writeQpackHeader,
} from '../../src/compiler/weights/quant/qpack-format';
import { QpackMatrixCodec } from '../../src/compiler/weights/quant/qpack-matrix.codec';
import { parseBits, readOption } from './qpack-cli';

const align16 = (value: number): number => (value + 15) & ~15;

function loadRaw(path: string, count: number): Float32Array {
  const buffer = readFileSync(path);
  if (buffer.length !== count * 4) {
    throw new Error(`raw file has ${buffer.length} bytes, expected ${count * 4}`);
  }
  return new Float32Array(
    buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.length),
  );
}

function main(): void {
  const argv = process.argv.slice(2);
  const rawPath = readOption(argv, 'raw');
  const outPath = readOption(argv, 'out');
  const rows = Number(readOption(argv, 'rows'));
  const cols = Number(readOption(argv, 'cols'));
  const clustered = argv.includes('--clustered');
  const cFine = Number(readOption(argv, 'clusters') ?? '2048');
  if (!rawPath || !outPath || !rows || !cols) {
    throw new Error(
      'usage: qpack-from-raw --raw= --rows= --cols= --bits= --out= [--clustered --clusters=]',
    );
  }
  const bits = parseBits(readOption(argv, 'bits') ?? '6');
  const values = loadRaw(rawPath, rows * cols);
  const encoded = new QpackMatrixCodec(bits).encode({ rows, cols, values });
  const header = readQpackHeader(encoded.buffer);
  if (!clustered) {
    writeFileSync(outPath, encoded.buffer);
    process.stdout.write(`${JSON.stringify({ outPath, bytes: encoded.bytes, bits })}\n`);
    return;
  }
  const rowBytes = header.rowBytes;
  const fineCOff = align16(header.dataOff + rows * rowBytes);
  const fineOffOff = fineCOff + cFine * cols * 2;
  const tokIdsOff = fineOffOff + (cFine + 1) * 4;
  const out = Buffer.alloc(tokIdsOff + rows * 4);
  writeQpackHeader(out, {
    rows,
    cols,
    bits,
    levels: qpackLevels(bits),
    totalPacked: rows,
    cbOff: header.cbOff,
    dataOff: header.dataOff,
    fineCOff,
    fineOffOff,
    tokIdsOff,
    flags: 1,
    rowBytes,
  });
  encoded.buffer.copy(out, header.cbOff, header.cbOff, header.cbOff + qpackLevels(bits) * 2);
  encoded.buffer.copy(out, header.dataOff, header.dataOff, header.dataOff + rows * rowBytes);
  const acc = new Float64Array(cFine * cols);
  for (let r = 0; r < rows; r += 1) {
    const c = Math.min(cFine - 1, Math.floor((r * cFine) / rows));
    for (let d = 0; d < cols; d += 1) {
      acc[c * cols + d] = (acc[c * cols + d] ?? 0) + (values[r * cols + d] ?? 0);
    }
  }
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
  for (let r = 0; r < rows; r += 1) {
    out.writeUInt32LE(r, tokIdsOff + r * 4);
  }
  writeFileSync(outPath, out);
  process.stdout.write(
    `${JSON.stringify({ outPath, bytes: out.length, bits, rows, cols, cFine })}\n`,
  );
}

main();
