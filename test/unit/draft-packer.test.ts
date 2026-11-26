import { describe, expect, it } from 'bun:test';
import { ENGINE_HEADERS, ENGINE_SOURCES } from '../../src/compiler/codegen/amalgamator-manifest';
import { floatToHalf } from '../../src/compiler/weights/half-float';
import { decodeRowsToF32, quantizeLmHeadChunk } from '../../src/compiler/weights/lmhead-i8-chunk';
import { fitSb512Codebook } from '../../src/compiler/weights/sb512-codebook';
import { encodeSb512Matrix } from '../../src/compiler/weights/sb512-codec';
import { decodeSb512Matrix, writeSb512Matrix } from '../../src/compiler/weights/sb512-io';

describe('standalone weight packing & draft integration', () => {
  it('registers draft_api header and source in amalgamator manifest', () => {
    expect(ENGINE_HEADERS).toContain('engine/draft_api.h');
    expect(ENGINE_SOURCES).toContain('engine/draft_api.m');
  });

  it('fits a sorted 16-entry SB512 codebook with low reconstruction error', () => {
    const rows = 8;
    const cols = 512;
    const values = new Float32Array(rows * cols);
    for (let i = 0; i < values.length; i += 1) {
      values[i] = Math.sin(i * 0.13) * 0.5;
    }
    const cb = fitSb512Codebook(rows, cols, values);
    expect(cb.length).toBe(16);
    for (let i = 1; i < 16; i += 1) {
      expect(cb[i] ?? 0).toBeGreaterThanOrEqual(cb[i - 1] ?? 0);
    }
    const encoded = writeSb512Matrix(encodeSb512Matrix(rows, cols, values, cb));
    const decoded = decodeSb512Matrix(encoded, 0);
    let maxErr = 0;
    for (let i = 0; i < values.length; i += 1) {
      maxErr = Math.max(maxErr, Math.abs((values[i] ?? 0) - (decoded[i] ?? 0)));
    }
    expect(maxErr).toBeLessThan(0.06);
  });

  it('decodes F16/BF16 rows and quantizes symmetric INT8 lm_head chunks accurately', () => {
    const cols = 4;
    const rawF16 = Buffer.alloc(cols * 2);
    const src = [-1.0, -0.25, 0.5, 1.0];
    for (let i = 0; i < cols; i += 1) {
      rawF16.writeUInt16LE(floatToHalf(src[i] ?? 0), i * 2);
    }
    const f32 = decodeRowsToF32(rawF16, 'F16', cols);
    const scales = new Float32Array(1);
    const fineAcc = new Float64Array(cols);
    const enc = quantizeLmHeadChunk(f32, 0, 1, 1, cols, 1, scales, fineAcc);
    expect(scales[0]).toBeCloseTo(1 / 127, 5);
    expect(enc.readInt8(0)).toBe(-127);
    expect(enc.readInt8(3)).toBe(127);
  });
});
