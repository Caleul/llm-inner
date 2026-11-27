/** F3-T03: codec registry round-trip + unsupported-codec rejection. */
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { quantCodecRegistry } from '../../src/compiler/weights/quant/quant-codec.registry';
import { COLS, codecInput, maxAbs, ROWS, rejection, rmse } from './codec-fixture';

const ROOT = resolve(import.meta.dir, '../..');

function main(): void {
  const source = codecInput();
  const results: Record<string, unknown> = {};
  for (const id of [
    'sb512_q4',
    'q8',
    'f16',
    'qpack_q6',
    'qpack_q5',
    'qpack_q4',
    'qpack_q3',
    'qpack_q2',
  ] as const) {
    const codec = quantCodecRegistry.get(id);
    const encoded = codec.encode({ rows: ROWS, cols: COLS, values: source });
    const decoded = codec.decode(encoded.buffer);
    results[id] = {
      bytes: encoded.bytes,
      bitsPerWeight: encoded.bitsPerWeight,
      rmse: rmse(source, decoded.values),
      maxAbs: maxAbs(source, decoded.values),
      codebook: encoded.codebook ? Array.from(encoded.codebook) : null,
      snippet: codec.decodeSnippet('metal'),
    };
  }
  const unsupported = {
    layerQ8: rejection({ weightFormat: 'q8' }),
    layerF16: rejection({ weightFormat: 'f16' }),
    lmheadF16: rejection({ lmHeadFormat: 'f16' }),
    embedQ8: rejection({ embedFormat: 'q8' }),
  };
  const roundTripOk =
    (results.sb512_q4 as { rmse: number }).rmse < 0.15 &&
    (results.q8 as { rmse: number }).rmse < 0.02 &&
    (results.f16 as { rmse: number }).rmse < 0.001 &&
    (results.qpack_q6 as { rmse: number }).rmse < 0.06 &&
    (results.qpack_q5 as { rmse: number }).rmse < 0.09 &&
    (results.qpack_q4 as { rmse: number }).rmse < 0.16 &&
    (results.qpack_q3 as { rmse: number }).rmse < 0.25 &&
    (results.qpack_q2 as { rmse: number }).rmse < 0.45;
  const rejectOk = Object.values(unsupported).every((message) =>
    message.includes('Unsupported QuantCodec'),
  );
  const report = {
    schemaVersion: 1,
    registry: quantCodecRegistry.list(),
    codecs: results,
    unsupported,
    roundTripOk,
    rejectOk,
  };
  const outDir = resolve(ROOT, '.agents/evidences-2/quality/f3-t03-codecs');
  mkdirSync(outDir, { recursive: true });
  writeFileSync(resolve(outDir, 'codec-roundtrip.json'), `${JSON.stringify(report, null, 2)}\n`);
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  if (!roundTripOk || !rejectOk) {
    process.exit(1);
  }
}

main();
