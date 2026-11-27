/**
 * F7-T02: single-binary tokenizer artifact check.
 *
 * Verifies the official artifacts ship no tokenizer.json, load bpe_encoder.bin
 * from model.weights, and fall back to JSON only with --tokenizer-json.
 */
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { exit } from 'node:process';
import { BpeBinarySerializer } from '../../src/compiler/codegen/bpe-binary.serializer';
import { QWEN35_TOKENIZER } from '../../src/compiler/profiles/qwen35-hybrid.constants';
import { readLmwEntry } from '../../src/compiler/weights/lmw-reader';
import { BpeTokenizer } from '../../src/runtime/tokenizer/bpe.tokenizer';
import { TokenizerLoader } from '../../src/runtime/tokenizer/tokenizer.loader';
import { ArtifactManifestLoader } from '../../src/runtime/worker/artifact-manifest.loader';

const ROOT = resolve(import.meta.dir, '../..');
const OUT = join(ROOT, '.agents/evidences-2/quality/f7-t02-tokenizer');
const SAMPLES = ['Olá, mundo! Ação ção', 'emoji 😀🚀 test', 'def f(x):\n\treturn x  # código'];

function run(args: string[]): { code: number; stderr: string } {
  const proc = Bun.spawnSync(args, { cwd: ROOT, stdio: ['inherit', 'pipe', 'pipe'] });
  return { code: proc.exitCode ?? 1, stderr: proc.stderr.toString() };
}

function reference(manifest: ReturnType<typeof ArtifactManifestLoader.load>): BpeTokenizer {
  const doc = JSON.parse(readFileSync(join(manifest.checkpointDir, 'tokenizer.json'), 'utf8'));
  return new BpeTokenizer(doc, {
    preTokenizerPattern: QWEN35_TOKENIZER.preTokenizerPattern,
    normalizer: 'NFC',
  });
}

function checkArtifact(dir: string, label: string): Record<string, unknown> {
  const manifest = ArtifactManifestLoader.load(dir);
  const ref = reference(manifest);
  const tok = TokenizerLoader.loadFromArtifact(manifest);
  const mismatches = SAMPLES.filter(
    (text) => JSON.stringify(ref.encode(text)) !== JSON.stringify(tok.encode(text)),
  ).length;
  return {
    label,
    tokenizer: manifest.tokenizer,
    jsonAsset: existsSync(join(dir, 'tokenizer/tokenizer.json')),
    bpeEntry: manifest.tokenizer.entry ?? null,
    mismatches,
  };
}

async function main(): Promise<void> {
  const work = mkdtempSync(join(tmpdir(), 'llm-inner-tokenizer-'));
  try {
    const official = ['qwen3.8-27b', 'qwen3.5-0.8b'].map((slug) =>
      checkArtifact(join(ROOT, 'artifacts', slug), slug),
    );
    const bundle = join(ROOT, 'artifacts/qwen3.8-27b/model.weights');
    const bpe = readLmwEntry(bundle, 'bpe_encoder.bin');
    const checkpoint = join(ROOT, 'checkpoints/Qwen3.8-27B-original/tokenizer.json');
    const v3 = BpeBinarySerializer.serialize(
      JSON.parse(readFileSync(checkpoint, 'utf8')),
      'chatml',
      QWEN35_TOKENIZER,
    );
    const fallbackDir = join(work, 'fallback');
    const emit = run([
      'bun',
      'run',
      'app',
      'compiler',
      'compile',
      `--checkpoint=${join(ROOT, 'checkpoints/Qwen3.5-0.8B')}`,
      '--backend=metal',
      '--layout=split',
      `--out=${fallbackDir}`,
      '--tokenizer-json',
    ]);
    if (emit.code !== 0) {
      throw new Error(`fallback emit failed: ${emit.stderr}`);
    }
    const fallback = checkArtifact(fallbackDir, 'fallback-json');
    const report = {
      schemaVersion: 1,
      generatedAt: new Date().toISOString(),
      official,
      sizes: {
        tokenizerJson: readFileSync(checkpoint).length,
        bpeV2: bpe.length,
        bpeV3: v3.length,
      },
      fallback,
      ok:
        official.every((r) => !(r.jsonAsset as boolean) && r.mismatches === 0) &&
        fallback.jsonAsset === true &&
        fallback.mismatches === 0,
    };
    const { mkdirSync, writeFileSync } = await import('node:fs');
    mkdirSync(OUT, { recursive: true });
    writeFileSync(join(OUT, 'artifact.json'), `${JSON.stringify(report, null, 2)}\n`);
    const rows = [...official, fallback]
      .map((r) => `| ${r.label} | ${r.bpeEntry} | ${r.jsonAsset} | ${r.mismatches} |`)
      .join('\n');
    const { writeFileSync: write } = await import('node:fs');
    write(
      join(OUT, 'README.md'),
      `# F7-T02 tokenizer artifact\n\n${report.ok ? 'PASS' : 'FAIL'}\n\n` +
        '| artifact | entry | tokenizer.json | token mismatches |\n| --- | --- | --- | --- |\n' +
        `${rows}\n\nOfficial artifacts load the single binary from model.weights.\n`,
    );
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    if (!report.ok) {
      process.exit(1);
    }
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
