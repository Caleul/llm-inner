/**
 * F7-T02 tokenizer parity: C scanner vs TypeScript for Qwen2/Llama3 plans.
 *
 * Usage: bun run scripts/tokenizer/parity.ts [--checkpoint=<dir>] [--artifact=<dir>] [--out=<dir>]
 */
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { exit } from 'node:process';
import { BpeBinarySerializer } from '../../src/compiler/codegen/bpe-binary.serializer';
import { QWEN35_TOKENIZER } from '../../src/compiler/profiles/qwen35-hybrid.constants';
import { readLmwEntry } from '../../src/compiler/weights/lmw-reader';
import { BpeTokenizer } from '../../src/runtime/tokenizer/bpe.tokenizer';
import { BpeBinaryLoader } from '../../src/runtime/tokenizer/bpe-binary.loader';
import { HfTokenizerJson, NormalizerId } from '../../src/runtime/tokenizer/tokenizer.types';
import { LLAMA3_PRE_TOKENIZER, QWEN2_PRE_TOKENIZER } from '../../src/shared/tokenizer-patterns';

const ROOT = resolve(import.meta.dir, '../..');
const EVAL_DIR = join(ROOT, '.agents/evidences-2/quality/f7-t02-tokenizer');

interface Case {
  readonly name: string;
  readonly text: string;
}

const FIXED: readonly Case[] = [
  { name: 'pt-acentos', text: 'Olá, mundo! Ação, coração, pão, João e Conceição.' },
  { name: 'emoji', text: 'emoji 😀🚀 test 🧑‍💻 🇧🇷 fim' },
  { name: 'code', text: 'def foo(x):\n    return x + 1  # código\n\nclass A:\n\tpass' },
  { name: 'spaces', text: '  multiple   spaces\n\nnew line\n  ' },
  { name: 'cjk', text: '中文分词测试，日本語のテキスト。한국어' },
  { name: 'marks', text: 'e\u0301 vs é, a\u0308, n\u0303' },
  { name: 'numbers', text: '123 4567 89 0x1F 3.1415 -42' },
  { name: 'punct', text: '"quotes" (parens) [brackets] {braces} ... !?;:' },
];

const POOL = [
  ...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
  ' ',
  ' ',
  '\n',
  '\t',
  'áéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ',
  '中文日本語한국어',
  '😀🚀🧑‍💻🇧🇷',
  "'s't're've'm'll'd",
  '.,;:!?()[]{}<>/\\|-_=+*&^%$#@~`"',
  '\u0301\u0308\u0303',
];

function randomCases(count: number): Case[] {
  let seed = 0x12345678;
  const next = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const out: Case[] = [];
  for (let i = 0; i < count; i += 1) {
    const len = 1 + Math.floor(next() * 60);
    let text = '';
    for (let k = 0; k < len; k += 1) {
      text += POOL[Math.floor(next() * POOL.length)] ?? '';
    }
    out.push({ name: `fuzz-${i}`, text });
  }
  return out;
}

function readOption(argv: readonly string[], name: string): string | undefined {
  const token = argv.find((a) => a.startsWith(`--${name}=`));
  return token?.slice(name.length + 3);
}

function jsonTokenizer(path: string, pattern: string, normalizer: NormalizerId): BpeTokenizer {
  const doc = JSON.parse(readFileSync(path, 'utf8')) as HfTokenizerJson;
  return new BpeTokenizer(doc, { preTokenizerPattern: pattern, normalizer });
}

function compileHarness(dir: string): string {
  const out = join(dir, 'bpe_dump');
  const templates = join(ROOT, 'src/compiler/codegen/templates');
  const proc = Bun.spawnSync([
    'clang',
    '-fobjc-arc',
    '-O1',
    '-framework',
    'Foundation',
    '-framework',
    'CoreFoundation',
    `-I${join(templates, 'engine')}`,
    join(ROOT, 'test/native/bpe_tokenizer_dump.m'),
    join(templates, 'engine/bpe_tokenizer.m'),
    '-o',
    out,
  ]);
  if (proc.exitCode !== 0) {
    throw new Error(`harness compile failed: ${proc.stderr.toString()}`);
  }
  return out;
}

function runC(bin: string, bpe: string, texts: readonly string[]): number[][] {
  const proc = Bun.spawnSync([bin, bpe, ...texts], { maxBuffer: 64 * 1024 * 1024 });
  if (proc.exitCode !== 0) {
    throw new Error(`C harness failed: ${proc.stderr.toString()}`);
  }
  return proc.stdout
    .toString()
    .trimEnd()
    .split('\n')
    .map((line) => (line ? line.split(',').map(Number) : []));
}

function compare(
  label: string,
  expected: readonly number[][],
  actual: readonly number[][],
  texts: readonly string[],
): number {
  let bad = 0;
  for (let i = 0; i < expected.length; i += 1) {
    if (JSON.stringify(expected[i]) !== JSON.stringify(actual[i])) {
      bad += 1;
      if (bad <= 3) {
        process.stderr.write(
          `${label} mismatch #${i} text=${JSON.stringify(texts[i])}\n` +
            `  exp=${JSON.stringify(expected[i])}\n  got=${JSON.stringify(actual[i])}\n`,
        );
      }
    }
  }
  return bad;
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const checkpoint = resolve(readOption(argv, 'checkpoint') ?? 'checkpoints/Qwen3.8-27B-original');
  const artifact = resolve(readOption(argv, 'artifact') ?? 'artifacts/qwen3.8-27b');
  const evalDir = resolve(readOption(argv, 'out') ?? EVAL_DIR);
  const tokenizerPath = join(checkpoint, 'tokenizer.json');
  const work = mkdtempSync(join(tmpdir(), 'llm-inner-bpe-'));
  try {
    const qwenBin = BpeBinarySerializer.serialize(
      JSON.parse(readFileSync(tokenizerPath, 'utf8')) as HfTokenizerJson,
      'chatml',
      QWEN35_TOKENIZER,
    );
    const llamaSpec = {
      kind: 'hf-bpe' as const,
      preTokenizerId: 'llama3' as const,
      preTokenizerPattern: LLAMA3_PRE_TOKENIZER,
      normalizer: 'none' as const,
      byteFallback: true,
    };
    const llamaBin = BpeBinarySerializer.serialize(
      JSON.parse(readFileSync(tokenizerPath, 'utf8')) as HfTokenizerJson,
      'llama3',
      llamaSpec,
    );
    const qwenPath = join(work, 'qwen_v3.bin');
    const llamaPath = join(work, 'llama3_plan.bin');
    writeFileSync(qwenPath, qwenBin);
    writeFileSync(llamaPath, llamaBin);
    const official = readLmwEntry(join(artifact, 'model.weights'), 'bpe_encoder.bin');
    const officialPath = join(work, 'official_v2.bin');
    writeFileSync(officialPath, official);
    const bin = compileHarness(work);
    const cases = [...FIXED, ...randomCases(200)];
    const texts = cases.map((c) => c.text);

    const qwenJson = jsonTokenizer(tokenizerPath, QWEN2_PRE_TOKENIZER, 'NFC');
    const qwenBinary = BpeBinaryLoader.loadFromBuffer(qwenBin);
    const llamaJson = jsonTokenizer(tokenizerPath, LLAMA3_PRE_TOKENIZER, 'none');
    const llamaBinary = BpeBinaryLoader.loadFromBuffer(llamaBin);
    const officialBinary = BpeBinaryLoader.loadFromBuffer(official);

    const expectedQwen = texts.map((t) => qwenJson.encode(t));
    const expectedLlama = texts.map((t) => llamaJson.encode(t));
    const result = {
      schemaVersion: 1,
      generatedAt: new Date().toISOString(),
      checkpoint,
      artifact,
      cases: cases.length,
      sizes: {
        tokenizerJson: readFileSync(tokenizerPath).length,
        qwenV3: qwenBin.length,
        officialV2: official.length,
      },
      qwen: {
        tsBinaryVsJson: compare(
          'qwen bin/json',
          expectedQwen,
          texts.map((t) => qwenBinary.encode(t)),
          texts,
        ),
        cVsJson: compare('qwen C/json', expectedQwen, runC(bin, qwenPath, texts), texts),
      },
      llama3: {
        tsBinaryVsJson: compare(
          'llama bin/json',
          expectedLlama,
          texts.map((t) => llamaBinary.encode(t)),
          texts,
        ),
        cVsJson: compare('llama C/json', expectedLlama, runC(bin, llamaPath, texts), texts),
      },
      officialV2: {
        tsBinaryVsJson: compare(
          'official bin/json',
          expectedQwen,
          texts.map((t) => officialBinary.encode(t)),
          texts,
        ),
        cVsJson: compare('official C/json', expectedQwen, runC(bin, officialPath, texts), texts),
      },
    };
    mkdirSync(evalDir, { recursive: true });
    writeFileSync(join(evalDir, 'parity.json'), `${JSON.stringify(result, null, 2)}\n`);
    const ok =
      Object.values(result.qwen).every((v) => v === 0) &&
      Object.values(result.llama3).every((v) => v === 0) &&
      Object.values(result.officialV2).every((v) => v === 0);
    writeFileSync(
      join(evalDir, 'parity.md'),
      `# F7-T02 tokenizer parity\n\n${ok ? 'PASS' : 'FAIL'} (${cases.length} cases)\n\n` +
        `\`\`\`json\n${JSON.stringify(result, null, 2)}\n\`\`\`\n`,
    );
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
    if (!ok) {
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
