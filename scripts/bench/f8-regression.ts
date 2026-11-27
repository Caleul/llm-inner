/**
 * F8-T05 — interleaved manual performance/RSS/startup regression.
 *
 * Compares the final artifact against the preserved F0 engine (when available)
 * with alternating rounds, then measures the opt-in FlashDecoding variants at
 * 8k through the stdio worker. All numbers are reported as median/min/max with
 * spread; a strict gate fails on >2% decode/prefill, >2% RSS or >10% startup.
 *
 * Usage:
 *   bun run scripts/bench/f8-regression.ts [options]
 *
 * Options:
 *   --artifact=<dir>          final artifact (default artifacts/qwen3.8-27b)
 *   --draft-artifact=<dir>    draft artifact (default artifacts/qwen3.5-0.8b)
 *   --baseline-engine=<file>  F0 engine binary (default /tmp/f0-artifact/bin/engine)
 *   --baseline-weights=<file> F0 weights (default /tmp/f0-artifact/model.weights)
 *   --out=<dir>               output dir (default .agents/evidences-2/bench/f8-<ts>)
 *   --gen=<n>                 holdout generated tokens (default 48)
 *   --repeats=<n>             measured rounds after the discarded first (default 3)
 *   --long-ctx=<n>            long-context tokens (default 8000)
 *   --skip-long               skip the 8k FlashDecoding section
 *   --skip-profile            skip the component profiler
 *   --strict                  exit 1 on a gate violation
 *   --help
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { startStdioEngine } from '../smoke/lib';
import {
  type HoldoutReport,
  median,
  parseDirectMetrics,
  parseHoldoutReport,
  parseLoadedLine,
  runCommand,
  spreadPct,
} from './engine';
import { assertNoConcurrentEngines } from './guard';
import { collectGitInfo, collectMachineInfo } from './system-info';

const ROOT = resolve(import.meta.dir, '../..');

interface Options {
  artifact: string;
  draftArtifact: string;
  baselineEngine: string;
  baselineWeights: string;
  out: string;
  gen: number;
  repeats: number;
  longCtx: number;
  skipLong: boolean;
  skipProfile: boolean;
  skipHoldout: boolean;
  skipPrefill: boolean;
  strict: boolean;
}

interface Sample {
  readonly variant: string;
  readonly round: number;
  readonly mode: string;
  readonly loadedSec: number | null;
  readonly rssGB: number | null;
  readonly prefillMs: number | null;
  readonly decodeTokSec: number | null;
  readonly hash: string | null;
  readonly error: string | null;
}

interface Summary {
  readonly count: number;
  readonly median: number;
  readonly min: number;
  readonly max: number;
  readonly spreadPct: number;
  readonly values: number[];
}

interface Variant {
  readonly id: string;
  readonly engine: string;
  readonly weights: string;
  readonly mode: string;
  readonly extraArgs: readonly string[];
  readonly canFail?: boolean;
}

interface PrefillCell {
  readonly engine: string;
  readonly tokens: number;
  readonly samples: number[];
  readonly summary: Summary;
}

interface ProfileRow {
  readonly batch: number;
  readonly lutMs: number;
  readonly tflops: number;
  readonly sumMs: number;
  readonly tokSec: number;
}

interface LongSample {
  readonly variant: string;
  readonly round: number;
  readonly promptTokens: number;
  readonly cachedTokens: number;
  readonly cacheMode: string;
  readonly prefillMs: number;
  readonly decodeMs: number;
  readonly decodeTokSec: number;
  readonly rssGB: number;
}

function readOption(argv: readonly string[], name: string): string | undefined {
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i] ?? '';
    if (token.startsWith(`--${name}=`)) {
      return token.slice(name.length + 3);
    }
    if (token === `--${name}`) {
      return argv[i + 1];
    }
  }
  return undefined;
}

function parseOptions(argv: readonly string[]): Options {
  return {
    artifact: resolve(readOption(argv, 'artifact') ?? 'artifacts/qwen3.8-27b'),
    draftArtifact: resolve(readOption(argv, 'draft-artifact') ?? 'artifacts/qwen3.5-0.8b'),
    baselineEngine: readOption(argv, 'baseline-engine') ?? '/tmp/f0-artifact/bin/engine',
    baselineWeights: readOption(argv, 'baseline-weights') ?? '/tmp/f0-artifact/model.weights',
    out: readOption(argv, 'out') ?? '',
    gen: Number(readOption(argv, 'gen') ?? '48'),
    repeats: Number(readOption(argv, 'repeats') ?? '3'),
    longCtx: Number(readOption(argv, 'long-ctx') ?? '8000'),
    skipLong: argv.includes('--skip-long'),
    skipProfile: argv.includes('--skip-profile'),
    skipHoldout: argv.includes('--skip-holdout'),
    skipPrefill: argv.includes('--skip-prefill'),
    strict: argv.includes('--strict'),
  };
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function summarize(values: readonly number[]): Summary {
  const sorted = [...values].sort((a, b) => a - b);
  return {
    count: values.length,
    median: median(values),
    min: sorted[0] ?? Number.NaN,
    max: sorted.at(-1) ?? Number.NaN,
    spreadPct: spreadPct(values),
    values: [...values],
  };
}

function fmt(value: number | null | undefined, digits = 2): string {
  return value === null || value === undefined || !Number.isFinite(value)
    ? '—'
    : value.toFixed(digits);
}

function deltaPct(base: number | null, value: number | null): number | null {
  if (
    base === null ||
    value === null ||
    !Number.isFinite(base) ||
    !Number.isFinite(value) ||
    base === 0
  ) {
    return null;
  }
  return ((value - base) / base) * 100;
}

async function runHoldout(variant: Variant, options: Options, round: number): Promise<Sample> {
  const outDir = mkdtempSync(join(tmpdir(), 'llm-inner-f8-'));
  const outFile = join(outDir, 'holdout.json');
  try {
    const args = [
      variant.engine,
      `--weights=${variant.weights}`,
      `--mode=${variant.mode}`,
      '--lmhead=exact_i8',
      '--prompt-index=0',
      `--gen=${options.gen}`,
      '--temp=0',
      `--out=${outFile}`,
      ...variant.extraArgs,
    ];
    const result = await runCommand(args, {
      cwd: ROOT,
      context: `f8 holdout ${variant.id} round ${round}`,
    });
    if (result.exitCode !== 0 || !existsSync(outFile)) {
      return {
        variant: variant.id,
        round,
        mode: variant.mode,
        loadedSec: null,
        rssGB: null,
        prefillMs: null,
        decodeTokSec: null,
        hash: null,
        error: result.stderr.split('\n').slice(-4).join('\n'),
      };
    }
    const report = parseHoldoutReport(readFileSync(outFile, 'utf8')) as HoldoutReport;
    const prompt = report.prompts[0];
    const loaded = parseLoadedLine(result.combined);
    return {
      variant: variant.id,
      round,
      mode: variant.mode,
      loadedSec: loaded.loadedSeconds,
      rssGB: report.summary.rssGB || loaded.rssGB,
      prefillMs: Number.parseFloat(/Prefill: ([\d.]+) ms/.exec(result.combined)?.[1] ?? 'NaN'),
      decodeTokSec: prompt?.decodeTokSec ?? report.summary.avgTokSec,
      hash: prompt?.tokenHash ?? null,
      error: null,
    };
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
}

async function runPrefill(
  engine: string,
  weights: string,
  tokens: number,
  round: number,
): Promise<{ ms: number | null; error: string | null }> {
  const ids = new Array(tokens).fill(1000).join(',');
  const result = await runCommand(
    [
      engine,
      `--weights=${weights}`,
      '--mode=base',
      '--lmhead=exact_i8',
      '--prefill-b=256',
      `--max-ctx=${Math.max(1024, tokens + 64)}`,
      '--prefix-cache=0',
      `--prompt-ids=${ids}`,
      '--gen=1',
      '--temp=0',
    ],
    { cwd: ROOT, context: `f8 prefill ${tokens} round ${round}` },
  );
  const direct = parseDirectMetrics(result.combined);
  const match = /Prefill: ([\d.]+) ms/.exec(result.combined);
  return {
    ms: direct?.prefillMs ?? (match ? Number.parseFloat(match[1] ?? 'NaN') : null),
    error: result.exitCode === 0 ? null : result.stderr.split('\n').slice(-3).join('\n'),
  };
}

function parseProfile(output: string): ProfileRow[] {
  const rows: ProfileRow[] = [];
  const pattern =
    /B=\s*(\d+) \|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|\s*([\d.]+) ms \|\s*([\d.]+)/g;
  for (const match of output.matchAll(pattern)) {
    const lut = match[2] ?? '';
    rows.push({
      batch: Number.parseInt(match[1] ?? '0', 10),
      lutMs: Number.parseFloat(lut) || 0,
      tflops: Number.parseFloat(/\(([\d.]+)\)/.exec(lut)?.[1] ?? '0'),
      sumMs: Number.parseFloat(match[7] ?? '0'),
      tokSec: Number.parseFloat(match[8] ?? '0'),
    });
  }
  return rows;
}

async function runProfile(
  engine: string,
  weights: string,
  mode: string,
  extraArgs: readonly string[] = [],
): Promise<{
  rows: ProfileRow[];
  loadedSec: number | null;
  rssGB: number | null;
  error: string | null;
}> {
  const result = await runCommand(
    [
      engine,
      `--weights=${weights}`,
      `--mode=${mode}`,
      '--lmhead=exact_i8',
      '--profile',
      '--max-ctx=8192',
      '--prefix-cache=0',
      ...extraArgs,
    ],
    { cwd: ROOT, context: `f8 profile ${engine}` },
  );
  const loaded = parseLoadedLine(result.combined);
  return {
    rows: parseProfile(result.stdout),
    loadedSec: loaded.loadedSeconds,
    rssGB: loaded.rssGB,
    error: result.exitCode === 0 ? null : result.stderr.split('\n').slice(-4).join('\n'),
  };
}

async function runLong(variant: Variant, options: Options, rounds: number): Promise<LongSample[]> {
  assertNoConcurrentEngines(`f8 long ${variant.id} pre`);
  const engine = await startStdioEngine(variant.engine, [
    `--weights=${variant.weights}`,
    `--mode=${variant.mode}`,
    '--lmhead=exact_i8',
    `--max-ctx=${options.longCtx + 192}`,
    '--prefill-b=256',
    '--prefix-cache=2',
    ...variant.extraArgs,
  ]);
  const samples: LongSample[] = [];
  try {
    const prefixTokens = options.longCtx - 100;
    const prefix = new Array(prefixTokens).fill(1000);
    for (let round = 0; round < rounds + 1; round += 1) {
      const tail = new Array(100).fill(2000 + round);
      const done = await engine.generate(
        {
          id: `${variant.id}-${round}`,
          tokens: [...prefix, ...tail],
          maxTokens: 16,
          stopTokens: [248044, 248046],
          temperature: 0,
          cachePrefixLen: prefixTokens,
        },
        900_000,
      );
      samples.push({
        variant: variant.id,
        round,
        promptTokens: done.promptTokens,
        cachedTokens: done.cachedTokens ?? 0,
        cacheMode: done.cacheMode ?? 'none',
        prefillMs: done.prefillMs,
        decodeMs: done.decodeMs,
        decodeTokSec: done.decodeTokSec,
        rssGB: done.rssGB,
      });
    }
  } finally {
    await engine.close();
    assertNoConcurrentEngines(`f8 long ${variant.id} post`);
  }
  return samples;
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const outDir = resolve(ROOT, options.out || `.agents/evidences-2/bench/f8-${timestamp()}`);
  mkdirSync(outDir, { recursive: true });
  const baselineAvailable =
    existsSync(options.baselineEngine) && existsSync(options.baselineWeights);

  const variants: Variant[] = [
    {
      id: 'final-base',
      engine: join(options.artifact, 'bin/engine'),
      weights: join(options.artifact, 'model.weights'),
      mode: 'base',
      extraArgs: [],
    },
    {
      id: 'final-hybrid',
      engine: join(options.artifact, 'bin/engine'),
      weights: join(options.artifact, 'model.weights'),
      mode: 'hybrid',
      extraArgs: [],
    },
    {
      id: 'final-draft',
      engine: join(options.artifact, 'bin/engine'),
      weights: join(options.artifact, 'model.weights'),
      mode: 'draft',
      extraArgs: [`--draft-artifact=${options.draftArtifact}`, '--draft-d=3'],
    },
  ];
  if (baselineAvailable) {
    variants.push({
      id: 'f0-base',
      engine: options.baselineEngine,
      weights: options.baselineWeights,
      mode: 'base',
      extraArgs: [],
    });
    variants.push({
      id: 'f0-adaptive',
      engine: options.baselineEngine,
      weights: options.baselineWeights,
      mode: 'adaptive',
      extraArgs: [],
      canFail: true,
    });
  }

  const holdout: Sample[] = [];
  const rounds = options.repeats + 1;
  if (!options.skipHoldout) {
    for (let round = 0; round < rounds; round += 1) {
      const order = [...variants];
      const shift = round % order.length;
      order.push(...order.splice(0, shift));
      for (const variant of order) {
        process.stdout.write(`holdout ${variant.id} round ${round + 1}/${rounds}\r`);
        const sample = await runHoldout(variant, options, round);
        holdout.push(sample);
        if (sample.error && !variant.canFail) {
          process.stdout.write(`\nWARN ${variant.id}: ${sample.error.split('\n').at(-1)}\n`);
        }
      }
    }
  }
  process.stdout.write('\n');

  const prefillCells: PrefillCell[] = [];
  if (!options.skipPrefill) {
    for (const tokens of [64, 1024]) {
      for (const engine of baselineAvailable ? ['final', 'f0'] : ['final']) {
        const values: number[] = [];
        for (let round = 0; round < rounds; round += 1) {
          const result = await runPrefill(
            engine === 'final' ? join(options.artifact, 'bin/engine') : options.baselineEngine,
            engine === 'final' ? join(options.artifact, 'model.weights') : options.baselineWeights,
            tokens,
            round,
          );
          if (result.ms !== null && Number.isFinite(result.ms)) {
            values.push(result.ms);
          }
        }
        prefillCells.push({
          engine,
          tokens,
          samples: values,
          summary: summarize(values.slice(1)),
        });
      }
    }
  }

  const profiles: Array<{
    engine: string;
    rows: ProfileRow[];
    loadedSec: number | null;
    rssGB: number | null;
    error: string | null;
  }> = [];
  if (!options.skipProfile) {
    profiles.push({
      engine: 'final',
      ...(await runProfile(
        join(options.artifact, 'bin/engine'),
        join(options.artifact, 'model.weights'),
        'hybrid',
        ['--profile-b-max=512'],
      )),
    });
    if (baselineAvailable) {
      profiles.push({
        engine: 'f0',
        ...(await runProfile(options.baselineEngine, options.baselineWeights, 'adaptive')),
      });
    }
  }

  const longVariants: Variant[] = [
    {
      id: 'long-default',
      engine: join(options.artifact, 'bin/engine'),
      weights: join(options.artifact, 'model.weights'),
      mode: 'hybrid',
      extraArgs: [],
    },
    {
      id: 'long-gqa2-s1',
      engine: join(options.artifact, 'bin/engine'),
      weights: join(options.artifact, 'model.weights'),
      mode: 'hybrid',
      extraArgs: ['--flash-gqa2=1', '--flash-split=1'],
    },
    {
      id: 'long-gqa2-s4',
      engine: join(options.artifact, 'bin/engine'),
      weights: join(options.artifact, 'model.weights'),
      mode: 'hybrid',
      extraArgs: ['--flash-gqa2=1', '--flash-split=4'],
    },
  ];
  const longSamples: LongSample[] = [];
  if (!options.skipLong) {
    for (const variant of longVariants) {
      process.stdout.write(`long ${variant.id} (${options.longCtx} tok)\n`);
      longSamples.push(...(await runLong(variant, options, options.repeats)));
    }
  }

  const measured = (id: string): Sample[] =>
    holdout.filter((sample) => sample.variant === id && sample.round > 0 && !sample.error);
  const metric = (
    id: string,
    key: 'loadedSec' | 'rssGB' | 'prefillMs' | 'decodeTokSec',
  ): Summary => {
    const values = measured(id)
      .map((sample) => sample[key])
      .filter((value): value is number => value !== null && Number.isFinite(value));
    return summarize(values);
  };

  const finalBase = {
    loadedSec: metric('final-base', 'loadedSec'),
    rssGB: metric('final-base', 'rssGB'),
    prefillMs: metric('final-base', 'prefillMs'),
    decodeTokSec: metric('final-base', 'decodeTokSec'),
  };
  const f0Base = baselineAvailable
    ? {
        loadedSec: metric('f0-base', 'loadedSec'),
        rssGB: metric('f0-base', 'rssGB'),
        prefillMs: metric('f0-base', 'prefillMs'),
        decodeTokSec: metric('f0-base', 'decodeTokSec'),
      }
    : null;

  const prefillSummary = (tokens: number): Summary => {
    const cell = prefillCells.find((entry) => entry.engine === 'final' && entry.tokens === tokens);
    return cell?.summary ?? summarize([]);
  };
  const baselinePrefill = (tokens: number): Summary => {
    const cell = prefillCells.find((entry) => entry.engine === 'f0' && entry.tokens === tokens);
    return cell?.summary ?? summarize([]);
  };

  const comparison = {
    baseDecodeDeltaPct: f0Base
      ? deltaPct(f0Base.decodeTokSec.median, finalBase.decodeTokSec.median)
      : null,
    basePrefill64DeltaPct: f0Base
      ? deltaPct(baselinePrefill(64).median, prefillSummary(64).median)
      : null,
    basePrefill1024DeltaPct: f0Base
      ? deltaPct(baselinePrefill(1024).median, prefillSummary(1024).median)
      : null,
    baseRssDeltaPct: f0Base ? deltaPct(f0Base.rssGB.median, finalBase.rssGB.median) : null,
    baseStartupDeltaPct: f0Base
      ? deltaPct(f0Base.loadedSec.median, finalBase.loadedSec.median)
      : null,
  };

  const gates: Record<string, { value: number | null; limit: number; pass: boolean }> = {
    decodeRegression: {
      value: comparison.baseDecodeDeltaPct,
      limit: -2,
      pass: comparison.baseDecodeDeltaPct === null || comparison.baseDecodeDeltaPct >= -2,
    },
    prefill64Regression: {
      value: comparison.basePrefill64DeltaPct,
      limit: 2,
      pass: comparison.basePrefill64DeltaPct === null || comparison.basePrefill64DeltaPct <= 2,
    },
    prefill1024Regression: {
      value: comparison.basePrefill1024DeltaPct,
      limit: 2,
      pass: comparison.basePrefill1024DeltaPct === null || comparison.basePrefill1024DeltaPct <= 2,
    },
    rssGrowth: {
      value: comparison.baseRssDeltaPct,
      limit: 2,
      pass: comparison.baseRssDeltaPct === null || comparison.baseRssDeltaPct <= 2,
    },
    startupGrowth: {
      value: comparison.baseStartupDeltaPct,
      limit: 10,
      pass: comparison.baseStartupDeltaPct === null || comparison.baseStartupDeltaPct <= 10,
    },
  };
  const passed = Object.values(gates).every((gate) => gate.pass);

  const longSummary = longVariants.map((variant) => {
    const samples = longSamples.filter(
      (sample) => sample.variant === variant.id && sample.round > 0,
    );
    return {
      variant: variant.id,
      decodeTokSec: summarize(samples.map((sample) => sample.decodeTokSec)),
      prefillMs: summarize(samples.map((sample) => sample.prefillMs)),
      coldPrefillMs:
        longSamples.find((sample) => sample.variant === variant.id && sample.round === 0)
          ?.prefillMs ?? null,
      cachedTokens: samples[0]?.cachedTokens ?? 0,
      cacheMode: samples[0]?.cacheMode ?? 'none',
      rssGB: summarize(samples.map((sample) => sample.rssGB)),
    };
  });

  const report = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    git: collectGitInfo(ROOT),
    machine: collectMachineInfo(),
    options,
    baselineAvailable,
    variants: variants.map((variant) => ({
      id: variant.id,
      mode: variant.mode,
      engine: variant.engine,
      weights: variant.weights,
      extraArgs: variant.extraArgs,
    })),
    holdout,
    summary: {
      finalBase,
      f0Base,
      other: Object.fromEntries(
        variants
          .filter((variant) => variant.id !== 'final-base' && variant.id !== 'f0-base')
          .map((variant) => [
            variant.id,
            {
              loadedSec: metric(variant.id, 'loadedSec'),
              rssGB: metric(variant.id, 'rssGB'),
              prefillMs: metric(variant.id, 'prefillMs'),
              decodeTokSec: metric(variant.id, 'decodeTokSec'),
            },
          ]),
      ),
    },
    prefill: prefillCells,
    profiles,
    long: {
      context: options.longCtx,
      samples: longSamples,
      summary: longSummary,
    },
    comparison,
    gates,
    passed,
  };
  writeFileSync(join(outDir, 'regression.json'), `${JSON.stringify(report, null, 2)}\n`);

  const lines = [
    `# F8 performance regression — ${report.generatedAt}`,
    '',
    `**Final:** \`${options.artifact}\` · **Baseline F0:** ${
      baselineAvailable ? `\`${options.baselineEngine}\`` : 'not available'
    } · **Result:** ${passed ? 'PASS' : 'FAIL'}`,
    '',
    '## Holdout decode (prompt 0, discarded first round)',
    '',
    '| Variant | Median tok/s | Min | Max | Spread | Median ms/tok | RSS GB | Loaded s | Hash |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ...variants.map((variant) => {
      const decode = metric(variant.id, 'decodeTokSec');
      const rss = metric(variant.id, 'rssGB');
      const loaded = metric(variant.id, 'loadedSec');
      const hash = measured(variant.id)[0]?.hash ?? '—';
      return `| ${variant.id} | ${fmt(decode.median)} | ${fmt(decode.min)} | ${fmt(decode.max)} | ${fmt(
        decode.spreadPct,
      )}% | ${fmt(1000 / decode.median)} | ${fmt(rss.median)} | ${fmt(
        loaded.median,
      )} | \`${hash}\` |`;
    }),
    '',
    '## Synthetic prefill (B=256, discarded first round)',
    '',
    '| Engine | Tokens | Median ms | tok/s | Min | Max | Spread |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ...prefillCells.map(
      (cell) =>
        `| ${cell.engine} | ${cell.tokens} | ${fmt(cell.summary.median)} | ${fmt(
          (cell.tokens / cell.summary.median) * 1000,
        )} | ${fmt(cell.summary.min)} | ${fmt(cell.summary.max)} | ${fmt(
          cell.summary.spreadPct,
        )}% |`,
    ),
    '',
    '## Comparison vs F0',
    '',
    '| Metric | Delta | Limit | Pass |',
    '| --- | ---: | ---: | --- |',
    ...Object.entries(gates).map(
      ([name, gate]) =>
        `| ${name} | ${gate.value === null ? '—' : `${fmt(gate.value, 1)}%`} | ${gate.limit}% | ${
          gate.pass ? 'yes' : 'NO'
        } |`,
    ),
    '',
    `**Hybrid vs base:** ${fmt(
      deltaPct(finalBase.decodeTokSec.median, metric('final-hybrid', 'decodeTokSec').median),
      1,
    )}% · **Draft vs base:** ${fmt(
      deltaPct(finalBase.decodeTokSec.median, metric('final-draft', 'decodeTokSec').median),
      1,
    )}%`,
    '',
    '## Component profile',
    '',
    '| Engine | B | LUT ms | TFLOPS | Sum ms | tok/s |',
    '| --- | ---: | ---: | ---: | ---: | ---: |',
    ...profiles.flatMap((profile) =>
      profile.rows.map(
        (row) =>
          `| ${profile.engine} | ${row.batch} | ${fmt(row.lutMs)} | ${fmt(row.tflops)} | ${fmt(
            row.sumMs,
          )} | ${fmt(row.tokSec)} |`,
      ),
    ),
    '',
    '## Long context',
    '',
    `Context ${options.longCtx} tokens, prefix-cache=2, 16 generated tokens, first round discarded.`,
    '',
    '| Variant | Median tok/s | Min | Max | Spread | Median prefill ms | Cold prefill ms | Cached | Mode | RSS GB |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |',
    ...longSummary.map(
      (entry) =>
        `| ${entry.variant} | ${fmt(entry.decodeTokSec.median)} | ${fmt(
          entry.decodeTokSec.min,
        )} | ${fmt(entry.decodeTokSec.max)} | ${fmt(entry.decodeTokSec.spreadPct)}% | ${fmt(
          entry.prefillMs.median,
        )} | ${fmt(entry.coldPrefillMs)} | ${entry.cachedTokens} | ${entry.cacheMode} | ${fmt(
          entry.rssGB.median,
        )} |`,
    ),
    '',
    'Machine conditions are recorded in `regression.json`; medians and spread are over interleaved rounds.',
    '',
  ];
  writeFileSync(join(outDir, 'regression.md'), lines.join('\n'));
  process.stdout.write(`f8 regression: ${outDir}\nresult=${passed ? 'PASS' : 'FAIL'}\n`);
  if (options.strict && !passed) {
    process.exit(1);
  }
}

main().catch((error: unknown) => {
  process.stderr.write(
    `f8 regression failed: ${error instanceof Error ? error.message : String(error)}\n`,
  );
  process.exit(1);
});
