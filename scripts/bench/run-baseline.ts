/**
 * Reproducible baseline harness for a compiled llm-inner artifact.
 *
 * Usage:
 *   bun run scripts/bench/run-baseline.ts [options]
 *
 * Options:
 *   --artifact=<dir>         artifact with bin/engine (default artifacts/qwen3.8-27b)
 *   --draft-artifact=<dir>   external draft artifact (default artifacts/qwen3.5-0.8b)
 *   --out=<dir>              output directory (default .agents/evidences-2/bench/<timestamp>)
 *   --modes=a,b,c            holdout modes (default all engine modes)
 *   --prompts=0,1,2          holdout prompt indices
 *   --gen=<n>                generated tokens per holdout prompt (default 96)
 *   --repeats=<n>            measured repetitions (default 3; first run is warmup)
 *   --warmup=<n>             discarded runs before measuring (default 1)
 *   --prefill-lengths=64,..  synthetic prefill lengths (default 64,256,1024)
 *   --prefill-bs=16,..       prefill batch sizes (default 16,64,256,512)
 *   --skip-profile           skip the --profile component table
 *   --skip-prefill           skip prefill measurements
 *   --skip-holdout           skip decode/holdout measurements
 *   --skip-trace             skip CPU/GPU trace measurements
 *   --trace-modes=base,..    modes for the trace section (default base,adaptive,draft)
 *   --trace-gen=<n>          generated tokens for trace runs (default 32)
 *   --compare-to=<run.json>  compare medians with a previous run
 *   --quick                  smoke profile: gen=32, repeats=1, one prefill cell, no trace
 *   --help
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import {
  type EngineMetrics,
  type HoldoutPromptReport,
  median,
  parseDirectMetrics,
  parseHoldoutReport,
  parseLoadedLine,
  parsePrefillLines,
  runCommand,
  spreadPct,
  type TraceMetrics,
} from './engine';
import { assertNoConcurrentEngines, formatGuardResult } from './guard';
import { collectGitInfo, collectMachineInfo } from './system-info';

const ROOT = resolve(import.meta.dir, '../..');
const ALL_MODES = [
  'base',
  'mtp3',
  'mtp4',
  'adaptive',
  'tree6',
  'tree8',
  'mtp_auto',
  'draft',
  'hybrid',
];

interface Options {
  artifact: string;
  draftArtifact: string;
  out: string;
  modes: string[];
  prompts: number[];
  gen: number;
  repeats: number;
  warmup: number;
  prefillLengths: number[];
  prefillBs: number[];
  skipProfile: boolean;
  skipPrefill: boolean;
  skipHoldout: boolean;
  skipTrace: boolean;
  cold: boolean;
  traceModes: string[];
  traceGen: number;
  compareTo: string | null;
  maxCtx: number;
  prefillCtx: number;
  prefillB: number;
  prefixCache: number;
  profileMaxCtx: number;
}

interface Trial {
  rep: number;
  wallMs: number;
  loadedSeconds: number | null;
  rssGB: number | null;
  metrics: EngineMetrics | null;
  prompt: HoldoutPromptReport | null;
  error: string | null;
}

interface TrialSummary {
  median: number;
  min: number;
  max: number;
  spreadPct: number;
  values: number[];
}

interface PrefillCell {
  kind: 'synthetic' | 'real';
  promptTokens: number;
  prefillB: number;
  trials: Trial[];
  measured: number[];
  summary: TrialSummary;
}

interface HoldoutCell {
  mode: string;
  promptIndex: number;
  promptName: string;
  trials: Trial[];
  measuredTokSec: number[];
  measuredMsPerTok: number[];
  summaryTokSec: TrialSummary;
  summaryMsPerTok: TrialSummary;
  prefillMs: number | null;
  tokenHash: string;
  sampleText: string;
  tokPerStep: number | null;
  mtpAcc: number | null;
  mtpProp: number | null;
  ngAcc: number | null;
  ngProp: number | null;
  spreadPct: number;
}

interface TraceRun {
  mode: string;
  promptIndex: number;
  wallMs: number;
  genTokens: number;
  decodeTokSec: number;
  prefillMs: number;
  prefill: TraceMetrics | null;
  decode: TraceMetrics | null;
  dispatchesPerToken: number | null;
  decodeClosurePct: number | null;
  decodeResidualMs: number | null;
  prefillClosurePct: number | null;
  prefillResidualMs: number | null;
  prefillGpuPct: number | null;
  decodeGpuPct: number | null;
}

interface RunOutput {
  schemaVersion: number;
  generatedAt: string;
  git: ReturnType<typeof collectGitInfo>;
  machine: ReturnType<typeof collectMachineInfo>;
  artifact: {
    path: string;
    weights: string;
    engine: string;
    weightsBytes: number;
    engineBytes: number;
    draftArtifact: string;
    draftAvailable: boolean;
  };
  options: Options;
  concurrency: ReturnType<typeof formatGuardResult>;
  supportedModes: string[];
  engineWarmup: boolean;
  skipped: { stage: string; reason: string }[];
  load: { loadedSeconds: number | null; rssGB: number | null } | null;
  profile: {
    wallMs: number;
    rows: ProfileRow[];
    extras: string[];
    loadedSeconds: number | null;
  } | null;
  prefill: PrefillCell[];
  holdout: HoldoutCell[];
  trace: TraceRun[];
  comparison: ComparisonCell[];
  summary: Record<string, unknown>;
  rawDir: string;
}

interface ProfileRow {
  B: number;
  lut4bMs: number;
  tflops: number;
  deltaNetMs: number;
  flashAttnMs: number;
  normsMs: number;
  exactLmMs: number;
  sumMs: number;
  tokSec: number;
}

interface ComparisonCell {
  stage: 'holdout' | 'prefill';
  key: string;
  previous: number;
  current: number;
  deltaPct: number;
}

function parseOptions(argv: readonly string[]): Options {
  const options: Options = {
    artifact: 'artifacts/qwen3.8-27b',
    draftArtifact: 'artifacts/qwen3.5-0.8b',
    out: '',
    modes: [...ALL_MODES],
    prompts: [0, 1, 2],
    gen: 96,
    repeats: 3,
    warmup: 1,
    prefillLengths: [64, 256, 1024],
    prefillBs: [16, 64, 256, 512],
    skipProfile: false,
    skipPrefill: false,
    skipHoldout: false,
    skipTrace: false,
    cold: false,
    traceModes: ['base', 'adaptive', 'draft'],
    traceGen: 32,
    compareTo: null,
    maxCtx: 2048,
    prefillCtx: 2048,
    prefillB: 256,
    prefixCache: 0,
    profileMaxCtx: 4096,
  };
  const list = (value: string): string[] =>
    value
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean);
  const ints = (value: string): number[] => list(value).map((item) => Number.parseInt(item, 10));
  for (const arg of argv) {
    if (arg === '--help' || arg === '-h') {
      process.stdout.write('See the header of scripts/bench/run-baseline.ts for usage.\n');
      process.exit(0);
    }
    if (!arg.startsWith('--')) {
      continue;
    }
    const eq = arg.indexOf('=');
    const key = eq < 0 ? arg.slice(2) : arg.slice(2, eq);
    const value = eq < 0 ? 'true' : arg.slice(eq + 1);
    switch (key) {
      case 'artifact':
        options.artifact = value;
        break;
      case 'draft-artifact':
        options.draftArtifact = value;
        break;
      case 'out':
        options.out = value;
        break;
      case 'modes':
        options.modes = list(value);
        break;
      case 'prompts':
        options.prompts = ints(value);
        break;
      case 'gen':
        options.gen = Number.parseInt(value, 10);
        break;
      case 'repeats':
        options.repeats = Number.parseInt(value, 10);
        break;
      case 'warmup':
        options.warmup = Number.parseInt(value, 10);
        break;
      case 'prefill-lengths':
        options.prefillLengths = ints(value);
        break;
      case 'prefill-bs':
        options.prefillBs = ints(value);
        break;
      case 'skip-profile':
        options.skipProfile = true;
        break;
      case 'skip-prefill':
        options.skipPrefill = true;
        break;
      case 'skip-holdout':
        options.skipHoldout = true;
        break;
      case 'skip-trace':
        options.skipTrace = true;
        break;
      case 'cold':
        options.cold = true;
        break;
      case 'trace-modes':
        options.traceModes = list(value);
        break;
      case 'trace-gen':
        options.traceGen = Number.parseInt(value, 10);
        break;
      case 'compare-to':
        options.compareTo = value;
        break;
      case 'max-ctx':
        options.maxCtx = Number.parseInt(value, 10);
        break;
      case 'prefill-ctx':
        options.prefillCtx = Number.parseInt(value, 10);
        break;
      case 'prefill-b':
        options.prefillB = Number.parseInt(value, 10);
        break;
      case 'prefix-cache':
        options.prefixCache = Number.parseInt(value, 10);
        break;
      case 'profile-max-ctx':
        options.profileMaxCtx = Number.parseInt(value, 10);
        break;
      case 'quick':
        options.gen = 32;
        options.repeats = 1;
        options.warmup = 1;
        options.prefillLengths = [1024];
        options.prefillBs = [256];
        options.skipProfile = true;
        options.skipTrace = true;
        break;
      default:
        throw new Error(`Unknown option: ${arg}`);
    }
  }
  return options;
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function parseProfile(stdout: string): { rows: ProfileRow[]; extras: string[] } {
  const rows: ProfileRow[] = [];
  const extras: string[] = [];
  const pattern =
    /^\s*B=\s*(\d+)\s*\|\s*([\d.]+) ms \(\s*([\d.]+)\)\s*\|\s*([\d.]+) ms\s*\|\s*([\d.]+) ms\s*\|\s*([\d.]+) ms\s*\|\s*([\d.]+) ms\s*\|\s*([\d.]+) ms\s*\|\s*([\d.]+)\s*$/;
  for (const line of stdout.split('\n')) {
    const match = pattern.exec(line);
    if (match) {
      rows.push({
        B: Number.parseInt(match[1] ?? '0', 10),
        lut4bMs: Number.parseFloat(match[2] ?? '0'),
        tflops: Number.parseFloat(match[3] ?? '0'),
        deltaNetMs: Number.parseFloat(match[4] ?? '0'),
        flashAttnMs: Number.parseFloat(match[5] ?? '0'),
        normsMs: Number.parseFloat(match[6] ?? '0'),
        exactLmMs: Number.parseFloat(match[7] ?? '0'),
        sumMs: Number.parseFloat(match[8] ?? '0'),
        tokSec: Number.parseFloat(match[9] ?? '0'),
      });
      continue;
    }
    if (/Commit\d+L|MTP 1-CB Draft Times/.test(line)) {
      extras.push(line.trim());
    }
  }
  return { rows, extras };
}

function summarize(values: readonly number[]): TrialSummary {
  if (values.length === 0) {
    return { median: Number.NaN, min: Number.NaN, max: Number.NaN, spreadPct: 0, values: [] };
  }
  return {
    median: median(values),
    min: Math.min(...values),
    max: Math.max(...values),
    spreadPct: spreadPct(values),
    values: [...values],
  };
}

function probeMode(engine: string, mode: string): boolean {
  const result = Bun.spawnSync([engine, `--mode=${mode}`, '--help'], {
    cwd: ROOT,
    stdout: 'ignore',
    stderr: 'ignore',
  });
  return result.exitCode === 0;
}

function supportsTrace(engine: string): boolean {
  const result = Bun.spawnSync([engine, '--trace', '--help'], {
    cwd: ROOT,
    stdout: 'ignore',
    stderr: 'ignore',
  });
  return result.exitCode === 0;
}

function supportsWarmup(engine: string): boolean {
  const result = Bun.spawnSync([engine, '--warmup', '--help'], {
    cwd: ROOT,
    stdout: 'ignore',
    stderr: 'ignore',
  });
  return result.exitCode === 0;
}

function tokenize(engine: string, weights: string): number[] {
  const paragraph =
    'The quick brown fox jumps over the lazy dog while a lighthouse keeper reads a message in a bottle. ' +
    'Explique em detalhes como funciona a fotossintese e por que ela e importante para a vida na Terra. ';
  const text = paragraph.repeat(60);
  const result = Bun.spawnSync([engine, `--weights=${weights}`, `--tokenize=${text}`], {
    cwd: ROOT,
    stdout: 'pipe',
    stderr: 'ignore',
  });
  if (result.exitCode !== 0) {
    return [];
  }
  const lines = result.stdout
    .toString()
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => /^\d+(,\d+)*$/.test(line));
  const last = lines.at(-1);
  if (!last) {
    return [];
  }
  return last.split(',').map((item) => Number.parseInt(item, 10));
}

function makeIds(kind: 'synthetic' | 'real', length: number, realIds: readonly number[]): number[] {
  if (kind === 'synthetic') {
    return new Array(length).fill(1000);
  }
  if (realIds.length === 0) {
    throw new Error('Real prompt requested but tokenization returned no ids');
  }
  const ids: number[] = [];
  while (ids.length < length) {
    ids.push(...realIds.slice(0, length - ids.length));
  }
  return ids.slice(0, length);
}

async function runPrefillCell(
  engine: string,
  weights: string,
  options: Options,
  kind: 'synthetic' | 'real',
  length: number,
  prefillB: number,
  ids: number[],
  rawDir: string,
  engineWarmup: boolean,
): Promise<PrefillCell> {
  const trials: Trial[] = [];
  const totalRuns = options.warmup + options.repeats;
  const csv = ids.join(',');
  for (let rep = 0; rep < totalRuns; rep++) {
    assertNoConcurrentEngines(`prefill ${kind}/${length}/B=${prefillB} rep=${rep}`);
    const args = [
      engine,
      `--weights=${weights}`,
      '--mode=base',
      '--lmhead=exact_i8',
      '--delta-mode=wy',
      `--prefill-b=${prefillB}`,
      `--max-ctx=${options.prefillCtx}`,
      `--prefix-cache=${options.prefixCache}`,
      `--prompt-ids=${csv}`,
      '--gen=1',
      '--temp=0',
    ];
    if (engineWarmup) {
      args.push('--warmup');
    }
    const result = await runCommand(args, {
      cwd: ROOT,
      context: `prefill ${kind}/${length}/B=${prefillB}`,
    });
    const metrics = parseDirectMetrics(result.combined);
    const loaded = parseLoadedLine(result.combined);
    let error: string | null = null;
    if (result.exitCode !== 0) {
      error = `engine exit ${result.exitCode}: ${result.stderr.slice(-400)}`;
    } else if (!metrics) {
      error = 'missing [metrics] line';
    }
    if (error && kind === 'real') {
      // Tokenization should always work; keep the failure visible.
      error = `${error} (raw_dir=${rawDir})`;
    }
    trials.push({
      rep,
      wallMs: result.wallMs,
      loadedSeconds: loaded.loadedSeconds,
      rssGB: metrics?.rssGB ?? loaded.rssGB,
      metrics,
      prompt: null,
      error,
    });
  }
  const measured = trials
    .slice(options.warmup)
    .map((trial) => trial.metrics?.prefillMs)
    .filter((value): value is number => typeof value === 'number');
  return {
    kind,
    promptTokens: length,
    prefillB,
    trials,
    measured,
    summary: summarize(measured),
  };
}

async function runHoldoutMode(
  engine: string,
  weights: string,
  options: Options,
  mode: string,
  rawDir: string,
  engineWarmup: boolean,
): Promise<HoldoutCell[]> {
  const totalRuns = options.warmup + options.repeats;
  const byPrompt = new Map<number, Trial[]>();
  for (const index of options.prompts) {
    byPrompt.set(index, []);
  }
  const draftAvailable = existsSync(resolve(ROOT, options.draftArtifact));
  for (let rep = 0; rep < totalRuns; rep++) {
    assertNoConcurrentEngines(`holdout ${mode} rep=${rep}`);
    const outPath = join(rawDir, `holdout-${mode}-rep${rep}.json`);
    const args = [
      engine,
      `--weights=${weights}`,
      `--mode=${mode}`,
      '--lmhead=exact_i8',
      '--delta-mode=wy',
      `--prefill-b=${options.prefillB}`,
      `--prefix-cache=${options.prefixCache}`,
      `--max-ctx=${options.maxCtx}`,
      `--gen=${options.gen}`,
      '--temp=0',
      `--out=${outPath}`,
    ];
    if (mode === 'draft') {
      if (draftAvailable) {
        args.push(`--draft-artifact=${options.draftArtifact}`, '--draft-d=3');
      } else {
        args.push('--draft-artifact=artifacts/qwen3.5-0.8b', '--draft-d=3');
      }
    }
    if (engineWarmup) {
      args.push('--warmup');
    }
    const result = await runCommand(args, { cwd: ROOT, context: `holdout ${mode} rep=${rep}` });
    const loaded = parseLoadedLine(result.combined);
    const prefillLines = parsePrefillLines(result.combined);
    let report: ReturnType<typeof parseHoldoutReport> | null = null;
    let error: string | null = null;
    if (result.exitCode !== 0) {
      error = `engine exit ${result.exitCode}: ${result.stderr.slice(-400)}`;
    } else if (!existsSync(outPath)) {
      error = 'engine did not write --out JSON';
    } else {
      try {
        report = parseHoldoutReport(readFileSync(outPath, 'utf8'));
      } catch (cause) {
        error = `cannot parse ${outPath}: ${cause instanceof Error ? cause.message : String(cause)}`;
      }
    }
    for (const index of options.prompts) {
      const prompt = report?.prompts[index] ?? null;
      const promptError = error ?? (prompt ? null : `prompt ${index} missing from report`);
      byPrompt.get(index)?.push({
        rep,
        wallMs: result.wallMs,
        loadedSeconds: loaded.loadedSeconds,
        rssGB: report?.summary.rssGB ?? loaded.rssGB,
        metrics: prompt
          ? {
              promptTokens: 0,
              cachedTokens: 0,
              cacheMode: 'none',
              generatedTokens: 0,
              prefillMs: prefillLines[index] ?? 0,
              decodeMs: prompt.decodeMs,
              decodeTokSec: prompt.decodeTokSec,
              tokPerStep: prompt.meanTokPerStep,
              rssGB: report?.summary.rssGB ?? loaded.rssGB ?? 0,
              lockedGB: 0,
              tracePrefill: prompt.tracePrefill,
              traceDecode: prompt.traceDecode,
            }
          : null,
        prompt,
        error: promptError,
      });
    }
  }
  const cells: HoldoutCell[] = [];
  for (const index of options.prompts) {
    const trials = byPrompt.get(index) ?? [];
    const measured = trials.slice(options.warmup);
    const tokSec = measured
      .map((trial) => trial.prompt?.decodeTokSec)
      .filter((value): value is number => typeof value === 'number');
    const msPerTok = measured
      .map((trial) => trial.prompt?.decodeMsPerTok)
      .filter((value): value is number => typeof value === 'number');
    const first = measured.find((trial) => trial.prompt)?.prompt ?? null;
    const prefillSamples = measured
      .map((trial) => trial.metrics?.prefillMs)
      .filter((value): value is number => typeof value === 'number' && value > 0);
    cells.push({
      mode,
      promptIndex: index,
      promptName: first?.name ?? `prompt-${index}`,
      trials,
      measuredTokSec: tokSec,
      measuredMsPerTok: msPerTok,
      summaryTokSec: summarize(tokSec),
      summaryMsPerTok: summarize(msPerTok),
      prefillMs: prefillSamples.length ? median(prefillSamples) : null,
      tokenHash: first?.tokenHash ?? '',
      sampleText: (first?.generatedText ?? '').slice(0, 400),
      tokPerStep: first?.meanTokPerStep ?? null,
      mtpAcc: first?.mtpAcc ?? null,
      mtpProp: first?.mtpProp ?? null,
      ngAcc: first?.ngAcc ?? null,
      ngProp: first?.ngProp ?? null,
      spreadPct: spreadPct(tokSec),
    });
  }
  return cells;
}

async function runTraceMode(
  engine: string,
  weights: string,
  options: Options,
  mode: string,
  rawDir: string,
  engineWarmup: boolean,
): Promise<TraceRun | null> {
  const outPath = join(rawDir, `trace-${mode}.json`);
  const args = [
    engine,
    `--weights=${weights}`,
    `--mode=${mode}`,
    '--lmhead=exact_i8',
    '--delta-mode=wy',
    `--prefill-b=${options.prefillB}`,
    `--prefix-cache=${options.prefixCache}`,
    `--max-ctx=${options.maxCtx}`,
    `--prompt-index=0`,
    `--gen=${options.traceGen}`,
    '--temp=0',
    '--trace',
    `--out=${outPath}`,
  ];
  if (mode === 'draft') {
    args.push(`--draft-artifact=${options.draftArtifact}`, '--draft-d=3');
  }
  if (engineWarmup) {
    args.push('--warmup');
  }
  const result = await runCommand(args, { cwd: ROOT, context: `trace ${mode}` });
  if (result.exitCode !== 0 || !existsSync(outPath)) {
    return null;
  }
  const report = parseHoldoutReport(readFileSync(outPath, 'utf8'));
  const prompt = report.prompts[0];
  if (!prompt) {
    return null;
  }
  const prefillLines = parsePrefillLines(result.combined);
  const decodedTokens =
    prompt.decodeMs > 0 ? (prompt.decodeMs * prompt.decodeTokSec) / 1000 : options.traceGen;
  const decode = prompt.traceDecode;
  const prefill = prompt.tracePrefill;
  const prefillMs = prefillLines[0] ?? 0;
  let dispatchesPerToken: number | null = null;
  let decodeClosurePct: number | null = null;
  let decodeResidualMs: number | null = null;
  let decodeGpuPct: number | null = null;
  if (decode && decodedTokens > 0) {
    dispatchesPerToken = decode.dispatches / decodedTokens;
    const accounted =
      decode.cpuEncodeMs + decode.cpuCommitMs + decode.gpuMs + decode.idleMs + decode.hostMs;
    decodeClosurePct = (accounted / prompt.decodeMs) * 100;
    decodeResidualMs = prompt.decodeMs - accounted;
    decodeGpuPct = (decode.gpuMs / prompt.decodeMs) * 100;
  }
  let prefillClosurePct: number | null = null;
  let prefillResidualMs: number | null = null;
  let prefillGpuPct: number | null = null;
  if (prefill && prefillMs > 0) {
    const accounted =
      prefill.cpuEncodeMs + prefill.cpuCommitMs + prefill.gpuMs + prefill.idleMs + prefill.hostMs;
    prefillClosurePct = (accounted / prefillMs) * 100;
    prefillResidualMs = prefillMs - accounted;
    prefillGpuPct = (prefill.gpuMs / prefillMs) * 100;
  }
  return {
    mode,
    promptIndex: 0,
    wallMs: result.wallMs,
    genTokens: options.traceGen,
    decodeTokSec: prompt.decodeTokSec,
    prefillMs,
    prefill,
    decode,
    dispatchesPerToken,
    decodeClosurePct,
    decodeResidualMs,
    prefillClosurePct,
    prefillResidualMs,
    prefillGpuPct,
    decodeGpuPct,
  };
}

function compareWithPrevious(
  run: { prefill: PrefillCell[]; holdout: HoldoutCell[] },
  previousPath: string,
): ComparisonCell[] {
  if (!existsSync(previousPath)) {
    return [];
  }
  const previous = JSON.parse(readFileSync(previousPath, 'utf8')) as {
    prefill?: PrefillCell[];
    holdout?: HoldoutCell[];
  };
  const result: ComparisonCell[] = [];
  for (const cell of run.holdout) {
    const match = previous.holdout?.find(
      (item) => item.mode === cell.mode && item.promptIndex === cell.promptIndex,
    );
    const before = match?.summaryTokSec.median;
    const current = cell.summaryTokSec.median;
    if (typeof before === 'number' && Number.isFinite(before) && before !== 0) {
      result.push({
        stage: 'holdout',
        key: `${cell.mode}/prompt-${cell.promptIndex}`,
        previous: before,
        current,
        deltaPct: ((current - before) / before) * 100,
      });
    }
  }
  for (const cell of run.prefill) {
    const match = previous.prefill?.find(
      (item) =>
        item.kind === cell.kind &&
        item.promptTokens === cell.promptTokens &&
        item.prefillB === cell.prefillB,
    );
    const before = match?.summary.median;
    const current = cell.summary.median;
    if (typeof before === 'number' && Number.isFinite(before) && before !== 0) {
      result.push({
        stage: 'prefill',
        key: `${cell.kind}/${cell.promptTokens}/B=${cell.prefillB}`,
        previous: before,
        current,
        deltaPct: ((current - before) / before) * 100,
      });
    }
  }
  return result;
}

function fmt(value: number | null | undefined, digits = 2): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return '—';
  }
  return value.toFixed(digits);
}

function buildMarkdown(run: RunOutput): string {
  const lines: string[] = [];
  const push = (line: string): void => {
    lines.push(line);
  };
  push(`# F0 baseline — ${run.generatedAt}`);
  push('');
  push(
    `**Commit:** \`${run.git.commitShort}\`${run.git.dirty ? ' (dirty)' : ''} · ` +
      `**Machine:** ${run.machine.chip} / ${run.machine.cores} cores / ` +
      `${(run.machine.memoryBytes / 1024 ** 3).toFixed(1)} GB · ` +
      `**Power:** ${run.machine.power.source} ${run.machine.power.batteryPercent ?? '?'}% · ` +
      `**OS:** ${run.machine.osVersion}`,
  );
  push('');
  push(
    `**Load average:** ${run.machine.loadAverage.map((value) => value.toFixed(2)).join(' / ')} · ` +
      `**Artifact:** \`${run.artifact.path}\` (${(run.artifact.weightsBytes / 1e9).toFixed(2)} GB weights) · ` +
      `**Supported modes:** ${run.supportedModes.join(', ')} · **Engine warmup:** ${run.engineWarmup ? 'yes' : 'no'}`,
  );
  if (run.skipped.length > 0) {
    push('');
    push(`**Skipped:** ${run.skipped.map((item) => `${item.stage} (${item.reason})`).join('; ')}`);
  }
  if (run.load) {
    push('');
    push(`**Load:** ${fmt(run.load.loadedSeconds, 2)} s · **RSS:** ${fmt(run.load.rssGB, 2)} GB`);
  }
  if (run.profile) {
    push('');
    push(`## Component profile (wall ${(run.profile.wallMs / 1000).toFixed(1)} s)`);
    push('');
    push(
      '| B | LUT4b ms | TFLOPS | DeltaNet ms | FlashAttn ms | Norms/Swi ms | ExactLM8 ms | Sum ms | tok/s |',
    );
    push('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const row of run.profile.rows) {
      push(
        `| ${row.B} | ${fmt(row.lut4bMs)} | ${fmt(row.tflops)} | ${fmt(row.deltaNetMs)} | ` +
          `${fmt(row.flashAttnMs)} | ${fmt(row.normsMs)} | ${fmt(row.exactLmMs)} | ` +
          `${fmt(row.sumMs)} | ${fmt(row.tokSec, 1)} |`,
      );
    }
    for (const extra of run.profile.extras) {
      push('');
      push(`\`${extra}\``);
    }
  }
  if (run.prefill.length > 0) {
    push('');
    push('## Prefill');
    push('');
    push('| kind | tokens | prefillB | median ms | tok/s | min | max | spread % |');
    push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const cell of run.prefill) {
      const tokSec =
        cell.summary.median > 0 ? (cell.promptTokens * 1000) / cell.summary.median : NaN;
      push(
        `| ${cell.kind} | ${cell.promptTokens} | ${cell.prefillB} | ${fmt(cell.summary.median)} | ` +
          `${fmt(tokSec, 1)} | ${fmt(cell.summary.min)} | ${fmt(cell.summary.max)} | ` +
          `${fmt(cell.summary.spreadPct)} |`,
      );
    }
  }
  if (run.holdout.length > 0) {
    push('');
    push('## Holdout decode');
    push('');
    push(
      '| mode | prompt | median tok/s | ms/tok | tok/step | prefill ms | MTP acc | NGram acc | spread % | hash |',
    );
    push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |');
    for (const cell of run.holdout) {
      push(
        `| ${cell.mode} | ${cell.promptIndex} ${cell.promptName} | ${fmt(cell.summaryTokSec.median)} | ` +
          `${fmt(cell.summaryMsPerTok.median)} | ${fmt(cell.tokPerStep, 3)} | ${fmt(cell.prefillMs)} | ` +
          `${cell.mtpAcc ?? 0}/${cell.mtpProp ?? 0} | ${cell.ngAcc ?? 0}/${cell.ngProp ?? 0} | ` +
          `${fmt(cell.spreadPct)} | \`${cell.tokenHash}\` |`,
      );
    }
  }
  if (run.trace.length > 0) {
    push('');
    push('## CPU/GPU trace (decode)');
    push('');
    push(
      '| mode | tok/s | CPU enc ms | CPU commit ms | GPU ms | GPU % | idle/other ms | wait ms | cb wall ms | host ms | dispatches | disp/token | closure % |',
    );
    push(
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    );
    for (const item of run.trace) {
      if (!item.decode) {
        continue;
      }
      const d = item.decode;
      push(
        `| ${item.mode} | ${fmt(item.decodeTokSec)} | ${fmt(d.cpuEncodeMs)} | ${fmt(d.cpuCommitMs)} | ` +
          `${fmt(d.gpuMs)} | ${fmt(item.decodeGpuPct, 1)} | ${fmt(d.idleMs)} | ${fmt(d.waitMs)} | ` +
          `${fmt(d.cbWallMs)} | ${fmt(d.hostMs)} | ${d.dispatches} | ${fmt(item.dispatchesPerToken, 1)} | ` +
          `${fmt(item.decodeClosurePct, 1)} |`,
      );
    }
    push('');
    push('## CPU/GPU trace (prefill)');
    push('');
    push(
      '| mode | prefill ms | CPU enc ms | GPU ms | GPU % | idle/other ms | host ms | closure % |',
    );
    push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const item of run.trace) {
      if (!item.prefill) {
        continue;
      }
      const t = item.prefill;
      push(
        `| ${item.mode} | ${fmt(item.prefillMs)} | ${fmt(t.cpuEncodeMs)} | ${fmt(t.gpuMs)} | ` +
          `${fmt(item.prefillGpuPct, 1)} | ${fmt(t.idleMs)} | ${fmt(t.hostMs)} | ` +
          `${fmt(item.prefillClosurePct, 1)} |`,
      );
    }
  }
  if (run.comparison.length > 0) {
    push('');
    push('## Repeatability vs previous run');
    push('');
    push('| stage | key | previous | current | delta % |');
    push('| --- | --- | ---: | ---: | ---: |');
    for (const item of run.comparison) {
      push(
        `| ${item.stage} | ${item.key} | ${fmt(item.previous)} | ${fmt(item.current)} | ` +
          `${fmt(item.deltaPct)} |`,
      );
    }
  }
  push('');
  push('## Raw');
  push('');
  push(`Engine JSON outputs are in \`${run.rawDir}\`.`);
  push('');
  return lines.join('\n');
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const outDir = resolve(ROOT, options.out || `.agents/evidences-2/bench/${timestamp()}`);
  const rawDir = join(outDir, 'raw');
  mkdirSync(rawDir, { recursive: true });
  const artifactDir = resolve(ROOT, options.artifact);
  const weightsPath = join(artifactDir, 'model.weights');
  const enginePath = join(artifactDir, 'bin/engine');
  if (!existsSync(enginePath)) {
    throw new Error(`Missing engine binary: ${enginePath}`);
  }
  if (!existsSync(weightsPath)) {
    throw new Error(`Missing weights bundle: ${weightsPath}`);
  }
  const draftDir = resolve(ROOT, options.draftArtifact);
  const draftAvailable = existsSync(join(draftDir, 'bin/libllm_draft.dylib'));

  assertNoConcurrentEngines('baseline start');
  const machine = collectMachineInfo();
  const git = collectGitInfo(ROOT);
  const supportedModes = options.modes.filter((mode) => probeMode(enginePath, mode));
  const traceSupported = supportsTrace(enginePath);
  const engineWarmup = !options.cold && supportsWarmup(enginePath);
  const skipped: { stage: string; reason: string }[] = [];
  for (const mode of options.modes) {
    if (!supportedModes.includes(mode)) {
      skipped.push({ stage: `holdout/${mode}`, reason: 'mode rejected by this artifact' });
    }
  }
  if (!traceSupported) {
    skipped.push({
      stage: 'trace',
      reason: 'engine does not accept --trace (pre-F0-T04 artifact)',
    });
  } else if (options.skipTrace) {
    skipped.push({ stage: 'trace', reason: '--skip-trace' });
  }
  if (!engineWarmup) {
    skipped.push({
      stage: 'engine warmup',
      reason: options.cold ? '--cold' : 'engine does not accept --warmup',
    });
  }

  const run: RunOutput = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    git,
    machine,
    artifact: {
      path: options.artifact,
      weights: options.artifact,
      engine: `${options.artifact}/bin/engine`,
      weightsBytes: Bun.file(weightsPath).size,
      engineBytes: Bun.file(enginePath).size,
      draftArtifact: options.draftArtifact,
      draftAvailable,
    },
    options,
    concurrency: formatGuardResult(),
    supportedModes,
    engineWarmup,
    skipped,
    load: null,
    profile: null,
    prefill: [],
    holdout: [],
    trace: [],
    comparison: [],
    summary: {},
    rawDir,
  };

  const loadedSamples: number[] = [];
  const rssSamples: number[] = [];

  if (!options.skipProfile) {
    process.stdout.write('profile: running --profile --max-ctx=...\n');
    const profileMode = supportedModes.includes('mtp3') ? 'mtp3' : 'base';
    const result = await runCommand(
      [
        enginePath,
        `--weights=${weightsPath}`,
        `--mode=${profileMode}`,
        '--profile',
        `--max-ctx=${options.profileMaxCtx}`,
        `--prefix-cache=${options.prefixCache}`,
      ],
      { cwd: ROOT, context: 'profile' },
    );
    const loaded = parseLoadedLine(result.combined);
    if (loaded.loadedSeconds !== null) {
      loadedSamples.push(loaded.loadedSeconds);
    }
    if (loaded.rssGB !== null) {
      rssSamples.push(loaded.rssGB);
    }
    const parsed = parseProfile(result.stdout);
    run.profile = {
      wallMs: result.wallMs,
      rows: parsed.rows,
      extras: parsed.extras,
      loadedSeconds: loaded.loadedSeconds,
    };
    if (result.exitCode !== 0 || parsed.rows.length === 0) {
      skipped.push({
        stage: 'profile',
        reason: `exit ${result.exitCode}, ${parsed.rows.length} rows: ${result.stderr.slice(-200)}`,
      });
    }
  }

  if (!options.skipPrefill) {
    process.stdout.write('prefill: tokenizing real prompt...\n');
    const realIds = tokenize(enginePath, weightsPath);
    if (realIds.length < 1024) {
      skipped.push({
        stage: 'prefill/real',
        reason: `tokenizer returned ${realIds.length} < 1024 ids`,
      });
    }
    for (const length of options.prefillLengths) {
      for (const prefillB of options.prefillBs) {
        const kinds: ('synthetic' | 'real')[] =
          length === 1024 && realIds.length >= 1024 ? ['synthetic', 'real'] : ['synthetic'];
        for (const kind of kinds) {
          process.stdout.write(`prefill: ${kind}/${length}/B=${prefillB}\n`);
          const ids = makeIds(kind, length, realIds);
          const cell = await runPrefillCell(
            enginePath,
            weightsPath,
            options,
            kind,
            length,
            prefillB,
            ids,
            rawDir,
            engineWarmup,
          );
          run.prefill.push(cell);
          if (cell.summary.median > 0) {
            rssSamples.push(
              ...cell.trials
                .map((trial) => trial.rssGB)
                .filter((value): value is number => typeof value === 'number'),
            );
          }
        }
      }
    }
  }

  if (!options.skipHoldout) {
    for (const mode of supportedModes) {
      process.stdout.write(`holdout: ${mode}\n`);
      const cells = await runHoldoutMode(
        enginePath,
        weightsPath,
        options,
        mode,
        rawDir,
        engineWarmup,
      );
      run.holdout.push(...cells);
      for (const cell of cells) {
        for (const trial of cell.trials) {
          if (trial.loadedSeconds !== null) {
            loadedSamples.push(trial.loadedSeconds);
          }
          if (trial.rssGB !== null) {
            rssSamples.push(trial.rssGB);
          }
        }
      }
    }
  }

  if (!options.skipTrace && traceSupported) {
    for (const mode of options.traceModes) {
      if (!supportedModes.includes(mode)) {
        skipped.push({ stage: `trace/${mode}`, reason: 'mode rejected by this artifact' });
        continue;
      }
      process.stdout.write(`trace: ${mode}\n`);
      const item = await runTraceMode(enginePath, weightsPath, options, mode, rawDir, engineWarmup);
      if (item) {
        run.trace.push(item);
      } else {
        skipped.push({ stage: `trace/${mode}`, reason: 'trace run failed' });
      }
    }
  }

  if (options.compareTo) {
    run.comparison = compareWithPrevious(run, resolve(ROOT, options.compareTo));
  }

  run.load = {
    loadedSeconds: loadedSamples.length ? median(loadedSamples) : null,
    rssGB: rssSamples.length ? median(rssSamples) : null,
  };
  const bestHoldout = [...run.holdout]
    .filter((cell) => Number.isFinite(cell.summaryTokSec.median))
    .sort((a, b) => b.summaryTokSec.median - a.summaryTokSec.median)[0];
  const bestPrefill = [...run.prefill]
    .filter((cell) => Number.isFinite(cell.summary.median))
    .sort((a, b) => a.summary.median - b.summary.median)[0];
  run.summary = {
    modesRun: supportedModes,
    bestHoldout: bestHoldout
      ? {
          mode: bestHoldout.mode,
          prompt: bestHoldout.promptIndex,
          tokSec: bestHoldout.summaryTokSec.median,
        }
      : null,
    bestPrefill: bestPrefill
      ? {
          kind: bestPrefill.kind,
          tokens: bestPrefill.promptTokens,
          prefillB: bestPrefill.prefillB,
          ms: bestPrefill.summary.median,
        }
      : null,
    traceRuns: run.trace.length,
    decodedCells: run.holdout.length,
    prefillCells: run.prefill.length,
  };

  assertNoConcurrentEngines('baseline end');
  run.concurrency = formatGuardResult();
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'run.json'), `${JSON.stringify(run, null, 2)}\n`);
  writeFileSync(join(outDir, 'run.md'), buildMarkdown(run));
  process.stdout.write(
    `baseline written to ${outDir}\n` +
      `holdout cells=${run.holdout.length} prefill cells=${run.prefill.length} trace runs=${run.trace.length}\n`,
  );
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
