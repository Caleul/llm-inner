/**
 * Quality/logit harness: compare two artifacts (or an artifact with itself)
 * using native engine-tests dumps.
 *
 * Flow:
 *   1. engine-tests gen      -> sequence file (greedy continuations)
 *   2. engine-tests kl-dump  -> reference logits
 *   3. engine-tests kl-dump  -> comparison logits (second artifact or same)
 *   4. TypeScript computes KL, top-1/top-5, perplexity and token hashes.
 *
 * Usage:
 *   bun run scripts/quality/compare-logits.ts [options]
 *
 * Options:
 *   --ref-artifact=<dir>   reference artifact (default artifacts/qwen3.8-27b)
 *   --cmp-artifact=<dir>   comparison artifact (default = ref; re-dumps for determinism)
 *   --out=<dir>            output dir (default .agents/evidences-2/quality/<timestamp>)
 *   --gen=<n>              generated tokens per sequence (default 32)
 *   --seq=<file>           reuse a sequence file
 *   --ref-dump=<file>      reuse a reference logits dump
 *   --cmp-dump=<file>      reuse a comparison logits dump
 *   --tests-bin=<file>     use one engine-tests binary for both sides (default <artifact>/bin/engine-tests)
 *   --ref-args="..."       extra engine-tests flags for the reference run
 *   --cmp-args="..."       extra engine-tests flags for the comparison run
 *   --gen-cmp              also generate tokens with cmp args and compare hashes
 *   --perturb=<eps>        perturb reference logits by +/-eps instead of dumping cmp
 *   --selftest             perturb with eps=0.5 and require KL > 0 / top-1 < 100%
 *   --gate=exact|lossy|tight|selftest|none  gate applied to the report
 *   --keep-dumps           keep logits dumps (they are ~190 MB each)
 *   --help
 */

import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { runCommand } from '../bench/engine';
import { collectGitInfo, collectMachineInfo } from '../bench/system-info';

const ROOT = resolve(import.meta.dir, '../..');
const VOCAB_LIMIT = 1_000_000;

interface Options {
  refArtifact: string;
  cmpArtifact: string | null;
  out: string;
  gen: number;
  seq: string | null;
  refDump: string | null;
  cmpDump: string | null;
  testsBin: string | null;
  refArgs: string[];
  cmpArgs: string[];
  genCmp: boolean;
  perturb: number | null;
  selftest: boolean;
  gate: 'exact' | 'lossy' | 'tight' | 'selftest' | 'none';
  keepDumps: boolean;
}

interface Sequence {
  promptLen: number;
  totalLen: number;
  ids: Uint32Array;
}

interface SequenceMetrics {
  index: number;
  promptLen: number;
  generated: number;
  positions: number;
  tokenHash: string | null;
  klMean: number;
  klP95: number;
  klMax: number;
  top1Agreement: number;
  top5Overlap: number;
  perplexityRef: number;
  perplexityCmp: number;
  maxAbsLogitDelta: number;
}

interface AggregateMetrics {
  positions: number;
  klMean: number;
  klP95: number;
  klMax: number;
  top1Agreement: number;
  top5Overlap: number;
  perplexityRef: number;
  perplexityCmp: number;
  maxAbsLogitDelta: number;
}

const THRESHOLDS = {
  exact: { klMean: 1e-6, klP95: 1e-6, top1Agreement: 1, top5Overlap: 1, maxAbsLogitDelta: 0 },
  lossy: {
    klMean: 0.05,
    klP95: 0.15,
    top1Agreement: 0.98,
    top5Overlap: 0.99,
    maxAbsLogitDelta: Number.POSITIVE_INFINITY,
  },
  tight: {
    klMean: 1e-5,
    klP95: 1e-5,
    top1Agreement: 1,
    top5Overlap: 0.995,
    maxAbsLogitDelta: Number.POSITIVE_INFINITY,
  },
};

function parseOptions(argv: readonly string[]): Options {
  const options: Options = {
    refArtifact: 'artifacts/qwen3.8-27b',
    cmpArtifact: null,
    out: '',
    gen: 32,
    seq: null,
    refDump: null,
    cmpDump: null,
    testsBin: null,
    refArgs: [],
    cmpArgs: [],
    genCmp: false,
    perturb: null,
    selftest: false,
    gate: 'none',
    keepDumps: false,
  };
  for (const arg of argv) {
    if (arg === '--help' || arg === '-h') {
      process.stdout.write('See the header of scripts/quality/compare-logits.ts for usage.\n');
      process.exit(0);
    }
    if (arg === '--selftest') {
      options.selftest = true;
      options.perturb = 0.5;
      options.gate = 'selftest';
      continue;
    }
    if (arg === '--keep-dumps') {
      options.keepDumps = true;
      continue;
    }
    if (arg === '--gen-cmp') {
      options.genCmp = true;
      continue;
    }
    const eq = arg.indexOf('=');
    const key = eq < 0 ? arg.slice(2) : arg.slice(2, eq);
    const value = eq < 0 ? '' : arg.slice(eq + 1);
    switch (key) {
      case 'ref-artifact':
        options.refArtifact = value;
        break;
      case 'cmp-artifact':
        options.cmpArtifact = value;
        break;
      case 'out':
        options.out = value;
        break;
      case 'gen':
        options.gen = Number.parseInt(value, 10);
        break;
      case 'seq':
        options.seq = value;
        break;
      case 'ref-dump':
        options.refDump = value;
        break;
      case 'cmp-dump':
        options.cmpDump = value;
        break;
      case 'tests-bin':
        options.testsBin = value;
        break;
      case 'ref-args':
        options.refArgs = value.trim() ? value.trim().split(/\s+/) : [];
        break;
      case 'cmp-args':
        options.cmpArgs = value.trim() ? value.trim().split(/\s+/) : [];
        break;
      case 'perturb':
        options.perturb = Number.parseFloat(value);
        break;
      case 'gate':
        if (!['exact', 'lossy', 'tight', 'selftest', 'none'].includes(value)) {
          throw new Error(`--gate must be exact|lossy|tight|selftest|none, got ${value}`);
        }
        options.gate = value as Options['gate'];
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

function readSequences(path: string): Sequence[] {
  const buffer = readFileSync(path);
  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  let offset = 0;
  const nSeq = view.getUint32(offset, true);
  offset += 4;
  const sequences: Sequence[] = [];
  for (let index = 0; index < nSeq; index++) {
    const promptLen = view.getUint32(offset, true);
    const totalLen = view.getUint32(offset + 4, true);
    offset += 8;
    if (promptLen === 0 || totalLen < promptLen || totalLen > 16_384) {
      throw new Error(`Invalid sequence ${index}: promptLen=${promptLen} totalLen=${totalLen}`);
    }
    const ids = new Uint32Array(totalLen);
    for (let i = 0; i < totalLen; i++) {
      ids[i] = view.getUint32(offset, true);
      offset += 4;
    }
    sequences.push({ promptLen, totalLen, ids });
  }
  if (offset !== buffer.byteLength) {
    throw new Error(`Sequence file has ${buffer.byteLength - offset} trailing bytes`);
  }
  return sequences;
}

interface Dump {
  positions: number;
  vocab: number;
  logits: Float32Array;
}

function readDump(path: string): Dump {
  const buffer = readFileSync(path);
  if (buffer.byteLength < 8) {
    throw new Error(`${path} is too small to be a logits dump`);
  }
  const positions = buffer.readUInt32LE(0);
  const vocab = buffer.readUInt32LE(4);
  if (vocab === 0 || vocab > VOCAB_LIMIT) {
    throw new Error(`${path}: implausible vocab ${vocab}`);
  }
  const expected = 8 + positions * vocab * 4;
  if (buffer.byteLength !== expected) {
    throw new Error(`${path}: expected ${expected} bytes, got ${buffer.byteLength}`);
  }
  const byteOffset = buffer.byteOffset + 8;
  const count = positions * vocab;
  const logits =
    byteOffset % 4 === 0
      ? new Float32Array(buffer.buffer, byteOffset, count)
      : new Float32Array(new Uint8Array(buffer.buffer, byteOffset, count * 4).slice().buffer);
  return { positions, vocab, logits };
}

interface Top5 {
  ids: number[];
  values: number[];
}

function top5(logits: Float32Array, base: number, vocab: number): Top5 {
  const ids: number[] = [];
  const values: number[] = [];
  for (let i = 0; i < vocab; i++) {
    const value = logits[base + i] ?? Number.NEGATIVE_INFINITY;
    if (ids.length === 5 && value <= (values[4] ?? Number.NEGATIVE_INFINITY)) {
      continue;
    }
    let slot = ids.length;
    while (slot > 0 && value > (values[slot - 1] ?? Number.NEGATIVE_INFINITY)) {
      slot--;
    }
    if (slot >= 5) {
      continue;
    }
    ids.splice(slot, 0, i);
    values.splice(slot, 0, value);
    if (ids.length > 5) {
      ids.pop();
      values.pop();
    }
  }
  return { ids, values };
}

interface PositionMetrics {
  kl: number;
  top1Same: boolean;
  top5Overlap: number;
  nllRef: number;
  nllCmp: number;
  maxAbs: number;
}

function comparePosition(
  ref: Float32Array,
  cmp: Float32Array,
  base: number,
  vocab: number,
  target: number,
): PositionMetrics {
  let maxRef = Number.NEGATIVE_INFINITY;
  let maxCmp = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < vocab; i++) {
    const a = ref[base + i] ?? Number.NEGATIVE_INFINITY;
    const b = cmp[base + i] ?? Number.NEGATIVE_INFINITY;
    if (a > maxRef) {
      maxRef = a;
    }
    if (b > maxCmp) {
      maxCmp = b;
    }
  }
  let sumRef = 0;
  let sumCmp = 0;
  for (let i = 0; i < vocab; i++) {
    sumRef += Math.exp((ref[base + i] ?? 0) - maxRef);
    sumCmp += Math.exp((cmp[base + i] ?? 0) - maxCmp);
  }
  const lseRef = maxRef + Math.log(sumRef);
  const lseCmp = maxCmp + Math.log(sumCmp);
  let kl = 0;
  let maxAbs = 0;
  let argRef = 0;
  let argCmp = 0;
  let bestRef = Number.NEGATIVE_INFINITY;
  let bestCmp = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < vocab; i++) {
    const a = ref[base + i] ?? 0;
    const b = cmp[base + i] ?? 0;
    const p = Math.exp(a - maxRef) / sumRef;
    kl += p * (a - lseRef - (b - lseCmp));
    const diff = Math.abs(a - b);
    if (diff > maxAbs) {
      maxAbs = diff;
    }
    if (a > bestRef) {
      bestRef = a;
      argRef = i;
    }
    if (b > bestCmp) {
      bestCmp = b;
      argCmp = i;
    }
  }
  const refTop = top5(ref, base, vocab);
  const cmpTop = top5(cmp, base, vocab);
  const cmpSet = new Set(cmpTop.ids);
  const intersection = refTop.ids.filter((id) => cmpSet.has(id)).length;
  return {
    kl: Math.max(0, kl),
    top1Same: argRef === argCmp,
    top5Overlap: intersection / 5,
    nllRef: lseRef - (ref[base + target] ?? 0),
    nllCmp: lseCmp - (cmp[base + target] ?? 0),
    maxAbs,
  };
}

function percentile(sorted: readonly number[], fraction: number): number {
  if (sorted.length === 0) {
    return Number.NaN;
  }
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil(fraction * sorted.length) - 1));
  return sorted[index] ?? Number.NaN;
}

function perplexity(sumNll: number, count: number): number {
  if (count === 0) {
    return Number.NaN;
  }
  return Math.exp(Math.min(700, sumNll / count));
}

function perturbDump(dump: Dump, epsilon: number): Dump {
  const logits = new Float32Array(dump.logits.length);
  let state = 0x12345678;
  for (let i = 0; i < dump.logits.length; i++) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    const unit = state / 0x1_0000_0000;
    logits[i] = (dump.logits[i] ?? 0) + (unit * 2 - 1) * epsilon;
  }
  return { positions: dump.positions, vocab: dump.vocab, logits };
}

function parseTokenHashes(output: string): string[] {
  return [...output.matchAll(/hash=(0x[0-9a-f]+)/g)].map((match) => match[1] ?? '');
}

function evaluateGate(
  gate: Options['gate'],
  aggregate: AggregateMetrics,
): {
  passed: boolean;
  checks: Record<string, { value: number; threshold: number; pass: boolean }>;
} {
  if (gate === 'none') {
    return { passed: true, checks: {} };
  }
  if (gate === 'selftest') {
    const checks = {
      klMeanPositive: {
        value: aggregate.klMean,
        threshold: 0,
        pass: aggregate.klMean > 0,
      },
      top1Below100: {
        value: aggregate.top1Agreement,
        threshold: 1,
        pass: aggregate.top1Agreement < 1,
      },
    };
    return { passed: Object.values(checks).every((check) => check.pass), checks };
  }
  const thresholds = THRESHOLDS[gate];
  const checks = {
    klMean: {
      value: aggregate.klMean,
      threshold: thresholds.klMean,
      pass: aggregate.klMean <= thresholds.klMean,
    },
    klP95: {
      value: aggregate.klP95,
      threshold: thresholds.klP95,
      pass: aggregate.klP95 <= thresholds.klP95,
    },
    top1Agreement: {
      value: aggregate.top1Agreement,
      threshold: thresholds.top1Agreement,
      pass: aggregate.top1Agreement >= thresholds.top1Agreement,
    },
    top5Overlap: {
      value: aggregate.top5Overlap,
      threshold: thresholds.top5Overlap,
      pass: aggregate.top5Overlap >= thresholds.top5Overlap,
    },
    maxAbsLogitDelta: {
      value: aggregate.maxAbsLogitDelta,
      threshold: thresholds.maxAbsLogitDelta,
      pass: aggregate.maxAbsLogitDelta <= thresholds.maxAbsLogitDelta,
    },
  };
  return { passed: Object.values(checks).every((check) => check.pass), checks };
}

function fmt(value: number, digits = 4): string {
  return Number.isFinite(value) ? value.toFixed(digits) : '—';
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const outDir = resolve(ROOT, options.out || `.agents/evidences-2/quality/${timestamp()}`);
  mkdirSync(outDir, { recursive: true });
  const workDir = mkdtempSync(join(tmpdir(), 'llm-inner-quality-'));
  const refArtifact = resolve(ROOT, options.refArtifact);
  const cmpArtifact = resolve(ROOT, options.cmpArtifact ?? options.refArtifact);
  const refTests = options.testsBin
    ? resolve(ROOT, options.testsBin)
    : join(refArtifact, 'bin/engine-tests');
  const cmpTests = options.testsBin ? refTests : join(cmpArtifact, 'bin/engine-tests');
  if (!existsSync(refTests)) {
    throw new Error(`Missing engine-tests: ${refTests}`);
  }
  const commands: string[] = [];
  const seqPath = options.seq ? resolve(ROOT, options.seq) : join(workDir, 'seq.bin');
  let genOutput = '';
  if (!options.seq) {
    commands.push(
      `${refTests} --weights=${options.refArtifact} gen --out=${seqPath} --gen=${options.gen} --mitchell=1 ${options.refArgs.join(' ')}`,
    );
    const result = await runCommand(
      [
        refTests,
        `--weights=${join(refArtifact, 'model.weights')}`,
        'gen',
        `--out=${seqPath}`,
        `--gen=${options.gen}`,
        '--mitchell=1',
        ...options.refArgs,
      ],
      { cwd: ROOT, context: 'engine-tests gen' },
    );
    if (result.exitCode !== 0) {
      throw new Error(`engine-tests gen failed: ${result.stderr.slice(-800)}`);
    }
    genOutput = result.stdout;
  }
  let cmpGenHashes: string[] = [];
  if (options.genCmp) {
    const cmpSeqPath = join(workDir, 'cmp-gen.bin');
    commands.push(
      `${cmpTests} --weights=${options.cmpArtifact ?? options.refArtifact} gen --out=${cmpSeqPath} --gen=${options.gen} --mitchell=1 ${options.cmpArgs.join(' ')}`,
    );
    const result = await runCommand(
      [
        cmpTests,
        `--weights=${join(cmpArtifact, 'model.weights')}`,
        'gen',
        `--out=${cmpSeqPath}`,
        `--gen=${options.gen}`,
        '--mitchell=1',
        ...options.cmpArgs,
      ],
      { cwd: ROOT, context: 'engine-tests gen cmp' },
    );
    if (result.exitCode !== 0) {
      throw new Error(`engine-tests gen (cmp) failed: ${result.stderr.slice(-800)}`);
    }
    cmpGenHashes = parseTokenHashes(result.stdout);
  }
  const sequences = readSequences(seqPath);
  const seqArchive = join(outDir, 'seq.bin');
  if (resolve(seqPath) !== resolve(seqArchive)) {
    copyFileSync(seqPath, seqArchive);
  }
  const totalPositions = sequences.reduce((sum, seq) => sum + (seq.totalLen - seq.promptLen), 0);
  const tokenHashes = parseTokenHashes(genOutput);

  const refDumpPath = options.refDump ? resolve(ROOT, options.refDump) : join(workDir, 'ref.bin');
  if (!options.refDump) {
    commands.push(
      `${refTests} --weights=${options.refArtifact} kl-dump --seq=${seqPath} --out=${refDumpPath} --mitchell=1 ${options.refArgs.join(' ')}`,
    );
    const result = await runCommand(
      [
        refTests,
        `--weights=${join(refArtifact, 'model.weights')}`,
        'kl-dump',
        `--seq=${seqPath}`,
        `--out=${refDumpPath}`,
        '--mitchell=1',
        ...options.refArgs,
      ],
      { cwd: ROOT, context: 'engine-tests kl-dump ref' },
    );
    if (result.exitCode !== 0) {
      throw new Error(`engine-tests kl-dump (ref) failed: ${result.stderr.slice(-800)}`);
    }
  }
  const refDump = readDump(refDumpPath);

  let cmpDump: Dump;
  if (options.perturb !== null) {
    cmpDump = perturbDump(refDump, options.perturb);
  } else {
    const cmpDumpPath = options.cmpDump ? resolve(ROOT, options.cmpDump) : join(workDir, 'cmp.bin');
    if (!options.cmpDump) {
      commands.push(
        `${cmpTests} --weights=${options.cmpArtifact ?? options.refArtifact} kl-dump --seq=${seqPath} --out=${cmpDumpPath} --mitchell=1 ${options.cmpArgs.join(' ')}`,
      );
      const result = await runCommand(
        [
          cmpTests,
          `--weights=${join(cmpArtifact, 'model.weights')}`,
          'kl-dump',
          `--seq=${seqPath}`,
          `--out=${cmpDumpPath}`,
          '--mitchell=1',
          ...options.cmpArgs,
        ],
        { cwd: ROOT, context: 'engine-tests kl-dump cmp' },
      );
      if (result.exitCode !== 0) {
        throw new Error(`engine-tests kl-dump (cmp) failed: ${result.stderr.slice(-800)}`);
      }
    }
    cmpDump = readDump(cmpDumpPath);
  }
  if (refDump.positions !== cmpDump.positions || refDump.vocab !== cmpDump.vocab) {
    throw new Error(
      `Dump shape mismatch: ref=${refDump.positions}x${refDump.vocab} cmp=${cmpDump.positions}x${cmpDump.vocab}`,
    );
  }
  if (refDump.positions !== totalPositions) {
    throw new Error(`Dump has ${refDump.positions} positions, sequences need ${totalPositions}`);
  }

  const perSequence: SequenceMetrics[] = [];
  const allKl: number[] = [];
  let top1Same = 0;
  let top5Sum = 0;
  let sumNllRef = 0;
  let sumNllCmp = 0;
  let maxAbs = 0;
  let position = 0;
  const started = performance.now();
  for (let index = 0; index < sequences.length; index++) {
    const seq = sequences[index];
    if (!seq) {
      continue;
    }
    const count = seq.totalLen - seq.promptLen;
    const kls: number[] = [];
    let seqTop1 = 0;
    let seqTop5 = 0;
    let seqNllRef = 0;
    let seqNllCmp = 0;
    let seqMaxAbs = 0;
    for (let p = seq.promptLen - 1; p + 1 < seq.totalLen; p++) {
      const target = seq.ids[p + 1] ?? 0;
      const metrics = comparePosition(
        refDump.logits,
        cmpDump.logits,
        position * refDump.vocab,
        refDump.vocab,
        target,
      );
      position++;
      kls.push(metrics.kl);
      allKl.push(metrics.kl);
      seqTop1 += metrics.top1Same ? 1 : 0;
      seqTop5 += metrics.top5Overlap;
      seqNllRef += metrics.nllRef;
      seqNllCmp += metrics.nllCmp;
      seqMaxAbs = Math.max(seqMaxAbs, metrics.maxAbs);
    }
    top1Same += seqTop1;
    top5Sum += seqTop5;
    sumNllRef += seqNllRef;
    sumNllCmp += seqNllCmp;
    maxAbs = Math.max(maxAbs, seqMaxAbs);
    const sorted = [...kls].sort((a, b) => a - b);
    perSequence.push({
      index,
      promptLen: seq.promptLen,
      generated: count,
      positions: count,
      tokenHash: tokenHashes[index] ?? null,
      klMean: kls.reduce((sum, value) => sum + value, 0) / Math.max(1, kls.length),
      klP95: percentile(sorted, 0.95),
      klMax: sorted.at(-1) ?? 0,
      top1Agreement: seqTop1 / Math.max(1, count),
      top5Overlap: seqTop5 / Math.max(1, count),
      perplexityRef: perplexity(seqNllRef, count),
      perplexityCmp: perplexity(seqNllCmp, count),
      maxAbsLogitDelta: seqMaxAbs,
    });
  }
  const sortedAll = [...allKl].sort((a, b) => a - b);
  const aggregate: AggregateMetrics = {
    positions: allKl.length,
    klMean: allKl.reduce((sum, value) => sum + value, 0) / Math.max(1, allKl.length),
    klP95: percentile(sortedAll, 0.95),
    klMax: sortedAll.at(-1) ?? 0,
    top1Agreement: top1Same / Math.max(1, allKl.length),
    top5Overlap: top5Sum / Math.max(1, allKl.length),
    perplexityRef: perplexity(sumNllRef, allKl.length),
    perplexityCmp: perplexity(sumNllCmp, allKl.length),
    maxAbsLogitDelta: maxAbs,
  };
  const gate = evaluateGate(options.gate, aggregate);
  if (options.genCmp && options.gate !== 'none') {
    const hashesMatch =
      tokenHashes.length === cmpGenHashes.length &&
      tokenHashes.length > 0 &&
      tokenHashes.every((hash, index) => hash === cmpGenHashes[index]);
    gate.checks.tokenHash = { value: hashesMatch ? 1 : 0, threshold: 1, pass: hashesMatch };
    gate.passed = gate.passed && hashesMatch;
  }
  const elapsedMs = performance.now() - started;

  const report = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    git: collectGitInfo(ROOT),
    machine: collectMachineInfo(),
    config: {
      refArtifact: options.refArtifact,
      cmpArtifact: options.cmpArtifact,
      selfCompare: options.perturb === null && options.cmpArtifact === null,
      perturb: options.perturb,
      testsBin: options.testsBin ? resolve(ROOT, options.testsBin) : null,
      refArgs: options.refArgs,
      cmpArgs: options.cmpArgs,
      genCmp: options.genCmp,
      gate: options.gate,
      gen: options.gen,
      mitchell: 1,
      seqPath: seqArchive,
      keepDumps: options.keepDumps,
    },
    artifacts: {
      refEngineTests: refTests,
      cmpEngineTests: cmpTests,
      refWeightsBytes: Bun.file(join(refArtifact, 'model.weights')).size,
      cmpWeightsBytes: Bun.file(join(cmpArtifact, 'model.weights')).size,
    },
    commands,
    sequences: sequences.map((seq, index) => ({
      index,
      promptLen: seq.promptLen,
      totalLen: seq.totalLen,
      generated: seq.totalLen - seq.promptLen,
      tokenHash: tokenHashes[index] ?? null,
      cmpTokenHash: cmpGenHashes[index] ?? null,
    })),
    tokenHashes: {
      match:
        cmpGenHashes.length === 0
          ? null
          : tokenHashes.length === cmpGenHashes.length &&
            tokenHashes.every((hash, index) => hash === cmpGenHashes[index]),
      ref: tokenHashes,
      cmp: cmpGenHashes,
    },
    perSequence,
    aggregate,
    thresholds: THRESHOLDS,
    gate,
    metricMs: elapsedMs,
    dumps: {
      seq: seqArchive,
      ref: options.refDump ?? refDumpPath,
      cmp: options.cmpDump ?? (options.perturb === null ? 'generated' : 'perturbed-in-memory'),
      kept: options.keepDumps,
    },
  };
  writeFileSync(join(outDir, 'quality.json'), `${JSON.stringify(report, null, 2)}\n`);
  const lines = [
    `# Logits comparison — ${report.generatedAt}`,
    '',
    `**Ref:** \`${options.refArtifact}\` · **Cmp:** \`${options.cmpArtifact ?? options.refArtifact}\`` +
      `${options.perturb !== null ? ` · **Perturb:** ±${options.perturb}` : ''}`,
    `**Gate:** \`${options.gate}\` · **Passed:** ${gate.passed ? 'yes' : 'NO'}`,
    '',
    '| Metric | Value | Threshold | Pass |',
    '| --- | ---: | ---: | --- |',
    ...Object.entries(gate.checks).map(
      ([name, check]) =>
        `| ${name} | ${fmt(check.value)} | ${fmt(check.threshold)} | ${check.pass ? 'yes' : 'no'} |`,
    ),
    '',
    `**Positions:** ${aggregate.positions} · **KL mean:** ${fmt(aggregate.klMean)} · **KL p95:** ${fmt(aggregate.klP95)} · ` +
      `**KL max:** ${fmt(aggregate.klMax)} · **top-1:** ${(aggregate.top1Agreement * 100).toFixed(2)}% · ` +
      `**top-5 overlap:** ${(aggregate.top5Overlap * 100).toFixed(2)}% · **PPL ref/cmp:** ` +
      `${fmt(aggregate.perplexityRef, 2)}/${fmt(aggregate.perplexityCmp, 2)} · **max|Δlogit|:** ${fmt(aggregate.maxAbsLogitDelta)}`,
    '',
    '## Per sequence',
    '',
    '| # | prompt | gen | KL mean | KL p95 | top-1 | top-5 | PPL ref | PPL cmp | hash |',
    '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ...perSequence.map(
      (seq) =>
        `| ${seq.index} | ${seq.promptLen} | ${seq.generated} | ${fmt(seq.klMean)} | ${fmt(seq.klP95)} | ` +
        `${(seq.top1Agreement * 100).toFixed(2)}% | ${(seq.top5Overlap * 100).toFixed(2)}% | ` +
        `${fmt(seq.perplexityRef, 2)} | ${fmt(seq.perplexityCmp, 2)} | \`${seq.tokenHash ?? '—'}\` |`,
    ),
    '',
    'Comparisons against q4 are relative; absolute quality requires a BF16 reference on a >52 GB machine.',
    '',
  ];
  writeFileSync(join(outDir, 'quality.md'), lines.join('\n'));
  process.stdout.write(
    `quality report: ${outDir}\n` +
      `positions=${aggregate.positions} KLmean=${fmt(aggregate.klMean)} top1=${(aggregate.top1Agreement * 100).toFixed(2)}% ` +
      `gate=${options.gate} passed=${gate.passed}\n`,
  );

  if (!options.keepDumps) {
    rmSync(workDir, { recursive: true, force: true });
  } else {
    process.stdout.write(`dumps kept in ${workDir}\n`);
  }
  if (options.gate !== 'none' && !gate.passed) {
    process.exit(1);
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
