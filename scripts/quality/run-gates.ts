/**
 * Manual quality gate runner (F8-T02).
 *
 * Runs named hash/KL presets through scripts/quality/compare-logits.ts and
 * applies exact/tight/lossy/q6 thresholds. The official artifact is the
 * reference; each preset changes only engine-tests flags (or an optional
 * variant artifact). Results go to .agents/evidences-2/quality/f8-gates/<ts>/.
 *
 * Usage:
 *   bun run scripts/quality/run-gates.ts [options]
 *
 * Options:
 *   --artifact=<dir>       reference artifact (default artifacts/qwen3.8-27b)
 *   --tests-bin=<file>     reuse a compiled engine-tests harness
 *   --gen=<n>              generated tokens per sequence (default 32)
 *   --seq=<file>           reuse a sequence file
 *   --out=<dir>            output dir (default .agents/evidences-2/quality/f8-gates/<ts>)
 *   --presets=<a,b>        subset of presets (default self,gqa2-s1,gqa2-s4)
 *   --rebuild-harness      force harness compilation
 *   --help
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { runCommand } from '../bench/engine';
import { assertNoConcurrentEngines } from '../bench/guard';
import { collectGitInfo, collectMachineInfo } from '../bench/system-info';

const ROOT = resolve(import.meta.dir, '../..');

type GateName = 'exact' | 'tight' | 'lossy' | 'q6_lmhead';

interface Gate {
  readonly klMean: number;
  readonly klP95: number;
  readonly top1: number;
  readonly top5: number;
  readonly maxAbs: number;
  readonly pplRatio: number;
  readonly requireHash: boolean;
}

const GATES: Record<GateName, Gate> = {
  exact: {
    klMean: 1e-6,
    klP95: 1e-6,
    top1: 1,
    top5: 1,
    maxAbs: 0,
    pplRatio: 1,
    requireHash: true,
  },
  tight: {
    klMean: 1e-5,
    klP95: 1e-5,
    top1: 1,
    top5: 0.995,
    maxAbs: Number.POSITIVE_INFINITY,
    pplRatio: 1.0001,
    requireHash: true,
  },
  lossy: {
    klMean: 0.05,
    klP95: 0.15,
    top1: 0.98,
    top5: 0.99,
    maxAbs: Number.POSITIVE_INFINITY,
    pplRatio: 1.05,
    requireHash: false,
  },
  q6_lmhead: {
    klMean: 0.01,
    klP95: 0.05,
    top1: 0.995,
    top5: 0.999,
    maxAbs: Number.POSITIVE_INFINITY,
    pplRatio: 1.02,
    requireHash: false,
  },
};

interface Preset {
  readonly id: string;
  readonly description: string;
  readonly cmpArtifact?: string;
  readonly testsBin?: string;
  readonly refArgs?: string;
  readonly cmpArgs?: string;
  readonly gate: GateName;
  readonly expectPass: boolean;
}

interface Aggregate {
  readonly positions: number;
  readonly klMean: number;
  readonly klP95: number;
  readonly klMax: number;
  readonly top1Agreement: number;
  readonly top5Overlap: number;
  readonly perplexityRef: number;
  readonly perplexityCmp: number;
  readonly maxAbsLogitDelta: number;
}

interface QualityReport {
  readonly aggregate: Aggregate;
  readonly tokenHashes?: {
    readonly match: boolean | null;
    readonly ref: readonly string[];
    readonly cmp: readonly string[];
  };
}

interface GateResult {
  readonly id: string;
  readonly description: string;
  readonly gate: GateName;
  readonly expectPass: boolean;
  readonly passed: boolean;
  readonly aggregate: Aggregate | null;
  readonly pplRatio: number | null;
  readonly hashMatch: boolean | null;
  readonly checks: Record<string, { value: number; limit: number; pass: boolean }>;
  readonly reportDir: string;
  readonly error: string | null;
}

interface Options {
  artifact: string;
  testsBin: string | null;
  gen: number;
  seq: string | null;
  out: string;
  presets: string[] | null;
  rebuildHarness: boolean;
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
  const presetsRaw = readOption(argv, 'presets');
  return {
    artifact: resolve(readOption(argv, 'artifact') ?? 'artifacts/qwen3.8-27b'),
    testsBin: readOption(argv, 'tests-bin') ? resolve(readOption(argv, 'tests-bin') ?? '') : null,
    gen: Number(readOption(argv, 'gen') ?? '32'),
    seq: readOption(argv, 'seq') ? resolve(readOption(argv, 'seq') ?? '') : null,
    out: readOption(argv, 'out') ?? '',
    presets: presetsRaw ? presetsRaw.split(',').map((value) => value.trim()) : null,
    rebuildHarness: argv.includes('--rebuild-harness'),
  };
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

async function ensureHarness(artifact: string, outBin: string, rebuild: boolean): Promise<string> {
  if (!rebuild && existsSync(outBin)) {
    return outBin;
  }
  const result = await runCommand(
    [
      process.execPath,
      'run',
      'scripts/native/build-tests.ts',
      `--artifact=${artifact}`,
      '--skip-kl',
      '--skip-parity',
      `--out-bin=${outBin}`,
    ],
    { cwd: ROOT, context: 'build harness' },
  );
  if (result.exitCode !== 0 || !existsSync(outBin)) {
    throw new Error(`harness build failed: ${result.stderr.slice(-800)}`);
  }
  return outBin;
}

function evaluate(
  name: GateName,
  aggregate: Aggregate,
  hashMatch: boolean | null,
): {
  passed: boolean;
  checks: Record<string, { value: number; limit: number; pass: boolean }>;
} {
  const gate = GATES[name];
  const pplRatio = aggregate.perplexityCmp / Math.max(aggregate.perplexityRef, 1e-9);
  const checks: Record<string, { value: number; limit: number; pass: boolean }> = {
    klMean: { value: aggregate.klMean, limit: gate.klMean, pass: aggregate.klMean <= gate.klMean },
    klP95: { value: aggregate.klP95, limit: gate.klP95, pass: aggregate.klP95 <= gate.klP95 },
    top1: {
      value: aggregate.top1Agreement,
      limit: gate.top1,
      pass: aggregate.top1Agreement >= gate.top1,
    },
    top5: {
      value: aggregate.top5Overlap,
      limit: gate.top5,
      pass: aggregate.top5Overlap >= gate.top5,
    },
    maxAbsLogitDelta: {
      value: aggregate.maxAbsLogitDelta,
      limit: gate.maxAbs,
      pass: aggregate.maxAbsLogitDelta <= gate.maxAbs,
    },
    pplRatio: { value: pplRatio, limit: gate.pplRatio, pass: pplRatio <= gate.pplRatio },
  };
  if (gate.requireHash) {
    checks.tokenHash = {
      value: hashMatch === null ? 0 : hashMatch ? 1 : 0,
      limit: 1,
      pass: hashMatch === true,
    };
  }
  return { passed: Object.values(checks).every((check) => check.pass), checks };
}

async function runPreset(
  preset: Preset,
  options: Options,
  outRoot: string,
  harness: string,
): Promise<GateResult> {
  const reportDir = join(outRoot, preset.id);
  mkdirSync(reportDir, { recursive: true });
  const refArtifact = options.artifact;
  const cmpArtifact = preset.cmpArtifact ? resolve(ROOT, preset.cmpArtifact) : refArtifact;
  const args = [
    process.execPath,
    'run',
    'scripts/quality/compare-logits.ts',
    `--ref-artifact=${refArtifact}`,
    `--cmp-artifact=${cmpArtifact}`,
    `--out=${reportDir}`,
    `--gen=${options.gen}`,
    '--gen-cmp',
    '--gate=none',
    `--tests-bin=${preset.testsBin ?? harness}`,
  ];
  if (preset.refArgs) {
    args.push(`--ref-args=${preset.refArgs}`);
  }
  if (preset.cmpArgs) {
    args.push(`--cmp-args=${preset.cmpArgs}`);
  }
  if (options.seq) {
    args.push(`--seq=${options.seq}`);
  }
  assertNoConcurrentEngines(`quality preset ${preset.id}`);
  const result = await runCommand(args, { cwd: ROOT, context: `quality preset ${preset.id}` });
  const qualityPath = join(reportDir, 'quality.json');
  if (result.exitCode !== 0 || !existsSync(qualityPath)) {
    return {
      id: preset.id,
      description: preset.description,
      gate: preset.gate,
      expectPass: preset.expectPass,
      passed: false,
      aggregate: null,
      pplRatio: null,
      hashMatch: null,
      checks: {},
      reportDir,
      error: result.stderr.slice(-800) || `compare-logits exit ${result.exitCode}`,
    };
  }
  const report = JSON.parse(readFileSync(qualityPath, 'utf8')) as QualityReport;
  const hashMatch = report.tokenHashes?.match ?? null;
  const evaluation = evaluate(preset.gate, report.aggregate, hashMatch);
  return {
    id: preset.id,
    description: preset.description,
    gate: preset.gate,
    expectPass: preset.expectPass,
    passed: evaluation.passed === preset.expectPass,
    aggregate: report.aggregate,
    pplRatio: report.aggregate.perplexityCmp / Math.max(report.aggregate.perplexityRef, 1e-9),
    hashMatch,
    checks: evaluation.checks,
    reportDir,
    error: null,
  };
}

function fmt(value: number, digits = 4): string {
  return Number.isFinite(value) ? value.toFixed(digits) : '—';
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const outRoot = resolve(
    ROOT,
    options.out || `.agents/evidences-2/quality/f8-gates/${timestamp()}`,
  );
  mkdirSync(outRoot, { recursive: true });

  const harness = options.testsBin ?? join(outRoot, 'bin/engine-tests');
  await ensureHarness(options.artifact, harness, options.rebuildHarness);

  const presets: Preset[] = [
    {
      id: 'self',
      description: 'official artifact against itself (determinism)',
      gate: 'exact',
      expectPass: true,
    },
    {
      id: 'gqa2-s1',
      description: '--flash-gqa2=1 --flash-split=1 (fused GQA, bit-exact)',
      cmpArgs: '--flash-gqa2=1 --flash-split=1',
      gate: 'exact',
      expectPass: true,
    },
    {
      id: 'gqa2-s4',
      description: '--flash-gqa2=1 --flash-split=4 (FlashDecoding split-K)',
      cmpArgs: '--flash-gqa2=1 --flash-split=4',
      gate: 'tight',
      expectPass: true,
    },
  ];

  const selected = options.presets
    ? presets.filter((preset) => options.presets?.includes(preset.id))
    : presets;
  if (selected.length === 0) {
    throw new Error('No presets selected');
  }

  const results: GateResult[] = [];
  for (const preset of selected) {
    process.stdout.write(`gate ${preset.id}: ${preset.description}\n`);
    const result = await runPreset(preset, options, outRoot, harness);
    results.push(result);
    const a = result.aggregate;
    process.stdout.write(
      `  ${result.passed ? 'PASS' : 'FAIL'} gate=${preset.gate} expected=${
        preset.expectPass ? 'pass' : 'fail'
      }` +
        (a
          ? ` KL=${fmt(a.klMean)} p95=${fmt(a.klP95)} top1=${(a.top1Agreement * 100).toFixed(2)}% ` +
            `top5=${(a.top5Overlap * 100).toFixed(2)}% ppl=${fmt(result.pplRatio ?? 0, 5)} ` +
            `max|d|=${fmt(a.maxAbsLogitDelta)} hash=${result.hashMatch === null ? '—' : result.hashMatch}`
          : '') +
        (result.error ? ` error=${result.error.split('\n').at(-1) ?? result.error}` : '') +
        '\n',
    );
  }

  const failed = results.filter((result) => !result.passed);
  const summary = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    git: collectGitInfo(ROOT),
    machine: collectMachineInfo(),
    artifact: options.artifact,
    gen: options.gen,
    gates: GATES,
    results,
    passed: failed.length === 0,
  };
  writeFileSync(join(outRoot, 'gates.json'), `${JSON.stringify(summary, null, 2)}\n`);
  const lines = [
    `# Manual quality gates — ${summary.generatedAt}`,
    '',
    `**Artifact:** \`${options.artifact}\` · **Gen:** ${options.gen} · **Result:** ${
      summary.passed ? 'PASS' : 'FAIL'
    }`,
    '',
    '| Preset | Gate | Expected | Result | KL mean | KL p95 | top-1 | top-5 | PPL ratio | max\\|Δ\\| | hash |',
    '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ...results.map((result) => {
      const a = result.aggregate;
      return `| ${result.id} | ${result.gate} | ${result.expectPass ? 'pass' : 'fail'} | ${
        result.passed ? 'PASS' : 'FAIL'
      } | ${a ? fmt(a.klMean) : '—'} | ${a ? fmt(a.klP95) : '—'} | ${
        a ? `${(a.top1Agreement * 100).toFixed(2)}%` : '—'
      } | ${a ? `${(a.top5Overlap * 100).toFixed(2)}%` : '—'} | ${
        result.pplRatio === null ? '—' : fmt(result.pplRatio, 5)
      } | ${a ? fmt(a.maxAbsLogitDelta) : '—'} | ${
        result.hashMatch === null ? '—' : result.hashMatch ? 'same' : 'different'
      } |`;
    }),
    '',
    'Thresholds:',
    '',
    '| Gate | KL mean | KL p95 | top-1 | top-5 | max\\|Δ\\| | PPL ratio | hash |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ...(Object.keys(GATES) as GateName[]).map(
      (name) =>
        `| ${name} | ${GATES[name].klMean} | ${GATES[name].klP95} | ${GATES[name].top1} | ${
          GATES[name].top5
        } | ${GATES[name].maxAbs} | ${GATES[name].pplRatio} | ${
          GATES[name].requireHash ? 'required' : 'informational'
        } |`,
    ),
    '',
    'Comparisons against q4 are relative; absolute quality requires a BF16 reference on a >52 GB machine.',
    '',
  ];
  writeFileSync(join(outRoot, 'gates.md'), lines.join('\n'));
  process.stdout.write(`quality gates: ${outRoot}\nresult=${summary.passed ? 'PASS' : 'FAIL'}\n`);
  if (!summary.passed) {
    process.exit(1);
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
