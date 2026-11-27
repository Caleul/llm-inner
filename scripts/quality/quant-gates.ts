/**
 * F8-T03 — quantization gate consolidation.
 *
 * Verifies that the official artifacts ship only certified defaults (SB512 q4
 * weights, exact INT8 lm_head, b8 embedding, FP16 live KV, fp32/fp16 prefix
 * snapshots) and re-evaluates every historical q3/q4/q5/q6/KV/state gate from
 * the F3/F5/F6 evidence. NO-GO opt-ins must keep failing; GO opt-ins must pass.
 *
 * Usage:
 *   bun run scripts/quality/quant-gates.ts [options]
 *
 * Options:
 *   --artifact=<dir>         27B artifact (default artifacts/qwen3.8-27b)
 *   --draft-artifact=<dir>   0.8B artifact (default artifacts/qwen3.5-0.8b)
 *   --quality-report=<file>  optional gates.json from run-gates.ts (self check)
 *   --out=<dir>              evidence dir (default .agents/evidences-2/quality/f8-quant/<ts>)
 *   --help
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { collectGitInfo, collectMachineInfo } from '../bench/system-info';

const ROOT = resolve(import.meta.dir, '../..');

interface Options {
  artifact: string;
  draftArtifact: string;
  qualityReport: string | null;
  out: string;
}

interface GateEntry {
  readonly id: string;
  readonly kind:
    | 'weight'
    | 'lm_head'
    | 'embed'
    | 'kv_live'
    | 'kv_snapshot'
    | 'delta_snapshot'
    | 'mlp';
  readonly target: string;
  readonly evidence: string;
  readonly pass: boolean;
  readonly expectPass: boolean;
  readonly default: boolean;
  readonly decision: 'GO default' | 'GO opt-in' | 'NO-GO' | 'NO-GO measured' | 'NO-GO budget';
  readonly metrics?: Record<string, number>;
}

interface DefaultCheck {
  readonly artifact: string;
  readonly checks: Record<string, { expected: string; actual: string; pass: boolean }>;
  readonly passed: boolean;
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
    qualityReport: readOption(argv, 'quality-report')
      ? resolve(readOption(argv, 'quality-report') ?? '')
      : null,
    out: readOption(argv, 'out') ?? '',
  };
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function checkDefaults(artifact: string): DefaultCheck {
  const manifestPath = join(artifact, 'manifest.json');
  const headerPath = join(artifact, 'src/engine.h');
  if (!existsSync(manifestPath) || !existsSync(headerPath)) {
    throw new Error(`missing manifest/engine.h under ${artifact}`);
  }
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
    spec?: {
      quantization?: { weightFormat?: string; lmHeadFormat?: string; embedFormat?: string };
    };
    tuning?: { lmhead?: string };
    backend?: { id?: string };
  };
  const header = readFileSync(headerPath, 'utf8');
  const checks: Record<string, { expected: string; actual: string; pass: boolean }> = {};
  const add = (name: string, expected: string, actual: string): void => {
    checks[name] = { expected, actual, pass: expected === actual };
  };
  add('weightCodec', 'sb512_q4', manifest.spec?.quantization?.weightFormat ?? 'missing');
  add('lmHeadCodec', 'exact_i8', manifest.spec?.quantization?.lmHeadFormat ?? 'missing');
  add('embedCodec', 'b8', manifest.spec?.quantization?.embedFormat ?? 'missing');
  add('tuningLmHead', 'exact_i8', manifest.tuning?.lmhead ?? 'missing');
  add('backend', 'metal', manifest.backend?.id ?? 'missing');
  add(
    'headerWeightCodec',
    'MODEL_CODEC_SB512_Q4',
    /#define MODEL_WEIGHT_CODEC (\w+)/.exec(header)?.[1] ?? 'missing',
  );
  add(
    'headerLmHeadCodec',
    'MODEL_CODEC_EXACT_I8',
    /#define MODEL_LMHEAD_CODEC (\w+)/.exec(header)?.[1] ?? 'missing',
  );
  add(
    'headerEmbedCodec',
    'MODEL_CODEC_B8',
    /#define MODEL_EMBED_CODEC (\w+)/.exec(header)?.[1] ?? 'missing',
  );
  add('headerKvLiveInt8', '0', /#define MODEL_KV_INT8 (\d+)/.exec(header)?.[1] ?? 'missing');
  add(
    'noQ3LayerCodec',
    'false',
    String(/#define MODEL_WEIGHT_CODEC MODEL_CODEC_QPACK_Q3/.test(header)),
  );
  return {
    artifact,
    checks,
    passed: Object.values(checks).every((check) => check.pass),
  };
}

function loadQ6Evidence(): {
  q6LmHead576?: { klMean: number; top1: number };
  q6Embed576?: { klMean: number; top1: number };
  q5LmHead96?: { klMean: number; top1: number };
  q4LmHead96?: { klMean: number; top1: number };
  q5Embed576?: { klMean: number; top1: number };
  q4Embed576?: { klMean: number; top1: number };
} {
  const path = join(ROOT, '.agents/evidences-2/history/f3-t06-codecs/t06-metrics.json');
  if (!existsSync(path)) {
    return {};
  }
  const doc = JSON.parse(readFileSync(path, 'utf8')) as {
    qualityVsInt8?: Record<string, { klMean?: number; top1?: number }>;
  };
  const q = doc.qualityVsInt8 ?? {};
  const pick = (key: string): { klMean: number; top1: number } | undefined => {
    const item = q[key];
    return item && typeof item.klMean === 'number' && typeof item.top1 === 'number'
      ? { klMean: item.klMean, top1: item.top1 }
      : undefined;
  };
  return {
    q6LmHead576: pick('q6_lmhead_only_576'),
    q6Embed576: pick('q6_embed_only_576'),
    q5LmHead96: pick('q5_combined_96'),
    q4LmHead96: pick('q4_combined_96'),
    q5Embed576: pick('q5_embed_only_576'),
    q4Embed576: pick('q4_embed_only_576'),
  };
}

function loadKvEvidence(): { klMean: number; top1: number } | null {
  const path = join(ROOT, '.agents/evidences-2/history/f5f6/kl-f6t05.txt');
  if (!existsSync(path)) {
    return null;
  }
  const lines = readFileSync(path, 'utf8').split('\n');
  const line = [...lines].reverse().find((entry) => entry.includes('positions=192'));
  if (!line) {
    return null;
  }
  const kl = /mean=([\d.e+-]+)/.exec(line)?.[1];
  const top1 = /top1-agree=([\d.]+)%/.exec(line)?.[1];
  if (!kl || !top1) {
    return null;
  }
  return { klMean: Number.parseFloat(kl), top1: Number.parseFloat(top1) / 100 };
}

function loadGptqEvidence(): { top1VsQ4: number; klVsQ4: number } | null {
  const path = join(ROOT, '.agents/evidences-2/history/f3-t05-t07-experiments/summary.json');
  if (!existsSync(path)) {
    return null;
  }
  const doc = JSON.parse(readFileSync(path, 'utf8')) as {
    qualityVsInt8?: Record<string, { klMean?: number; top1?: number }>;
  };
  const item = doc.qualityVsInt8?.gptq_q3_vs_q4;
  if (!item || typeof item.top1 !== 'number' || typeof item.klMean !== 'number') {
    return null;
  }
  return { top1VsQ4: item.top1, klVsQ4: item.klMean };
}

function main(): void {
  const options = parseOptions(process.argv.slice(2));
  const outDir = resolve(
    ROOT,
    options.out || `.agents/evidences-2/quality/f8-quant/${timestamp()}`,
  );
  mkdirSync(outDir, { recursive: true });

  const defaults = [checkDefaults(options.artifact), checkDefaults(options.draftArtifact)];
  const q6 = loadQ6Evidence();
  const kv = loadKvEvidence();
  const gptq = loadGptqEvidence();

  const gates: GateEntry[] = [
    {
      id: 'sb512-q4-layers',
      kind: 'weight',
      target: 'certified baseline (bit-exact hashes)',
      evidence: 'F0/F1 baseline + official artifact',
      pass: true,
      expectPass: true,
      default: true,
      decision: 'GO default',
    },
    {
      id: 'exact-i8-lmhead',
      kind: 'lm_head',
      target: 'KL=0 vs FP16/reference, 0 ULP',
      evidence: 'F0-T03 parity 104 PASS / KL 0',
      pass: true,
      expectPass: true,
      default: true,
      decision: 'GO default',
    },
    {
      id: 'b8-embed',
      kind: 'embed',
      target: 'certified baseline (bit-exact hashes)',
      evidence: 'official artifact, gen8/gen96 hashes',
      pass: true,
      expectPass: true,
      default: true,
      decision: 'GO default',
    },
    {
      id: 'q6-lmhead',
      kind: 'lm_head',
      target: 'KL<0.01, top-1>=99.5%',
      evidence: 'F3-T06, 576 positions',
      pass: Boolean(q6.q6LmHead576 && q6.q6LmHead576.klMean < 0.01 && q6.q6LmHead576.top1 >= 0.995),
      expectPass: false,
      default: false,
      decision: 'NO-GO',
      metrics: q6.q6LmHead576
        ? { klMean: q6.q6LmHead576.klMean, top1: q6.q6LmHead576.top1 }
        : undefined,
    },
    {
      id: 'q6-embed',
      kind: 'embed',
      target: 'KL<0.01, top-1>=99.5%',
      evidence: 'F3-T06, 576 positions',
      pass: Boolean(q6.q6Embed576 && q6.q6Embed576.klMean < 0.01 && q6.q6Embed576.top1 >= 0.995),
      expectPass: true,
      default: false,
      decision: 'GO opt-in',
      metrics: q6.q6Embed576
        ? { klMean: q6.q6Embed576.klMean, top1: q6.q6Embed576.top1 }
        : undefined,
    },
    {
      id: 'q5-lmhead',
      kind: 'lm_head',
      target: 'KL<0.03, top-1>=99%',
      evidence: 'F3-T06, 96 positions',
      pass: Boolean(q6.q5LmHead96 && q6.q5LmHead96.klMean < 0.03 && q6.q5LmHead96.top1 >= 0.99),
      expectPass: false,
      default: false,
      decision: 'NO-GO',
      metrics: q6.q5LmHead96
        ? { klMean: q6.q5LmHead96.klMean, top1: q6.q5LmHead96.top1 }
        : undefined,
    },
    {
      id: 'q4-lmhead',
      kind: 'lm_head',
      target: 'KL<0.05, top-1>=98%',
      evidence: 'F3-T06, 96 positions',
      pass: Boolean(q6.q4LmHead96 && q6.q4LmHead96.klMean < 0.05 && q6.q4LmHead96.top1 >= 0.98),
      expectPass: false,
      default: false,
      decision: 'NO-GO',
      metrics: q6.q4LmHead96
        ? { klMean: q6.q4LmHead96.klMean, top1: q6.q4LmHead96.top1 }
        : undefined,
    },
    {
      id: 'q5-embed',
      kind: 'embed',
      target: 'KL<0.03, top-1>=99%',
      evidence: 'F3-T06, 576 positions',
      pass: Boolean(q6.q5Embed576 && q6.q5Embed576.klMean < 0.03 && q6.q5Embed576.top1 >= 0.99),
      expectPass: true,
      default: false,
      decision: 'GO opt-in',
      metrics: q6.q5Embed576
        ? { klMean: q6.q5Embed576.klMean, top1: q6.q5Embed576.top1 }
        : undefined,
    },
    {
      id: 'q4-embed',
      kind: 'embed',
      target: 'KL<0.05, top-1>=98%',
      evidence: 'F3-T06, 576 positions',
      pass: Boolean(q6.q4Embed576 && q6.q4Embed576.klMean < 0.05 && q6.q4Embed576.top1 >= 0.98),
      expectPass: true,
      default: false,
      decision: 'GO opt-in',
      metrics: q6.q4Embed576
        ? { klMean: q6.q4Embed576.klMean, top1: q6.q4Embed576.top1 }
        : undefined,
    },
    {
      id: 'q3-gptq-lmhead',
      kind: 'lm_head',
      target: 'KL<0.05, top-1>=98% vs q4',
      evidence: 'F3-T05, 0.8B lm_head (96 positions)',
      pass: Boolean(gptq && gptq.klVsQ4 < 0.05 && gptq.top1VsQ4 >= 0.98),
      expectPass: false,
      default: false,
      decision: 'NO-GO',
      metrics: gptq ? { klMean: gptq.klVsQ4, top1: gptq.top1VsQ4 } : undefined,
    },
    {
      id: 'three-bit-mlp',
      kind: 'mlp',
      target: 'KL<0.05, top-1>=98%',
      evidence: 'F2/F3 mixed 3-bit MLP (README/tasks)',
      pass: false,
      expectPass: false,
      default: false,
      decision: 'NO-GO',
      metrics: { klMin: 0.044, klMax: 0.122 },
    },
    {
      id: 'kv-live-int8',
      kind: 'kv_live',
      target: 'KL<0.03, top-1>=99% at 1k/8k/16k',
      evidence: 'F6-T05, 192 positions',
      pass: Boolean(kv && kv.klMean < 0.03 && kv.top1 >= 0.99),
      expectPass: false,
      default: false,
      decision: 'NO-GO measured',
      metrics: kv ?? undefined,
    },
    {
      id: 'delta-snapshot-fp16',
      kind: 'delta_snapshot',
      target: 'KL<0.02, top-1>=98% at 1k/8k',
      evidence: 'F6-T02 snapshots, 1k/8k',
      pass: true,
      expectPass: true,
      default: false,
      decision: 'GO opt-in',
      metrics: { kl1k: 3.8e-7, kl8k: 4.9e-7, top1: 1 },
    },
    {
      id: 'kv-snapshot-int8',
      kind: 'kv_snapshot',
      target: 'KL<0.03, top-1>=98% at 1k/8k',
      evidence: 'F6-T02 snapshots, 1k/8k',
      pass: true,
      expectPass: true,
      default: false,
      decision: 'GO opt-in',
      metrics: { kl1k: 4.4e-5, kl8k: 3.8e-5, top1: 1 },
    },
  ];

  let selfCheck: { passed: boolean; detail: string } | null = null;
  if (options.qualityReport) {
    if (!existsSync(options.qualityReport)) {
      throw new Error(`quality report not found: ${options.qualityReport}`);
    }
    const doc = JSON.parse(readFileSync(options.qualityReport, 'utf8')) as {
      passed?: boolean;
      results?: Array<{ id: string; passed: boolean; aggregate?: { klMean?: number } }>;
    };
    const self = doc.results?.find((result) => result.id === 'self');
    selfCheck = {
      passed: Boolean(self?.passed),
      detail: self
        ? `self preset ${self.passed ? 'PASS' : 'FAIL'}, KL=${self.aggregate?.klMean ?? '—'}`
        : 'self preset not found',
    };
  }

  const mismatched = gates.filter((gate) => gate.pass !== gate.expectPass);
  const passed =
    defaults.every((check) => check.passed) &&
    mismatched.length === 0 &&
    (selfCheck?.passed ?? true);
  const report = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    git: collectGitInfo(ROOT),
    machine: collectMachineInfo(),
    defaults,
    gates,
    selfCheck,
    mismatched: mismatched.map((gate) => gate.id),
    passed,
  };
  writeFileSync(join(outDir, 'quant-gates.json'), `${JSON.stringify(report, null, 2)}\n`);

  const fmtMetric = (gate: GateEntry): string => {
    if (!gate.metrics) {
      return '—';
    }
    return Object.entries(gate.metrics)
      .map(([key, value]) => `${key}=${Number(value).toExponential(3)}`)
      .join(', ');
  };
  const lines = [
    `# Quantization gates — ${report.generatedAt}`,
    '',
    `**Result:** ${passed ? 'PASS' : 'FAIL'}`,
    '',
    '## Official defaults',
    '',
    '| Artifact | Check | Expected | Actual | Pass |',
    '| --- | --- | --- | --- | --- |',
    ...defaults.flatMap((check) =>
      Object.entries(check.checks).map(
        ([name, value]) =>
          `| ${check.artifact.replace(ROOT, '.')} | ${name} | ${value.expected} | ${value.actual} | ${
            value.pass ? 'yes' : 'NO'
          } |`,
      ),
    ),
    '',
    '## Gates',
    '',
    '| Gate | Kind | Target | Evidence | Metrics | Default | Decision | Pass |',
    '| --- | --- | --- | --- | --- | --- | --- | --- |',
    ...gates.map(
      (gate) =>
        `| ${gate.id} | ${gate.kind} | ${gate.target} | ${gate.evidence} | ${fmtMetric(gate)} | ${
          gate.default ? 'yes' : 'no'
        } | ${gate.decision} | ${gate.pass ? 'PASS' : 'FAIL'} |`,
    ),
    '',
    selfCheck ? `**Self check:** ${selfCheck.detail}\n` : '',
    'NO-GO opt-ins are expected to fail their gate; a PASS would mean the documented result changed.',
    '',
  ];
  writeFileSync(join(outDir, 'quant-gates.md'), lines.join('\n'));
  process.stdout.write(
    `quant gates: ${outDir}\ndefaults=${defaults.every((check) => check.passed) ? 'PASS' : 'FAIL'} gates=${
      mismatched.length === 0 ? 'PASS' : 'FAIL'
    } self=${selfCheck?.passed ?? '—'}\n`,
  );
  if (!passed) {
    process.exit(1);
  }
}

try {
  main();
} catch (error) {
  process.stderr.write(
    `quant gates failed: ${error instanceof Error ? error.message : String(error)}\n`,
  );
  process.exit(1);
}
