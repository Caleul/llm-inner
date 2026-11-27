/**
 * F8-T01 — single manual smoke entry point (no bun test / CI gate).
 *
 * Validates the official artifacts, native tokenizer, base/hybrid/draft decode
 * hashes, prefix-cache snapshot restore, component profiler and the OpenAI
 * server health/models/chat path. Every step prints PASS/FAIL and the process
 * exits non-zero on the first failure.
 *
 * Usage:
 *   bun run scripts/smoke/run.ts [options]
 *
 * Options:
 *   --artifact=<dir>       27B artifact (default artifacts/qwen3.8-27b)
 *   --draft-artifact=<dir> draft artifact (default artifacts/qwen3.5-0.8b)
 *   --skip-parity          skip the artifact layout checks
 *   --emit                 emit/build single+split temp artifacts (validate-layout)
 *   --skip-tokenizer       skip the C/TS tokenizer comparison
 *   --skip-engine          skip base/hybrid/draft hash runs
 *   --skip-profile         skip the --profile run
 *   --skip-server          skip the HTTP smoke
 *   --server-mode=quick|full  server smoke depth (default quick)
 *   --out=<dir>            evidence dir (default .agents/evidences-2/smoke/f8-<ts>)
 *   --help
 */

import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import {
  type HoldoutReport,
  parseHoldoutReport,
  parseLoadedLine,
  runCommand,
} from '../bench/engine';
import { assert, ROOT, resolveArtifact, startStdioEngine } from './lib';

interface Options {
  artifact: string;
  draftArtifact: string;
  skipParity: boolean;
  emit: boolean;
  skipTokenizer: boolean;
  skipEngine: boolean;
  skipProfile: boolean;
  skipServer: boolean;
  serverMode: 'quick' | 'full';
  out: string;
}

interface StepResult {
  readonly name: string;
  readonly passed: boolean;
  readonly detail: string;
  readonly ms: number;
  readonly data?: Record<string, unknown>;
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
    artifact: resolveArtifact(readOption(argv, 'artifact') ?? 'artifacts/qwen3.8-27b'),
    draftArtifact: resolveArtifact(readOption(argv, 'draft-artifact') ?? 'artifacts/qwen3.5-0.8b'),
    skipParity: argv.includes('--skip-parity'),
    emit: argv.includes('--emit'),
    skipTokenizer: argv.includes('--skip-tokenizer'),
    skipEngine: argv.includes('--skip-engine'),
    skipProfile: argv.includes('--skip-profile'),
    skipServer: argv.includes('--skip-server'),
    serverMode: (readOption(argv, 'server-mode') ?? 'quick') as 'quick' | 'full',
    out: readOption(argv, 'out') ?? '',
  };
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function tail(text: string, lines = 12): string {
  return text.split('\n').slice(-lines).join('\n').trim();
}

async function step(
  name: string,
  fn: () => Promise<{ detail: string; data?: Record<string, unknown> }>,
): Promise<StepResult> {
  const started = performance.now();
  try {
    const result = await fn();
    const ms = performance.now() - started;
    process.stdout.write(`PASS ${name} (${(ms / 1000).toFixed(1)} s) — ${result.detail}\n`);
    return { name, passed: true, detail: result.detail, ms, data: result.data };
  } catch (error) {
    const ms = performance.now() - started;
    const detail = error instanceof Error ? error.message : String(error);
    process.stdout.write(`FAIL ${name} (${(ms / 1000).toFixed(1)} s) — ${detail}\n`);
    return { name, passed: false, detail, ms };
  }
}

async function checkLayout(artifact: string, expectDraft: boolean): Promise<string> {
  const result = await runCommand(
    [process.execPath, 'run', 'scripts/artifact/validate-layout.ts', `--check=${artifact}`],
    { cwd: ROOT, context: 'layout check' },
  );
  if (result.exitCode !== 0) {
    throw new Error(`layout validation failed: ${tail(result.stderr)}`);
  }
  const parsed = JSON.parse(result.stdout) as {
    files?: string[];
    layout?: string;
    draftLibrary?: boolean;
  };
  const files = parsed.files ?? [];
  assert(files.includes('manifest.json'), 'manifest.json missing from artifact');
  assert(files.includes('model.weights'), 'model.weights missing from artifact');
  assert(!files.includes('tokenizer/tokenizer.json'), 'unexpected tokenizer/tokenizer.json');
  assert(!files.includes('plan.json'), 'forbidden plan.json present');
  assert(!files.includes('src/engine_tests.m'), 'forbidden engine_tests.m present');
  assert(
    parsed.draftLibrary === expectDraft,
    `draft library mismatch (expected ${expectDraft}, got ${parsed.draftLibrary})`,
  );
  assert(existsSync(join(artifact, 'bin/engine')), 'bin/engine missing');
  if (expectDraft) {
    assert(existsSync(join(artifact, 'bin/libllm_draft.dylib')), 'libllm_draft.dylib missing');
  }
  return `${files.length} files, layout=${parsed.layout}, draftLib=${parsed.draftLibrary}`;
}

async function checkForbidden(artifact: string): Promise<string> {
  const dir = mkdtempSync(join(tmpdir(), 'llm-inner-forbidden-'));
  try {
    for (const entry of ['manifest.json', 'model.weights', 'src', 'bin']) {
      symlinkSync(join(artifact, entry), join(dir, entry));
    }
    writeFileSync(join(dir, 'plan.json'), '{}\n');
    const result = await runCommand(
      [process.execPath, 'run', 'scripts/artifact/validate-layout.ts', `--check=${dir}`],
      { cwd: ROOT, context: 'forbidden file check' },
    );
    assert(result.exitCode !== 0, 'validator accepted an artifact containing plan.json');
    assert(
      result.combined.includes('plan.json'),
      `validator failed without naming plan.json: ${tail(result.combined)}`,
    );
    return 'plan.json rejected as expected';
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

async function checkEmitLayouts(): Promise<Record<string, unknown>> {
  const result = await runCommand(
    [process.execPath, 'run', 'scripts/artifact/validate-layout.ts', '--draft-lib'],
    { cwd: ROOT, context: 'emit layouts' },
  );
  if (result.exitCode !== 0) {
    throw new Error(`emit/build layouts failed: ${tail(result.stderr)}`);
  }
  const parsed = JSON.parse(result.stdout) as {
    drafts?: boolean;
    results?: Array<{ layout?: string; files?: string[]; draftLibrary?: boolean }>;
  };
  const results = parsed.results ?? [];
  assert(results.length === 2, `expected 2 layouts, got ${results.length}`);
  const layouts = results.map((entry) => entry.layout);
  assert(layouts.includes('single') && layouts.includes('split'), `layouts=${layouts.join(',')}`);
  for (const entry of results) {
    assert(entry.draftLibrary === true, `draft library missing in ${entry.layout}`);
    assert((entry.files ?? []).includes('bin/engine'), `bin/engine missing in ${entry.layout}`);
    assert(
      !(entry.files ?? []).includes('tokenizer/tokenizer.json'),
      `tokenizer.json emitted in ${entry.layout}`,
    );
  }
  return { layouts, files: results.map((entry) => entry.files?.length ?? 0) };
}

async function runEngine(
  artifact: string,
  mode: string,
  gen: number,
  extraArgs: readonly string[] = [],
): Promise<{ report: HoldoutReport; hash: string; loaded: number | null; rss: number | null }> {
  const outDir = mkdtempSync(join(tmpdir(), 'llm-inner-smoke-'));
  const outFile = join(outDir, 'holdout.json');
  const args = [
    join(artifact, 'bin/engine'),
    `--weights=${join(artifact, 'model.weights')}`,
    `--mode=${mode}`,
    '--lmhead=exact_i8',
    '--prompt-index=0',
    `--gen=${gen}`,
    '--warmup',
    '--temp=0',
    `--out=${outFile}`,
    ...extraArgs,
  ];
  try {
    const result = await runCommand(args, { cwd: ROOT, context: `engine ${mode}` });
    if (result.exitCode !== 0 || !existsSync(outFile)) {
      throw new Error(`engine ${mode} failed: ${tail(result.stderr)}`);
    }
    const report = parseHoldoutReport(readFileSync(outFile, 'utf8'));
    const prompt = report.prompts[0];
    assert(prompt, `missing holdout prompt for ${mode}`);
    const loaded = parseLoadedLine(result.combined);
    return {
      report,
      hash: prompt.tokenHash,
      loaded: loaded.loadedSeconds,
      rss: loaded.rssGB,
    };
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
}

async function checkPrefixCache(artifact: string): Promise<Record<string, unknown>> {
  const engine = await startStdioEngine(join(artifact, 'bin/engine'), [
    `--weights=${join(artifact, 'model.weights')}`,
    '--mode=hybrid',
    '--lmhead=exact_i8',
    '--max-ctx=1024',
    '--prefill-b=64',
    '--prefix-cache=2',
  ]);
  try {
    const prefix = new Array(200).fill(1000);
    const first = await engine.generate({
      id: 'prefix-cold',
      tokens: [...prefix, ...new Array(10).fill(1001)],
      maxTokens: 4,
      stopTokens: [248044, 248046],
      temperature: 0,
      cachePrefixLen: 200,
    });
    const second = await engine.generate({
      id: 'prefix-warm',
      tokens: [...prefix, ...new Array(10).fill(1002)],
      maxTokens: 4,
      stopTokens: [248044, 248046],
      temperature: 0,
      cachePrefixLen: 200,
    });
    assert(second.cachedTokens === 200, `expected 200 cached tokens, got ${second.cachedTokens}`);
    assert(second.cacheMode === 'snapshot', `expected snapshot cache, got ${second.cacheMode}`);
    assert(
      second.prefillMs < first.prefillMs * 0.5,
      `warm prefill did not drop (${first.prefillMs.toFixed(1)} -> ${second.prefillMs.toFixed(1)} ms)`,
    );
    return {
      coldPrefillMs: first.prefillMs,
      warmPrefillMs: second.prefillMs,
      cachedTokens: second.cachedTokens,
      cacheMode: second.cacheMode,
    };
  } finally {
    await engine.close();
  }
}

async function checkProfile(artifact: string): Promise<Record<string, unknown>> {
  const result = await runCommand(
    [
      join(artifact, 'bin/engine'),
      `--weights=${join(artifact, 'model.weights')}`,
      '--mode=hybrid',
      '--lmhead=exact_i8',
      '--profile',
      '--max-ctx=1024',
      '--profile-b-max=32',
      '--prefix-cache=0',
    ],
    { cwd: ROOT, context: 'profile' },
  );
  if (result.exitCode !== 0) {
    throw new Error(`profile failed: ${tail(result.stderr)}`);
  }
  const rows = [...result.stdout.matchAll(/B=\s*(\d+) \|/g)].map((match) =>
    Number.parseInt(match[1] ?? '0', 10),
  );
  assert(rows.includes(1), 'profile missing B=1');
  assert(rows.includes(8), 'profile missing B=8');
  assert(rows.includes(32), 'profile missing B=32');
  const loaded = parseLoadedLine(result.combined);
  return { batches: rows, loadedSec: loaded.loadedSeconds, rssGB: loaded.rssGB };
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const outDir = resolve(ROOT, options.out || `.agents/evidences-2/smoke/f8-${timestamp()}`);
  mkdirSync(outDir, { recursive: true });

  process.stdout.write(`smoke: ${options.artifact}\n`);
  const results: StepResult[] = [];
  const run = async (
    name: string,
    fn: () => Promise<{ detail: string; data?: Record<string, unknown> }>,
  ): Promise<boolean> => {
    const result = await step(name, fn);
    results.push(result);
    return result.passed;
  };

  if (!options.skipParity) {
    if (
      !(await run('artifact-27b', async () => ({
        detail: await checkLayout(options.artifact, false),
      })))
    ) {
      return finish(results, outDir);
    }
    if (
      !(await run('artifact-draft', async () => ({
        detail: await checkLayout(options.draftArtifact, true),
      })))
    ) {
      return finish(results, outDir);
    }
    if (
      !(await run('forbidden-file', async () => ({
        detail: await checkForbidden(options.artifact),
      })))
    ) {
      return finish(results, outDir);
    }
    if (options.emit) {
      if (
        !(await run('emit-build', async () => {
          const data = await checkEmitLayouts();
          return {
            detail: `layouts=${(data.layouts as string[]).join(',')} files=${(data.files as number[]).join('/')}`,
            data,
          };
        }))
      ) {
        return finish(results, outDir);
      }
    }
  }

  if (!options.skipTokenizer) {
    if (
      !(await run('tokenizer-c-ts', async () => {
        const out = join(outDir, 'tokenizer');
        const result = await runCommand(
          [
            process.execPath,
            'run',
            'scripts/tokenizer/parity.ts',
            `--artifact=${options.artifact}`,
            `--out=${out}`,
          ],
          { cwd: ROOT, context: 'tokenizer parity' },
        );
        if (result.exitCode !== 0) {
          throw new Error(`tokenizer parity failed: ${tail(result.stderr)}`);
        }
        const report = JSON.parse(result.stdout) as {
          cases?: number;
          qwen?: Record<string, number>;
          llama3?: Record<string, number>;
          officialV2?: Record<string, number>;
        };
        const divergences = [
          ...Object.values(report.qwen ?? {}),
          ...Object.values(report.llama3 ?? {}),
          ...Object.values(report.officialV2 ?? {}),
        ];
        assert(
          divergences.every((value) => value === 0),
          `tokenizer divergences: ${divergences}`,
        );
        return {
          detail: `${report.cases ?? 0} cases, C == TS == JSON (qwen/llama/official)`,
          data: { cases: report.cases },
        };
      }))
    ) {
      return finish(results, outDir);
    }
  }

  if (!options.skipEngine) {
    if (
      !(await run('engine-base', async () => {
        const base = await runEngine(options.artifact, 'base', 8);
        assert(base.hash === '0xaf236237', `base hash ${base.hash} != 0xaf236237`);
        return {
          detail: `hash=${base.hash} decode=${base.report.summary.avgTokSec.toFixed(2)} tok/s RSS=${base.report.summary.rssGB.toFixed(2)} GB loaded=${base.loaded?.toFixed(2)} s`,
          data: { ...base.report.summary, hash: base.hash, loadedSec: base.loaded },
        };
      }))
    ) {
      return finish(results, outDir);
    }
    if (
      !(await run('engine-hybrid', async () => {
        const hybrid8 = await runEngine(options.artifact, 'hybrid', 8);
        const hybrid96 = await runEngine(options.artifact, 'hybrid', 96);
        assert(hybrid8.hash === '0xaf236237', `hybrid gen8 hash ${hybrid8.hash}`);
        assert(hybrid96.hash === '0x4710351a', `hybrid gen96 hash ${hybrid96.hash}`);
        return {
          detail: `gen8=${hybrid8.hash} gen96=${hybrid96.hash} decode=${hybrid96.report.summary.avgTokSec.toFixed(2)} tok/s`,
          data: {
            gen8: hybrid8.report.summary,
            gen96: hybrid96.report.summary,
            hashes: [hybrid8.hash, hybrid96.hash],
          },
        };
      }))
    ) {
      return finish(results, outDir);
    }
    if (
      !(await run('engine-draft', async () => {
        const draft = await runEngine(options.artifact, 'draft', 8, [
          `--draft-artifact=${options.draftArtifact}`,
          '--draft-d=3',
        ]);
        assert(draft.hash === '0xaf236237', `draft hash ${draft.hash}`);
        return {
          detail: `lossless hash=${draft.hash} decode=${draft.report.summary.avgTokSec.toFixed(2)} tok/s`,
          data: { ...draft.report.summary, hash: draft.hash },
        };
      }))
    ) {
      return finish(results, outDir);
    }
    if (
      !(await run('prefix-cache', async () => {
        const data = await checkPrefixCache(options.artifact);
        return {
          detail: `cached=${data.cachedTokens} mode=${data.cacheMode} prefill ${Number(data.coldPrefillMs).toFixed(0)}→${Number(data.warmPrefillMs).toFixed(0)} ms`,
          data,
        };
      }))
    ) {
      return finish(results, outDir);
    }
  }

  if (!options.skipProfile) {
    if (
      !(await run('profile', async () => {
        const data = await checkProfile(options.artifact);
        return {
          detail: `B=${(data.batches as number[]).join(',')} loaded=${String(data.loadedSec)} s`,
          data,
        };
      }))
    ) {
      return finish(results, outDir);
    }
  }

  if (!options.skipServer) {
    if (
      !(await run('server', async () => {
        const result = await runCommand(
          [
            process.execPath,
            'run',
            'scripts/smoke/chat.ts',
            `--artifact=${options.artifact}`,
            '--max-ctx=8192',
            `--profile=${options.serverMode}`,
            `--out=${join(outDir, 'chat.json')}`,
          ],
          { cwd: ROOT, context: 'server smoke' },
        );
        if (result.exitCode !== 0) {
          throw new Error(`server smoke failed: ${tail(result.stderr, 20)}`);
        }
        let summary = result.stdout.trim().split('\n').at(-1) ?? '';
        if (existsSync(join(outDir, 'chat.json'))) {
          const report = JSON.parse(readFileSync(join(outDir, 'chat.json'), 'utf8')) as {
            passed?: boolean;
            checks?: Array<{ name: string; passed: boolean }>;
          };
          summary = `${report.checks?.filter((check) => check.passed).length ?? 0}/${
            report.checks?.length ?? 0
          } checks`;
        }
        return { detail: summary };
      }))
    ) {
      return finish(results, outDir);
    }
  }

  return finish(results, outDir);
}

function finish(results: readonly StepResult[], outDir: string): void {
  const passed = results.every((result) => result.passed);
  const report = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    passed,
    results,
  };
  writeFileSync(join(outDir, 'smoke.json'), `${JSON.stringify(report, null, 2)}\n`);
  const lines = [
    `# Smoke — ${report.generatedAt}`,
    '',
    `**Result:** ${passed ? 'PASS' : 'FAIL'}`,
    '',
    '| Step | Result | Time | Detail |',
    '| --- | --- | ---: | --- |',
    ...results.map(
      (result) =>
        `| ${result.name} | ${result.passed ? 'PASS' : 'FAIL'} | ${(result.ms / 1000).toFixed(
          1,
        )} s | ${result.detail.replace(/\|/g, '\\|')} |`,
    ),
    '',
  ];
  writeFileSync(join(outDir, 'smoke.md'), lines.join('\n'));
  process.stdout.write(`smoke evidence: ${outDir}\nresult=${passed ? 'PASS' : 'FAIL'}\n`);
  if (!passed) {
    process.exit(1);
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`smoke failed: ${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
