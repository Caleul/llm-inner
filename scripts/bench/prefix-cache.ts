/**
 * Prefix-cache policy benchmark (F6-T01).
 *
 * Spawns the artifact engine in --serve-stdio mode and drives synthetic chat
 * traffic over token ids, so no tokenizer is involved. Three scenarios:
 *
 *   chat   five conversations sharing a 512-token system prefix, three turns
 *          each; reports request/token hit rate for a given slot count.
 *   slots  N distinct 1k prompts per slot count; reports RSS growth and the
 *          snapshot bytes reported by the engine at exit.
 *   long   one 8k prompt with 1 and 2 slots; reports RSS and snapshot bytes.
 *
 * Usage:
 *   bun run scripts/bench/prefix-cache.ts --scenario=chat --slots=2,5
 *   bun run scripts/bench/prefix-cache.ts --scenario=all --out=.agents/evidences-2/bench/f6/prefix-cache
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { assertNoConcurrentEngines } from './guard';

interface Options {
  readonly scenario: 'chat' | 'slots' | 'long' | 'all';
  readonly slots: readonly number[];
  readonly artifact: string;
  readonly outDir: string;
  readonly mode: string;
  readonly maxTokens: number;
  readonly snapshot: string;
  readonly snapshotKv: string;
  readonly order: 'contiguous' | 'interleaved';
}

interface RequestSpec {
  readonly id: string;
  readonly label: string;
  readonly tokens: readonly number[];
  readonly cachePrefixLen: number;
}

interface RequestResult {
  readonly id: string;
  readonly label: string;
  readonly promptTokens: number;
  readonly cachedTokens: number;
  readonly cacheMode: string;
  readonly prefillMs: number;
  readonly rssGB: number;
  readonly generated: readonly number[];
}

interface RunResult {
  readonly requestedSlots: number;
  readonly slots: number;
  readonly maxCtx: number;
  readonly ready: { rssGB: number; loadSec: number; prefixCacheSlots: number };
  readonly requests: readonly RequestResult[];
  readonly prefixStats: {
    slots: number;
    count: number;
    saves: number;
    evictions: number;
    liveHits: number;
    snapshotHits: number;
    misses: number;
    bytesMB: number;
  } | null;
  readonly wallSec: number;
}

interface Report {
  readonly generatedAt: string;
  readonly artifact: string;
  readonly mode: string;
  readonly order: string;
  readonly runs: readonly RunResult[];
  readonly chat?: {
    readonly bySlots: Readonly<Record<string, { requestHitRate: number; tokenHitRate: number }>>;
    readonly verdict: string;
  };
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
  const scenario = (readOption(argv, 'scenario') ?? 'all') as Options['scenario'];
  if (!['chat', 'slots', 'long', 'all'].includes(scenario)) {
    throw new Error(`Invalid --scenario=${scenario}`);
  }
  const slots = (readOption(argv, 'slots') ?? '0,1,2,5')
    .split(',')
    .map((x) => Number.parseInt(x, 10))
    .filter((x) => Number.isFinite(x));
  return {
    scenario,
    slots,
    artifact: readOption(argv, 'artifact') ?? 'artifacts/qwen3.8-27b',
    outDir: readOption(argv, 'out') ?? '.agents/evidences-2/bench/f6/prefix-cache',
    mode: readOption(argv, 'mode') ?? 'base',
    maxTokens: Number(readOption(argv, 'max-tokens') ?? '2'),
    snapshot: readOption(argv, 'snapshot') ?? 'fp32',
    snapshotKv: readOption(argv, 'snapshot-kv') ?? 'fp16',
    order: (readOption(argv, 'order') ?? 'contiguous') as Options['order'],
  };
}

const ENGINE = 'bin/engine';

function tokenRange(base: number, count: number): number[] {
  return Array.from({ length: count }, (_, i) => base + i);
}

function chatRequests(turns: number, convs: number, order: Options['order']): RequestSpec[] {
  const system = tokenRange(1000, 512);
  const specs: RequestSpec[] = [];
  for (let c = 0; c < convs; c += 1) {
    const history: number[] = [];
    for (let t = 0; t < turns; t += 1) {
      const user = tokenRange(2000 + c * 1000 + t * 64, 64);
      const prompt = [...system, ...history, ...user];
      specs.push({
        id: `c${c}t${t}`,
        label: `conv${c}/turn${t}`,
        tokens: prompt,
        cachePrefixLen: system.length,
      });
      history.push(...user, 100 + c * 10 + t, 200 + c * 10 + t);
    }
  }
  if (order === 'interleaved') {
    specs.sort((a, b) => {
      const ta = Number(a.id.slice(a.id.indexOf('t') + 1));
      const tb = Number(b.id.slice(b.id.indexOf('t') + 1));
      if (ta !== tb) {
        return ta - tb;
      }
      return Number(a.id.slice(1, a.id.indexOf('t'))) - Number(b.id.slice(1, b.id.indexOf('t')));
    });
  }
  return specs;
}

function slotsRequests(slots: number): RequestSpec[] {
  const count = Math.max(slots, 1);
  return Array.from({ length: count }, (_, i) => ({
    id: `s${i}`,
    label: `snapshot${i}`,
    tokens: tokenRange(5000 + i * 2000, 1024),
    cachePrefixLen: 1008,
  }));
}

function longRequests(): RequestSpec[] {
  return [
    {
      id: 'long8k',
      label: 'long-8k',
      tokens: tokenRange(10000, 8000),
      cachePrefixLen: 7984,
    },
  ];
}

async function runEngine(
  options: Options,
  slots: number,
  maxCtx: number,
  specs: readonly RequestSpec[],
): Promise<RunResult> {
  assertNoConcurrentEngines(`prefix-cache slots=${slots}`);
  const args = [
    join(options.artifact, ENGINE),
    `--weights-dir=${options.artifact}`,
    '--serve-stdio',
    `--prefix-cache=${slots}`,
    `--max-ctx=${maxCtx}`,
    '--prefill-b=256',
    `--mode=${options.mode}`,
    `--lmhead=exact_i8`,
    '--temp=0',
    `--prefix-snapshot=${options.snapshot}`,
    `--prefix-snapshot-kv=${options.snapshotKv}`,
  ];
  const started = performance.now();
  const proc = Bun.spawn(args, { stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' });
  const stderrChunks: string[] = [];
  const stderrReader = proc.stderr.getReader();
  const stderrTask = (async () => {
    const decoder = new TextDecoder();
    for (;;) {
      const { value, done } = await stderrReader.read();
      if (done) {
        break;
      }
      stderrChunks.push(decoder.decode(value));
    }
  })();

  const writer = proc.stdin;
  const reader = proc.stdout.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  const ready = { rssGB: 0, loadSec: 0, prefixCacheSlots: 0 };
  const results: RequestResult[] = [];
  let pendingSpec: RequestSpec | null = null;

  const send = async (spec: RequestSpec) => {
    pendingSpec = spec;
    writer.write(
      `${JSON.stringify({
        id: spec.id,
        tokens: spec.tokens,
        cachePrefixLen: spec.cachePrefixLen,
        maxTokens: options.maxTokens,
        temperature: 0,
      })}\n`,
    );
    await writer.flush();
  };

  const handleLine = (line: string): boolean => {
    if (!line.startsWith('{')) {
      return false;
    }
    let event: Record<string, unknown>;
    try {
      event = JSON.parse(line) as Record<string, unknown>;
    } catch {
      return false;
    }
    const type = event.type;
    if (type === 'ready') {
      ready.rssGB = Number(event.rssGB ?? 0);
      ready.loadSec = Number(event.loadSec ?? 0);
      ready.prefixCacheSlots = Number(event.prefixCacheSlots ?? 0);
      return true;
    }
    if (type === 'token' && pendingSpec) {
      const bucket = results.find((r) => r.id === pendingSpec?.id);
      if (bucket) {
        (bucket.generated as number[]).push(Number(event.tokenId));
      }
      return true;
    }
    if (type === 'done' && pendingSpec) {
      results.push({
        id: pendingSpec.id,
        label: pendingSpec.label,
        promptTokens: Number(event.promptTokens ?? 0),
        cachedTokens: Number(event.cachedTokens ?? 0),
        cacheMode: String(event.cacheMode ?? 'none'),
        prefillMs: Number(event.prefillMs ?? 0),
        rssGB: Number(event.rssGB ?? 0),
        generated: [],
      });
      pendingSpec = null;
      return true;
    }
    if (type === 'error') {
      throw new Error(`engine error (${String(event.id)}): ${String(event.message)}`);
    }
    return false;
  };

  await send(specs[0] as RequestSpec);
  let next = 1;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    for (;;) {
      const idx = buffer.indexOf('\n');
      if (idx < 0) {
        break;
      }
      const line = buffer.slice(0, idx).trim();
      buffer = buffer.slice(idx + 1);
      if (!line) {
        continue;
      }
      const isDone = handleLine(line);
      if (isDone && pendingSpec === null && next < specs.length && line.includes('"type":"done"')) {
        await send(specs[next] as RequestSpec);
        next += 1;
      }
    }
    if (next >= specs.length && results.length >= specs.length) {
      // Drain naturally: closing stdin ends the loop after the last done.
      break;
    }
  }
  writer.end();
  const exitCode = await proc.exited;
  await stderrTask;
  const wallSec = (performance.now() - started) / 1000;
  if (exitCode !== 0) {
    throw new Error(`engine exited ${exitCode}: ${stderrChunks.join('').slice(-2000)}`);
  }
  const stderrText = stderrChunks.join('');
  const statsMatch = stderrText.match(
    /\[prefix-cache\] slots=(\d+) count=(\d+) saves=(\d+) evictions=(\d+) liveHits=(\d+) snapshotHits=(\d+) misses=(\d+) bytes=(\d+) MB/,
  );
  const prefixStats = statsMatch
    ? {
        slots: Number(statsMatch[1]),
        count: Number(statsMatch[2]),
        saves: Number(statsMatch[3]),
        evictions: Number(statsMatch[4]),
        liveHits: Number(statsMatch[5]),
        snapshotHits: Number(statsMatch[6]),
        misses: Number(statsMatch[7]),
        bytesMB: Number(statsMatch[8]),
      }
    : null;
  return {
    requestedSlots: slots,
    slots: ready.prefixCacheSlots || slots,
    maxCtx,
    ready,
    requests: results,
    prefixStats,
    wallSec,
  };
}

function summarizeChat(runs: readonly RunResult[]) {
  const bySlots: Record<string, { requestHitRate: number; tokenHitRate: number }> = {};
  for (const run of runs) {
    const reqs = run.requests;
    const hits = reqs.filter((r) => r.cacheMode !== 'none').length;
    const cached = reqs.reduce((a, r) => a + r.cachedTokens, 0);
    const prompt = reqs.reduce((a, r) => a + r.promptTokens, 0);
    bySlots[String(run.slots)] = {
      requestHitRate: hits / reqs.length,
      tokenHitRate: prompt > 0 ? cached / prompt : 0,
    };
  }
  const keys = Object.keys(bySlots).sort((a, b) => Number(a) - Number(b));
  const best = bySlots[keys[keys.length - 1] ?? '0'];
  const two = bySlots['2'];
  let verdict = 'no 2-slot run';
  if (best && two) {
    const delta = two.tokenHitRate - best.tokenHitRate;
    verdict =
      delta >= -0.05
        ? `PASS: 2 slots token hit rate ${(two.tokenHitRate * 100).toFixed(1)}% vs ${(best.tokenHitRate * 100).toFixed(1)}% (+${(delta * 100).toFixed(1)} pp)`
        : `FAIL: 2 slots token hit rate ${(two.tokenHitRate * 100).toFixed(1)}% vs ${(best.tokenHitRate * 100).toFixed(1)}% (${(delta * 100).toFixed(1)} pp)`;
  }
  return { bySlots, verdict };
}

function markdown(report: Report): string {
  const lines = [
    '# Prefix-cache policy (F6-T01)',
    '',
    `Generated: ${report.generatedAt}`,
    `Artifact: ${report.artifact} | mode=${report.mode}`,
    '',
  ];
  for (const run of report.runs) {
    lines.push(
      `## slots=${run.slots}${run.requestedSlots !== run.slots ? ` (requested ${run.requestedSlots}, budget-clamped)` : ''} maxCtx=${run.maxCtx} (${run.wallSec.toFixed(1)} s)`,
    );
    lines.push('');
    lines.push(
      `ready: rss=${run.ready.rssGB.toFixed(2)} GB load=${run.ready.loadSec.toFixed(2)} s slots=${run.ready.prefixCacheSlots}`,
    );
    if (run.prefixStats) {
      const s = run.prefixStats;
      lines.push(
        `prefix: count=${s.count} saves=${s.saves} evictions=${s.evictions} liveHits=${s.liveHits} snapshotHits=${s.snapshotHits} misses=${s.misses} bytes=${s.bytesMB} MB`,
      );
    }
    lines.push('');
    lines.push('| id | prompt | cached | mode | prefill ms | rss GB |');
    lines.push('| --- | ---: | ---: | --- | ---: | ---: |');
    for (const r of run.requests) {
      lines.push(
        `| ${r.label} | ${r.promptTokens} | ${r.cachedTokens} | ${r.cacheMode} | ${r.prefillMs.toFixed(1)} | ${r.rssGB.toFixed(2)} |`,
      );
    }
    lines.push('');
  }
  if (report.chat) {
    lines.push('## Chat hit rate');
    lines.push('');
    for (const [slots, stats] of Object.entries(report.chat.bySlots)) {
      lines.push(
        `- slots=${slots}: request ${(stats.requestHitRate * 100).toFixed(1)}% | token ${(stats.tokenHitRate * 100).toFixed(1)}%`,
      );
    }
    lines.push('');
    lines.push(report.chat.verdict);
    lines.push('');
  }
  return lines.join('\n');
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const generatedAt = new Date().toISOString();
  const runs: RunResult[] = [];
  const scenario = options.scenario;
  if (scenario === 'chat' || scenario === 'all') {
    const specs = chatRequests(3, 5, options.order);
    for (const slots of options.slots) {
      runs.push(await runEngine(options, slots, 4096, specs));
    }
  }
  if (scenario === 'slots' || scenario === 'all') {
    for (const slots of options.slots) {
      runs.push(await runEngine(options, slots, 4096, slotsRequests(slots)));
    }
  }
  if (scenario === 'long' || scenario === 'all') {
    for (const slots of options.slots) {
      runs.push(await runEngine(options, slots, 8192, longRequests()));
    }
  }
  const chatRuns = runs.filter((r) => r.maxCtx === 4096 && r.requests.length === 15);
  const report: Report = {
    generatedAt,
    artifact: options.artifact,
    mode: options.mode,
    order: options.order,
    runs,
    ...(chatRuns.length > 0 ? { chat: summarizeChat(chatRuns) } : {}),
  };
  mkdirSync(options.outDir, { recursive: true });
  writeFileSync(join(options.outDir, 'report.json'), `${JSON.stringify(report, null, 2)}\n`);
  writeFileSync(join(options.outDir, 'report.md'), `${markdown(report)}\n`);
  process.stdout.write(`${markdown(report)}\n`);
}

await main();
