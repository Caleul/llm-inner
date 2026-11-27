import { assertNoConcurrentEngines } from './guard';

export interface TraceMetrics {
  readonly cpuEncodeMs: number;
  readonly cpuCommitMs: number;
  readonly waitMs: number;
  readonly gpuMs: number;
  readonly idleMs: number;
  readonly cbWallMs: number;
  readonly hostMs: number;
  readonly dispatches: number;
  readonly setBufferCalls: number;
  readonly setBytesCalls: number;
  readonly commandBuffers: number;
}

export interface EngineMetrics {
  readonly promptTokens: number;
  readonly cachedTokens: number;
  readonly cacheMode: string;
  readonly generatedTokens: number;
  readonly prefillMs: number;
  readonly decodeMs: number;
  readonly decodeTokSec: number;
  readonly tokPerStep: number;
  readonly rssGB: number;
  readonly lockedGB: number;
  readonly tracePrefill: TraceMetrics | null;
  readonly traceDecode: TraceMetrics | null;
}

export interface HoldoutPromptReport {
  readonly name: string;
  readonly tokenHash: string;
  readonly decodeMs: number;
  readonly decodeMsPerTok: number;
  readonly decodeTokSec: number;
  readonly verSteps: number;
  readonly meanTokPerStep: number;
  readonly mtpAcc: number;
  readonly mtpProp: number;
  readonly ngAcc: number;
  readonly ngProp: number;
  readonly altWins: number;
  readonly verMsPerStep: number;
  readonly mtpMsPerStep: number;
  readonly generatedText: string;
  readonly tracePrefill: TraceMetrics | null;
  readonly traceDecode: TraceMetrics | null;
}

export interface HoldoutReport {
  readonly mode: string;
  readonly lmhead: string;
  readonly deltaMode: string;
  readonly genTokens: number;
  readonly prompts: readonly HoldoutPromptReport[];
  readonly summary: {
    readonly avgMsPerTok: number;
    readonly avgTokSec: number;
    readonly meanTokPerStep: number;
    readonly verMsPerStep: number;
    readonly mtpMsPerStep: number;
    readonly altWins: number;
    readonly effReadGBPerTok: number;
    readonly rssGB: number;
  };
}

export interface ProcessResult {
  readonly command: readonly string[];
  readonly exitCode: number;
  readonly wallMs: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly combined: string;
}

export async function runCommand(
  command: readonly string[],
  options: { readonly cwd: string; readonly context: string; readonly guard?: boolean },
): Promise<ProcessResult> {
  if (options.guard !== false) {
    assertNoConcurrentEngines(options.context);
  }
  const started = performance.now();
  const proc = Bun.spawn([...command], {
    cwd: options.cwd,
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  const exitCode = await proc.exited;
  const wallMs = performance.now() - started;
  if (options.guard !== false) {
    assertNoConcurrentEngines(`${options.context} (post-run)`);
  }
  return { command, exitCode, wallMs, stdout, stderr, combined: `${stdout}\n${stderr}` };
}

export function parseTraceMetrics(text: string, phase: 'pf' | 'dec'): TraceMetrics | null {
  const pattern = new RegExp(
    `trace ${phase} enc=(-?[\\d.]+) commit=(-?[\\d.]+) wait=(-?[\\d.]+) gpu=(-?[\\d.]+) ` +
      `oth=(-?[\\d.]+) cb=(-?[\\d.]+) host=(-?[\\d.]+) disp=(\\d+) setB=(\\d+) setBy=(\\d+) cbs=(\\d+)`,
  );
  const match = pattern.exec(text);
  if (!match) {
    return null;
  }
  const value = (index: number): number => Number.parseFloat(match[index] ?? '0');
  const count = (index: number): number => Number.parseInt(match[index] ?? '0', 10);
  return {
    cpuEncodeMs: value(1),
    cpuCommitMs: value(2),
    waitMs: value(3),
    gpuMs: value(4),
    idleMs: value(5),
    cbWallMs: value(6),
    hostMs: value(7),
    dispatches: count(8),
    setBufferCalls: count(9),
    setBytesCalls: count(10),
    commandBuffers: count(11),
  };
}

export function parseDirectMetrics(output: string): EngineMetrics | null {
  const line = output.split('\n').find((entry) => entry.includes('[metrics]'));
  if (!line) {
    return null;
  }
  const head =
    /prompt=(\d+) tok \(cached=(\d+) ([^)]+)\) \| gen=(\d+) tok \| prefill=([\d.]+) ms \| decode=([\d.]+) ms \(([\d.]+) tok\/s\) \| tok\/step=([\d.]+) \| RSS=([\d.]+) GB \| Locked=([\d.]+) GB/.exec(
      line,
    );
  if (!head) {
    return null;
  }
  const num = (index: number): number => Number.parseFloat(head[index] ?? '0');
  const int = (index: number): number => Number.parseInt(head[index] ?? '0', 10);
  return {
    promptTokens: int(1),
    cachedTokens: int(2),
    cacheMode: head[3] ?? 'none',
    generatedTokens: int(4),
    prefillMs: num(5),
    decodeMs: num(6),
    decodeTokSec: num(7),
    tokPerStep: num(8),
    rssGB: num(9),
    lockedGB: num(10),
    tracePrefill: parseTraceMetrics(line, 'pf'),
    traceDecode: parseTraceMetrics(line, 'dec'),
  };
}

export function parseLoadedLine(output: string): {
  loadedSeconds: number | null;
  rssGB: number | null;
} {
  const loaded = /Loaded in ([\d.]+) s/.exec(output);
  const rss = /Loaded in [\d.]+ s[^\n]*RSS=([\d.]+) GB/.exec(output);
  return {
    loadedSeconds: loaded ? Number.parseFloat(loaded[1] ?? '0') : null,
    rssGB: rss ? Number.parseFloat(rss[1] ?? '0') : null,
  };
}

export function parsePrefillLines(output: string): number[] {
  const values: number[] = [];
  const pattern = /Prefill: ([\d.]+) ms \(([\d.]+) tok\/s\)/g;
  for (const match of output.matchAll(pattern)) {
    values.push(Number.parseFloat(match[1] ?? '0'));
  }
  return values;
}

export function parseTokenHashes(output: string): string[] {
  return [...output.matchAll(/hash=(0x[0-9a-f]+)/g)].map((match) => match[1] ?? '');
}

function toTrace(value: unknown): TraceMetrics | null {
  if (!value || typeof value !== 'object') {
    return null;
  }
  const trace = value as Record<string, unknown>;
  const num = (key: string): number =>
    typeof trace[key] === 'number' ? (trace[key] as number) : 0;
  return {
    cpuEncodeMs: num('cpuEncodeMs'),
    cpuCommitMs: num('cpuCommitMs'),
    waitMs: num('waitMs'),
    gpuMs: num('gpuMs'),
    idleMs: num('idleMs'),
    cbWallMs: num('cbWallMs'),
    hostMs: num('hostMs'),
    dispatches: num('dispatches'),
    setBufferCalls: num('setBufferCalls'),
    setBytesCalls: num('setBytesCalls'),
    commandBuffers: num('commandBuffers'),
  };
}

export function parseHoldoutReport(jsonText: string): HoldoutReport {
  const raw = JSON.parse(jsonText) as Record<string, unknown>;
  const promptsRaw = Array.isArray(raw.prompts) ? raw.prompts : [];
  const prompts = promptsRaw.map((item): HoldoutPromptReport => {
    const prompt = item as Record<string, unknown>;
    const num = (key: string): number =>
      typeof prompt[key] === 'number' ? (prompt[key] as number) : 0;
    return {
      name: String(prompt.name ?? 'unknown'),
      tokenHash: String(prompt.tokenHash ?? ''),
      decodeMs: num('decodeMs'),
      decodeMsPerTok: num('decodeMsPerTok'),
      decodeTokSec: num('decodeTokSec'),
      verSteps: num('verSteps'),
      meanTokPerStep: num('meanTokPerStep'),
      mtpAcc: num('mtpAcc'),
      mtpProp: num('mtpProp'),
      ngAcc: num('ngAcc'),
      ngProp: num('ngProp'),
      altWins: num('altWins'),
      verMsPerStep: num('verMsPerStep'),
      mtpMsPerStep: num('mtpMsPerStep'),
      generatedText: String(prompt.generatedText ?? ''),
      tracePrefill: toTrace(prompt.tracePrefill),
      traceDecode: toTrace(prompt.traceDecode),
    };
  });
  const summaryRaw =
    raw.summary && typeof raw.summary === 'object' ? (raw.summary as Record<string, unknown>) : {};
  const summaryNum = (key: string): number =>
    typeof summaryRaw[key] === 'number' ? (summaryRaw[key] as number) : 0;
  return {
    mode: String(raw.mode ?? ''),
    lmhead: String(raw.lmhead ?? ''),
    deltaMode: String(raw.deltaMode ?? ''),
    genTokens: summaryNum('genTokens') || Number.parseInt(String(raw.genTokens ?? 0), 10),
    prompts,
    summary: {
      avgMsPerTok: summaryNum('avgMsPerTok'),
      avgTokSec: summaryNum('avgTokSec'),
      meanTokPerStep: summaryNum('meanTokPerStep'),
      verMsPerStep: summaryNum('verMsPerStep'),
      mtpMsPerStep: summaryNum('mtpMsPerStep'),
      altWins: summaryNum('altWins'),
      effReadGBPerTok: summaryNum('effReadGBPerTok'),
      rssGB: summaryNum('rssGB'),
    },
  };
}

export function median(values: readonly number[]): number {
  if (values.length === 0) {
    return Number.NaN;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[middle] ?? Number.NaN;
  }
  return ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2;
}

export function spreadPct(values: readonly number[]): number {
  if (values.length < 2) {
    return 0;
  }
  const center = median(values);
  if (!Number.isFinite(center) || center === 0) {
    return 0;
  }
  return ((Math.max(...values) - Math.min(...values)) / center) * 100;
}
