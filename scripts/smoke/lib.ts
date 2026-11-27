/**
 * Shared helpers for the manual smoke scripts (F8).
 *
 * These helpers intentionally use the real CLI/server binaries; they are not a
 * test suite. Every failure is surfaced as an exception with a readable tail of
 * the process output so the caller can exit non-zero.
 */

import { resolve } from 'node:path';

export const ROOT = resolve(import.meta.dir, '../..');

export interface ServerOptions {
  readonly artifact: string;
  readonly host?: string;
  readonly port?: number;
  readonly maxCtx?: number;
  readonly prefillB?: number;
  readonly prefixCache?: number;
  readonly mode?: string;
  readonly extraArgs?: readonly string[];
}

export interface ServerHandle {
  readonly baseUrl: string;
  readonly port: number;
  readonly proc: Bun.Subprocess<'ignore', 'pipe', 'pipe'>;
  readonly logs: () => { stdout: string; stderr: string };
  readonly stop: () => Promise<void>;
}

export interface JsonResponse {
  readonly status: number;
  readonly body: unknown;
  readonly text: string;
}

const START_TIMEOUT_MS = 180_000;

export function resolveArtifact(path: string): string {
  return resolve(ROOT, path);
}

export async function freePort(): Promise<number> {
  const server = Bun.serve({
    port: 0,
    hostname: '127.0.0.1',
    fetch: () => new Response('ok'),
  });
  const port = server.port ?? 0;
  server.stop(true);
  if (!port) {
    throw new Error('could not allocate a local TCP port');
  }
  return port;
}

function tail(text: string, lines = 30): string {
  return text.split('\n').slice(-lines).join('\n');
}

export async function startServer(options: ServerOptions): Promise<ServerHandle> {
  const artifact = resolveArtifact(options.artifact);
  const port = options.port ?? (await freePort());
  const args = [
    process.execPath,
    'run',
    'src/cli/cli.router.ts',
    'compiler',
    'serve',
    `--artifact=${artifact}`,
    `--host=${options.host ?? '127.0.0.1'}`,
    `--port=${port}`,
    `--mode=${options.mode ?? 'hybrid'}`,
    `--max-ctx=${options.maxCtx ?? 8192}`,
    `--prefill-b=${options.prefillB ?? 256}`,
    `--prefix-cache=${options.prefixCache ?? 2}`,
    ...(options.extraArgs ?? []),
  ];
  const proc = Bun.spawn(args, {
    cwd: ROOT,
    stdin: 'ignore',
    stdout: 'pipe',
    stderr: 'pipe',
  });
  let stdout = '';
  let stderr = '';
  let exited = false;
  const stdoutStream = proc.stdout.getReader();
  const stderrStream = proc.stderr.getReader();
  const stdoutReader = (async () => {
    const decoder = new TextDecoder();
    while (true) {
      const { value, done } = await stdoutStream.read();
      if (done) {
        break;
      }
      stdout += decoder.decode(value, { stream: true });
    }
  })();
  const stderrReader = (async () => {
    const decoder = new TextDecoder();
    while (true) {
      const { value, done } = await stderrStream.read();
      if (done) {
        break;
      }
      stderr += decoder.decode(value, { stream: true });
    }
  })();
  void proc.exited.then(() => {
    exited = true;
  });

  const baseUrl = `http://${options.host ?? '127.0.0.1'}:${port}`;
  const deadline = Date.now() + START_TIMEOUT_MS;
  let lastError = '';
  while (Date.now() < deadline) {
    if (exited) {
      await Promise.all([stdoutReader, stderrReader]);
      throw new Error(
        `server exited before /health (code ${proc.exitCode})\nstdout:\n${tail(stdout)}\nstderr:\n${tail(stderr)}`,
      );
    }
    try {
      const response = await fetch(`${baseUrl}/health`, {
        signal: AbortSignal.timeout(2_000),
      });
      if (response.ok) {
        const health = (await response.json()) as {
          status?: string;
          worker?: { loadSec?: number };
        };
        if (health.status === 'ok') {
          return {
            baseUrl,
            port,
            proc,
            logs: () => ({ stdout, stderr }),
            stop: async () => {
              if (!exited) {
                proc.kill('SIGTERM');
                const stopped = await Promise.race([
                  proc.exited.then(() => true),
                  new Promise<boolean>((done) => setTimeout(() => done(false), 20_000)),
                ]);
                if (!stopped) {
                  proc.kill('SIGKILL');
                  await proc.exited;
                }
              }
              // The native worker inherits stderr; if it outlives the server its
              // pipe stays open and the readers never finish. Bound the wait and
              // cancel the streams so pending reads do not keep Bun alive.
              await Promise.race([Promise.all([stdoutReader, stderrReader]), Bun.sleep(2_000)]);
              await Promise.allSettled([stdoutStream.cancel(), stderrStream.cancel()]);
              await Promise.race([Promise.all([stdoutReader, stderrReader]), Bun.sleep(1_000)]);
            },
          };
        }
      }
      lastError = `health status ${response.status}`;
    } catch (error) {
      lastError = error instanceof Error ? error.message : String(error);
    }
    await Bun.sleep(400);
  }
  proc.kill('SIGKILL');
  await Promise.all([stdoutReader, stderrReader]);
  throw new Error(
    `server did not become healthy in ${START_TIMEOUT_MS} ms (${lastError})\nstdout:\n${tail(
      stdout,
    )}\nstderr:\n${tail(stderr)}`,
  );
}

export async function requestJson(
  url: string,
  init: RequestInit = {},
  timeoutMs = 600_000,
): Promise<JsonResponse> {
  const response = await fetch(url, {
    ...init,
    signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await response.text();
  let body: unknown = null;
  try {
    body = JSON.parse(text);
  } catch {
    body = null;
  }
  return { status: response.status, body, text };
}

export async function postJson(
  url: string,
  payload: unknown,
  timeoutMs = 600_000,
): Promise<JsonResponse> {
  return requestJson(
    url,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
    },
    timeoutMs,
  );
}

export interface SseResult {
  readonly text: string;
  readonly content: string;
  readonly finishReason: string | null;
  readonly chunks: number;
  readonly sawDone: boolean;
  readonly raw: string;
}

export async function postSse(
  url: string,
  payload: unknown,
  timeoutMs = 600_000,
): Promise<SseResult> {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!response.body) {
    throw new Error(`SSE response without body (status ${response.status})`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let text = '';
  let content = '';
  let finishReason: string | null = null;
  let chunks = 0;
  let sawDone = false;
  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    while (true) {
      const boundary = buffer.indexOf('\n\n');
      if (boundary < 0) {
        break;
      }
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of frame.split('\n')) {
        if (!line.startsWith('data:')) {
          continue;
        }
        const data = line.slice(5).trim();
        if (data === '[DONE]') {
          sawDone = true;
          continue;
        }
        if (!data) {
          continue;
        }
        chunks += 1;
        text += `${data}\n`;
        const chunk = JSON.parse(data) as {
          choices?: Array<{ delta?: { content?: string }; text?: string; finish_reason?: string }>;
        };
        const choice = chunk.choices?.[0];
        if (choice?.delta?.content) {
          content += choice.delta.content;
        }
        if (typeof choice?.text === 'string') {
          content += choice.text;
        }
        if (choice?.finish_reason) {
          finishReason = choice.finish_reason;
        }
      }
    }
  }
  return { text, content, finishReason, chunks, sawDone, raw: text };
}

export interface StdioGenerateRequest {
  readonly id: string;
  readonly tokens: readonly number[];
  readonly maxTokens: number;
  readonly stopTokens?: readonly number[];
  readonly cachePrefixLen?: number;
  readonly temperature?: number;
  readonly topP?: number;
  readonly topK?: number;
  readonly seed?: number;
}

export interface StdioDoneEvent {
  readonly type: 'done';
  readonly id: string;
  readonly finishReason: 'stop' | 'length';
  readonly promptTokens: number;
  readonly cachedTokens?: number;
  readonly cacheMode?: string;
  readonly completionTokens: number;
  readonly prefillMs: number;
  readonly decodeMs: number;
  readonly decodeTokSec: number;
  readonly meanTokPerStep: number;
  readonly rssGB: number;
}

export interface StdioEngine {
  readonly ready: Record<string, unknown>;
  readonly generate: (request: StdioGenerateRequest, timeoutMs?: number) => Promise<StdioDoneEvent>;
  readonly close: () => Promise<void>;
}

class LineReader {
  private buffer = '';
  private readonly lines: string[] = [];
  private readonly waiters: Array<(line: string | null) => void> = [];
  private closed = false;

  constructor(stream: ReadableStream<Uint8Array>) {
    void this.pump(stream);
  }

  private push(line: string): void {
    const waiter = this.waiters.shift();
    if (waiter) {
      waiter(line);
      return;
    }
    this.lines.push(line);
  }

  private async pump(stream: ReadableStream<Uint8Array>): Promise<void> {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        this.buffer += decoder.decode(value, { stream: true });
        while (true) {
          const index = this.buffer.indexOf('\n');
          if (index < 0) {
            break;
          }
          this.push(this.buffer.slice(0, index));
          this.buffer = this.buffer.slice(index + 1);
        }
      }
      this.buffer += decoder.decode();
      if (this.buffer.length > 0) {
        this.push(this.buffer);
      }
    } finally {
      this.closed = true;
      while (this.waiters.length > 0) {
        this.waiters.shift()?.(null);
      }
    }
  }

  next(): Promise<string | null> {
    const line = this.lines.shift();
    if (line !== undefined) {
      return Promise.resolve(line);
    }
    if (this.closed) {
      return Promise.resolve(null);
    }
    return new Promise((resolve) => this.waiters.push(resolve));
  }
}

export async function startStdioEngine(
  binary: string,
  args: readonly string[],
): Promise<StdioEngine> {
  const proc = Bun.spawn([binary, '--serve-stdio', ...args], {
    cwd: ROOT,
    stdin: 'pipe',
    stdout: 'pipe',
    stderr: 'inherit',
  });
  const reader = new LineReader(proc.stdout);
  const first = await reader.next();
  if (!first) {
    proc.kill('SIGKILL');
    throw new Error('stdio engine exited before the ready event');
  }
  const ready = JSON.parse(first) as Record<string, unknown>;
  if (ready.type !== 'ready') {
    proc.kill('SIGKILL');
    throw new Error(`unexpected first stdio event: ${first.slice(0, 200)}`);
  }
  return {
    ready,
    generate: async (request, timeoutMs = 600_000) => {
      proc.stdin.write(`${JSON.stringify(request)}\n`);
      proc.stdin.flush();
      let timer: ReturnType<typeof setTimeout> | null = null;
      const timeout = new Promise<never>((_, reject) => {
        timer = setTimeout(
          () => reject(new Error(`stdio request ${request.id} timed out`)),
          timeoutMs,
        );
      });
      try {
        const event = await Promise.race([readUntilDone(reader, request.id), timeout]);
        return event;
      } finally {
        if (timer) {
          clearTimeout(timer);
        }
      }
    },
    close: async () => {
      proc.stdin.end();
      const code = await Promise.race([
        proc.exited,
        new Promise<number>((done) => setTimeout(() => done(-1), 10_000)),
      ]);
      if (code === -1) {
        proc.kill('SIGKILL');
        await proc.exited;
      }
    },
  };
}

async function readUntilDone(reader: LineReader, id: string): Promise<StdioDoneEvent> {
  while (true) {
    const line = await reader.next();
    if (line === null) {
      throw new Error(`stdio engine closed before done for ${id}`);
    }
    const event = JSON.parse(line) as { type?: string; id?: string; message?: string };
    if (event.type === 'error' && event.id === id) {
      throw new Error(`stdio engine error for ${id}: ${event.message ?? 'unknown'}`);
    }
    if (event.type === 'done' && event.id === id) {
      return event as unknown as StdioDoneEvent;
    }
  }
}

export function assert(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(message);
  }
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1024 ** 3) {
    return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  }
  if (bytes >= 1024 ** 2) {
    return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  }
  if (bytes >= 1024) {
    return `${(bytes / 1024).toFixed(1)} KiB`;
  }
  return `${bytes} B`;
}
