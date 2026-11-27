/**
 * F8-T04 — manual OpenAI server regression (chat, tools, long context).
 *
 * Starts the real server on a local port and exercises /health, /v1/models,
 * /v1/chat/completions (EN/PT/code/multi-turn/stop/SSE/tools), /v1/completions,
 * prefix-cache restore and 8k/16k contexts. The server is always stopped and a
 * leftover native engine fails the run.
 *
 * Usage:
 *   bun run scripts/smoke/chat.ts [options]
 *
 * Options:
 *   --artifact=<dir>     artifact (default artifacts/qwen3.8-27b)
 *   --max-ctx=<n>        server max ctx (default 8192; full uses 16384)
 *   --prefill-b=<n>      prefill batch (default 256)
 *   --profile=quick|full quick checks vs quick+8k+16k (default quick)
 *   --port=<n>           fixed port (default: free port)
 *   --out=<file>         JSON report path (default .agents/evidences-2/smoke/chat-<ts>.json)
 *   --help
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { ChatTemplateRegistry } from '../../src/runtime/templates/chat-template.registry';
import type { BpeTokenizer } from '../../src/runtime/tokenizer/bpe.tokenizer';
import { TokenizerLoader } from '../../src/runtime/tokenizer/tokenizer.loader';
import { ArtifactManifestLoader } from '../../src/runtime/worker/artifact-manifest.loader';
import {
  assert,
  postJson,
  postSse,
  ROOT,
  requestJson,
  resolveArtifact,
  type ServerHandle,
  startServer,
} from './lib';

interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string | null;
  tool_calls?: Array<{
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
}

interface ChatResponse {
  id?: string;
  model?: string;
  choices?: Array<{
    message?: {
      role?: string;
      content?: string | null;
      tool_calls?: Array<{
        id: string;
        type: string;
        function: { name: string; arguments: string };
      }>;
    };
    finish_reason?: string | null;
  }>;
  usage?: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
  };
  timings?: {
    prefill_ms?: number;
    decode_ms?: number;
    decode_tok_per_sec?: number;
    rss_gb?: number;
    cached_tokens?: number;
    cache_mode?: string;
  };
  error?: { message?: string; type?: string };
}

interface CompletionResponse {
  choices?: Array<{ text?: string; finish_reason?: string | null }>;
  usage?: { prompt_tokens?: number; completion_tokens?: number };
  error?: { message?: string };
}

interface ToolCall {
  id: string;
  type: string;
  function: { name: string; arguments: string };
}

interface CheckResult {
  readonly name: string;
  readonly passed: boolean;
  readonly detail: string;
  readonly ms: number;
  readonly data?: Record<string, unknown>;
}

interface Options {
  artifact: string;
  maxCtx: number;
  prefillB: number;
  profile: 'quick' | 'full';
  port: number | null;
  out: string;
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
    maxCtx: Number(readOption(argv, 'max-ctx') ?? '8192'),
    prefillB: Number(readOption(argv, 'prefill-b') ?? '256'),
    profile: (readOption(argv, 'profile') ?? 'quick') as 'quick' | 'full',
    port: readOption(argv, 'port') ? Number(readOption(argv, 'port')) : null,
    out: readOption(argv, 'out') ?? '',
  };
}

function timestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, '-');
}

function message(response: ChatResponse): {
  content: string;
  toolCalls: readonly ToolCall[];
  finishReason: string | null;
} {
  const choice = response.choices?.[0];
  if (!choice?.message) {
    throw new Error(`response without choices/message: ${JSON.stringify(response).slice(0, 400)}`);
  }
  return {
    content: choice.message.content ?? '',
    toolCalls: choice.message.tool_calls ?? [],
    finishReason: choice.finish_reason ?? null,
  };
}

function assertChat(response: ChatResponse, label: string): void {
  assert(!response.error, `${label}: server error ${response.error?.message ?? ''}`);
  assert(response.choices?.length === 1, `${label}: expected one choice`);
  const usage = response.usage;
  assert(usage, `${label}: missing usage`);
  assert((usage.prompt_tokens ?? 0) > 0, `${label}: prompt_tokens is zero`);
  assert((usage.completion_tokens ?? 0) > 0, `${label}: completion_tokens is zero`);
  assert(
    usage.total_tokens === (usage.prompt_tokens ?? 0) + (usage.completion_tokens ?? 0),
    `${label}: invalid usage total`,
  );
}

function assertText(text: string, label: string): void {
  assert(text.trim().length > 0, `${label}: empty content`);
  assert(!text.includes('\uFFFD'), `${label}: replacement character in output`);
}

function buildDocument(tokenizer: BpeTokenizer, targetTokens: number): string {
  const paragraphs = [
    'Distributed systems coordinate independent computers to provide a single service. Replication improves availability while consensus protocols such as Raft preserve a consistent log across nodes. Leaders serialize writes, followers acknowledge heartbeats, and elections replace failed coordinators after a timeout.',
    'Storage engines separate durability from visibility. Write-ahead logs make mutations recoverable, page caches absorb repeated reads, and compaction rewrites immutable segments to reclaim space. Tail latency is dominated by queueing, so admission control and batching matter as much as raw throughput.',
    'Observability requires correlated metrics, traces, and logs. Each request should carry a stable identifier so operators can reconstruct causal paths across services. Sampling keeps cost bounded, but error traces and slow outliers must always be retained.',
    'Security boundaries follow the principle of least privilege. Short-lived credentials, mutual TLS, and signed artifacts reduce blast radius. Auditing is only useful when records are complete and tamper-evident, so append-only storage and hash chains are common choices.',
  ];
  let text = '';
  let index = 0;
  while (true) {
    const paragraph = paragraphs[index % paragraphs.length] ?? '';
    const candidate = `${text}${text ? '\n\n' : ''}[${index + 1}] ${paragraph}`;
    if (tokenizer.encode(candidate).length > targetTokens) {
      break;
    }
    text = candidate;
    index += 1;
    if (index > 500) {
      break;
    }
  }
  assert(text.length > 0, 'could not build long context');
  return text;
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const outPath = resolve(
    ROOT,
    options.out || `.agents/evidences-2/smoke/chat-${timestamp()}.json`,
  );
  mkdirSync(dirname(outPath), { recursive: true });

  const manifest = ArtifactManifestLoader.load(options.artifact);
  const tokenizer = TokenizerLoader.loadFromArtifact(manifest);
  const template = ChatTemplateRegistry.get(manifest.chat.format);
  const maxCtx = options.profile === 'full' ? Math.max(options.maxCtx, 16384) : options.maxCtx;
  const checks: CheckResult[] = [];
  let server: ServerHandle | null = null;
  let workerPid: number | null = null;

  const run = async (
    name: string,
    fn: (handle: ServerHandle) => Promise<{ detail: string; data?: Record<string, unknown> }>,
  ): Promise<boolean> => {
    const started = performance.now();
    try {
      assert(server, 'server is not running');
      const result = await fn(server);
      const ms = performance.now() - started;
      checks.push({ name, passed: true, detail: result.detail, ms, data: result.data });
      process.stdout.write(`PASS ${name} (${(ms / 1000).toFixed(1)} s) — ${result.detail}\n`);
      return true;
    } catch (error) {
      const ms = performance.now() - started;
      const detail = error instanceof Error ? error.message : String(error);
      checks.push({ name, passed: false, detail, ms });
      process.stdout.write(`FAIL ${name} (${(ms / 1000).toFixed(1)} s) — ${detail}\n`);
      return false;
    }
  };

  const chat = async (handle: ServerHandle, payload: unknown, timeoutMs = 600_000) => {
    const response = await postJson(`${handle.baseUrl}/v1/chat/completions`, payload, timeoutMs);
    assert(response.status === 200, `chat HTTP ${response.status}: ${response.text.slice(0, 300)}`);
    return response.body as ChatResponse;
  };

  try {
    server = await startServer({
      artifact: options.artifact,
      maxCtx,
      prefillB: options.prefillB,
      prefixCache: 2,
      mode: 'hybrid',
    });

    await run('health', async (handle) => {
      const response = await requestJson(`${handle.baseUrl}/health`, {}, 10_000);
      assert(response.status === 200, `health HTTP ${response.status}`);
      const body = response.body as {
        status?: string;
        model?: string;
        family?: string;
        backend?: string;
        worker?: { loadSec?: number; rssGB?: number; maxCtx?: number };
      };
      assert(body.status === 'ok', `health status ${body.status}`);
      assert(body.backend === 'metal', `backend ${body.backend}`);
      assert((body.worker?.loadSec ?? -1) >= 0, 'missing worker load time');
      return {
        detail: `model=${body.model} backend=${body.backend} load=${body.worker?.loadSec?.toFixed(2)} s RSS=${body.worker?.rssGB?.toFixed(2)} GB maxCtx=${body.worker?.maxCtx}`,
        data: body as Record<string, unknown>,
      };
    });

    await run('models', async (handle) => {
      const response = await requestJson(`${handle.baseUrl}/v1/models`, {}, 10_000);
      const body = response.body as { object?: string; data?: Array<{ id?: string }> };
      assert(response.status === 200, `models HTTP ${response.status}`);
      assert(body.object === 'list' && body.data?.length === 1, 'invalid models list');
      assert((body.data?.[0]?.id ?? '').length > 0, 'empty model id');
      return { detail: `id=${body.data?.[0]?.id}`, data: body as Record<string, unknown> };
    });

    const enSystem = 'You are a concise assistant. Answer in at most two sentences.';
    const enMessages: ChatMessage[] = [
      { role: 'system', content: enSystem },
      { role: 'user', content: 'Explain why replication improves availability in a database.' },
    ];
    let enPromptTokens = 0;

    await run('chat-en', async (handle) => {
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: enMessages,
        max_tokens: 48,
        temperature: 0,
      });
      assertChat(response, 'chat-en');
      const reply = message(response);
      enPromptTokens = response.usage?.prompt_tokens ?? 0;
      assertText(reply.content, 'chat-en');
      assert(
        reply.finishReason === 'stop' || reply.finishReason === 'length',
        `chat-en finish=${reply.finishReason}`,
      );
      return {
        detail: `finish=${reply.finishReason} prompt=${response.usage?.prompt_tokens} completion=${response.usage?.completion_tokens} text="${reply.content.slice(0, 90).replace(/\n/g, ' ')}"`,
        data: { content: reply.content, usage: response.usage, timings: response.timings },
      };
    });

    await run('chat-template', async (handle) => {
      const parts = template.formatParts(enMessages, false);
      const expected = tokenizer.encodeParts(parts).length;
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: enMessages,
        max_tokens: 8,
        temperature: 0,
      });
      assertChat(response, 'chat-template');
      assert(
        response.usage?.prompt_tokens === expected,
        `prompt_tokens ${response.usage?.prompt_tokens} != template ${expected}`,
      );
      return { detail: `prompt_tokens=${expected} matches ChatML + BPE tokenizer` };
    });

    await run('chat-pt', async (handle) => {
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'Você é um assistente objetivo. Responda em português.' },
          {
            role: 'user',
            content:
              'Explique em uma frase por que a ação de graças e a coração da questão têm acentos diferentes.',
          },
        ],
        max_tokens: 56,
        temperature: 0,
      });
      assertChat(response, 'chat-pt');
      const reply = message(response);
      assertText(reply.content, 'chat-pt');
      assert(/[áéíóúâêôãõç]/i.test(reply.content), 'chat-pt: no accented Portuguese output');
      return {
        detail: `finish=${reply.finishReason} completion=${response.usage?.completion_tokens} text="${reply.content.slice(0, 90).replace(/\n/g, ' ')}"`,
        data: { content: reply.content },
      };
    });

    await run('chat-code', async (handle) => {
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'You are a senior TypeScript engineer. Be brief.' },
          {
            role: 'user',
            content: 'Write a TypeScript function `sum(xs: number[]): number` with a for-of loop.',
          },
        ],
        max_tokens: 96,
        temperature: 0,
      });
      assertChat(response, 'chat-code');
      const reply = message(response);
      assertText(reply.content, 'chat-code');
      assert(
        reply.content.includes('sum') && reply.content.includes('number'),
        `chat-code: unexpected output "${reply.content.slice(0, 120)}"`,
      );
      return {
        detail: `finish=${reply.finishReason} text="${reply.content.slice(0, 100).replace(/\n/g, ' ')}"`,
        data: { content: reply.content },
      };
    });

    await run('chat-multi-turn', async (handle) => {
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'You are a helpful assistant.' },
          { role: 'user', content: 'Name the capital of France.' },
          { role: 'assistant', content: 'Paris.' },
          { role: 'user', content: 'And the capital of Portugal?' },
        ],
        max_tokens: 24,
        temperature: 0,
      });
      assertChat(response, 'chat-multi-turn');
      const reply = message(response);
      assertText(reply.content, 'chat-multi-turn');
      assert(
        (response.usage?.prompt_tokens ?? 0) > enPromptTokens,
        'multi-turn prompt did not grow',
      );
      return {
        detail: `prompt=${response.usage?.prompt_tokens} finish=${reply.finishReason} text="${reply.content.slice(0, 70).replace(/\n/g, ' ')}"`,
      };
    });

    await run('chat-stop', async (handle) => {
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'You are a code formatter.' },
          { role: 'user', content: 'Write two short lines separated by a blank line.' },
        ],
        max_tokens: 64,
        temperature: 0,
        stop: ['\n\n'],
      });
      assertChat(response, 'chat-stop');
      const reply = message(response);
      assert(!reply.content.includes('\n\n'), 'chat-stop: stop sequence leaked into content');
      assert(
        reply.finishReason === 'stop' || reply.finishReason === 'length',
        'chat-stop: bad finish',
      );
      return {
        detail: `finish=${reply.finishReason} text="${reply.content.slice(0, 80).replace(/\n/g, '\\n')}"`,
      };
    });

    await run('completions', async (handle) => {
      const response = await postJson(`${handle.baseUrl}/v1/completions`, {
        model: manifest.model.name,
        prompt: 'The capital of France is',
        max_tokens: 8,
        temperature: 0,
      });
      assert(response.status === 200, `completions HTTP ${response.status}`);
      const body = response.body as CompletionResponse;
      assert(!body.error, `completions error ${body.error?.message ?? ''}`);
      const text = body.choices?.[0]?.text ?? '';
      assertText(text, 'completions');
      return { detail: `finish=${body.choices?.[0]?.finish_reason} text="${text.slice(0, 80)}"` };
    });

    await run('stream-sse', async (handle) => {
      const stream = await postSse(`${handle.baseUrl}/v1/chat/completions`, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'You are a concise assistant.' },
          { role: 'user', content: 'List two primary colors.' },
        ],
        max_tokens: 32,
        temperature: 0,
        stream: true,
      });
      assert(stream.chunks > 0, 'SSE returned no chunks');
      assert(stream.sawDone, 'SSE missing [DONE]');
      assertText(stream.content, 'stream-sse');
      assert(
        stream.finishReason === 'stop' || stream.finishReason === 'length',
        `stream finish=${stream.finishReason}`,
      );
      return {
        detail: `chunks=${stream.chunks} finish=${stream.finishReason} text="${stream.content.slice(0, 70).replace(/\n/g, ' ')}"`,
      };
    });

    const tools = [
      {
        type: 'function',
        function: {
          name: 'get_weather',
          description: 'Return the current weather for a city.',
          parameters: {
            type: 'object',
            properties: {
              city: { type: 'string', description: 'City name' },
              unit: { type: 'string', enum: ['celsius', 'fahrenheit'] },
            },
            required: ['city'],
          },
        },
      },
    ];

    let toolCall: ToolCall | null = null;
    await run('tools-call', async (handle) => {
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'You are a helpful assistant. Use tools when asked.' },
          {
            role: 'user',
            content: 'What is the weather in São Paulo? Call get_weather with unit=celsius.',
          },
        ],
        tools,
        tool_choice: 'auto',
        max_tokens: 96,
        temperature: 0,
      });
      assertChat(response, 'tools-call');
      const reply = message(response);
      assert(reply.toolCalls.length > 0, `no tool call; content="${reply.content.slice(0, 160)}"`);
      assert(reply.finishReason === 'tool_calls', `finish=${reply.finishReason}`);
      const call = reply.toolCalls[0] as ToolCall;
      assert(call.function.name === 'get_weather', `tool name ${call.function.name}`);
      const args = JSON.parse(call.function.arguments) as { city?: string; unit?: string };
      assert((args.city ?? '').length > 0, 'tool call missing city');
      toolCall = call;
      return {
        detail: `name=${call.function.name} args=${call.function.arguments} finish=${reply.finishReason}`,
        data: { call },
      };
    });

    await run('tools-round-trip', async (handle) => {
      assert(toolCall, 'previous tool call failed');
      const response = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: 'You are a helpful assistant. Use tools when asked.' },
          {
            role: 'user',
            content: 'What is the weather in São Paulo? Call get_weather with unit=celsius.',
          },
          { role: 'assistant', content: null, tool_calls: [toolCall] },
          {
            role: 'tool',
            tool_call_id: toolCall.id,
            content: '{"temperature": 24, "unit": "celsius", "conditions": "clear"}',
          },
        ],
        tools,
        max_tokens: 48,
        temperature: 0,
      });
      assertChat(response, 'tools-round-trip');
      const reply = message(response);
      assertText(reply.content, 'tools-round-trip');
      return {
        detail: `finish=${reply.finishReason} text="${reply.content.slice(0, 90).replace(/\n/g, ' ')}"`,
      };
    });

    await run('prefix-cache-chat', async (handle) => {
      const system = 'You are a careful operations assistant. Follow the runbook exactly.';
      const first = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: system },
          { role: 'user', content: 'State the first step of the runbook in one sentence.' },
        ],
        max_tokens: 24,
        temperature: 0,
      });
      const second = await chat(handle, {
        model: manifest.model.name,
        messages: [
          { role: 'system', content: system },
          { role: 'user', content: 'State the second step of the runbook in one sentence.' },
        ],
        max_tokens: 24,
        temperature: 0,
      });
      assertChat(first, 'prefix-cache cold');
      assertChat(second, 'prefix-cache warm');
      assert(
        (second.timings?.cached_tokens ?? 0) > 0,
        `cache not reused (mode=${second.timings?.cache_mode}, cached=${second.timings?.cached_tokens})`,
      );
      return {
        detail: `cold=${first.timings?.prefill_ms?.toFixed(0)} ms warm=${second.timings?.prefill_ms?.toFixed(0)} ms cached=${second.timings?.cached_tokens} mode=${second.timings?.cache_mode}`,
        data: { cold: first.timings, warm: second.timings },
      };
    });

    if (options.profile === 'full') {
      for (const [label, target, minCtx] of [
        ['8k', 7600, 8192],
        ['16k', 15200, 16384],
      ] as const) {
        if (maxCtx < minCtx) {
          process.stdout.write(`SKIP chat-${label} (maxCtx=${maxCtx} < ${minCtx})\n`);
          continue;
        }
        let systemTokens = 0;
        await run(`chat-${label}-cache`, async (handle) => {
          const doc = buildDocument(tokenizer, target);
          systemTokens = tokenizer.encode(doc).length;
          const questionA = 'Summarize the document in one sentence. Start with "The document".';
          const questionB = 'List the four main topics of the document as a comma-separated line.';
          const base: ChatMessage[] = [
            { role: 'system', content: doc },
            { role: 'user', content: questionA },
          ];
          const parts = template.formatParts(base, false);
          const expectedPrefix =
            template.cachePrefixLen?.(parts, tokenizer.encodeParts(parts), tokenizer) ?? 0;
          const cold = await chat(handle, {
            model: manifest.model.name,
            messages: base,
            max_tokens: 24,
            temperature: 0,
          });
          assertChat(cold, `chat-${label} cold`);
          const coldReply = message(cold);
          assertText(coldReply.content, `chat-${label} cold`);
          const warm = await chat(handle, {
            model: manifest.model.name,
            messages: [
              { role: 'system', content: doc },
              { role: 'user', content: questionB },
            ],
            max_tokens: 24,
            temperature: 0,
          });
          assertChat(warm, `chat-${label} warm`);
          const warmReply = message(warm);
          assertText(warmReply.content, `chat-${label} warm`);
          assert(
            (warm.timings?.cached_tokens ?? 0) >= Math.max(16, expectedPrefix - 2),
            `prefix not restored (expected ~${expectedPrefix}, got ${warm.timings?.cached_tokens})`,
          );
          assert((cold.timings?.rss_gb ?? 0) < 21, `RSS too high: ${cold.timings?.rss_gb} GB`);
          return {
            detail: `system=${systemTokens} tok cold prefill=${cold.timings?.prefill_ms?.toFixed(0)} ms warm=${warm.timings?.prefill_ms?.toFixed(0)} ms cached=${warm.timings?.cached_tokens} mode=${warm.timings?.cache_mode} RSS=${cold.timings?.rss_gb?.toFixed(2)} GB`,
            data: { systemTokens, cold: cold.timings, warm: warm.timings },
          };
        });
      }
    }

    await run('post-health', async (handle) => {
      const health = await requestJson(`${handle.baseUrl}/health`, {}, 10_000);
      const metrics = await requestJson(`${handle.baseUrl}/v1/metrics`, {}, 10_000);
      assert(
        health.status === 200 && metrics.status === 200,
        'health/metrics failed after traffic',
      );
      const body = metrics.body as {
        engine?: { pid?: number | null };
        system?: { rssGB?: number };
      };
      workerPid = body.engine?.pid ?? null;
      return { detail: `enginePid=${workerPid ?? '—'} rss=${body.system?.rssGB ?? '—'} GB` };
    });
  } finally {
    if (server) {
      const handle = server;
      const logs = handle.logs();
      await handle.stop();
      if (workerPid) {
        const alive = (): boolean =>
          Bun.spawnSync(['ps', '-p', String(workerPid), '-o', 'pid='])
            .stdout.toString()
            .trim().length > 0;
        if (alive()) {
          process.kill(workerPid, 'SIGTERM');
          await Bun.sleep(3_000);
        }
        if (alive()) {
          process.kill(workerPid, 'SIGKILL');
          await Bun.sleep(500);
        }
      }
      await Bun.sleep(800);
      const ps = Bun.spawnSync(['ps', '-ax', '-o', 'pid=,command='], { cwd: ROOT });
      const weights = join(options.artifact, 'model.weights');
      const leftovers = ps.stdout
        .toString()
        .split('\n')
        .filter((line) => line.includes('bin/engine') && line.includes(weights));
      const report = {
        schemaVersion: 1,
        generatedAt: new Date().toISOString(),
        artifact: options.artifact,
        maxCtx,
        profile: options.profile,
        passed:
          checks.length > 0 && checks.every((check) => check.passed) && leftovers.length === 0,
        checks,
        leftovers,
        server: {
          stdoutTail: logs.stdout.split('\n').slice(-20).join('\n'),
          stderrTail: logs.stderr.split('\n').slice(-20).join('\n'),
        },
      };
      writeFileSync(outPath, `${JSON.stringify(report, null, 2)}\n`);
      const lines = [
        `# Chat/server regression — ${report.generatedAt}`,
        '',
        `**Artifact:** \`${options.artifact}\` · **maxCtx:** ${maxCtx} · **Result:** ${
          report.passed ? 'PASS' : 'FAIL'
        }`,
        '',
        '| Check | Result | Time | Detail |',
        '| --- | --- | ---: | --- |',
        ...checks.map(
          (check) =>
            `| ${check.name} | ${check.passed ? 'PASS' : 'FAIL'} | ${(check.ms / 1000).toFixed(
              1,
            )} s | ${check.detail.replace(/\|/g, '\\|')} |`,
        ),
        '',
        leftovers.length > 0
          ? `Leftover engines:\n\n${leftovers.join('\n')}\n`
          : 'No leftover engines.\n',
      ];
      writeFileSync(outPath.replace(/\.json$/, '.md'), lines.join('\n'));
      process.stdout.write(
        `chat evidence: ${outPath}\nresult=${report.passed ? 'PASS' : 'FAIL'} (${checks.filter((c) => c.passed).length}/${checks.length})\n`,
      );
      if (!report.passed) {
        process.exitCode = 1;
      }
    }
  }
}

main().catch((error: unknown) => {
  process.stderr.write(
    `chat smoke failed: ${error instanceof Error ? error.message : String(error)}\n`,
  );
  process.exit(1);
});
