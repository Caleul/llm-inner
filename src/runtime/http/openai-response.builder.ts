import { WorkerDoneEvent } from '../dtos/worker-protocol.dto';
import { ParsedToolCall } from '../protocols/tool-protocol.contract';

export type OpenAiFinishReason = 'stop' | 'length' | 'tool_calls' | null;

export class OpenAiResponseBuilder {
  private static now = (): number => Math.floor(Date.now() / 1000);

  static usage(done: WorkerDoneEvent): Record<string, number> {
    return {
      prompt_tokens: done.promptTokens,
      completion_tokens: done.completionTokens,
      total_tokens: done.promptTokens + done.completionTokens,
    };
  }

  private static wrap(
    id: string,
    object: string,
    model: string,
    choice: Record<string, unknown>,
  ): Record<string, unknown> {
    return { id, object, created: OpenAiResponseBuilder.now(), model, choices: [choice] };
  }

  static modelsList(modelName: string): Record<string, unknown> {
    const item = {
      id: modelName,
      object: 'model',
      created: OpenAiResponseBuilder.now(),
      owned_by: 'llm-inner',
    };
    return { object: 'list', data: [item] };
  }

  static chatCompletion(
    id: string,
    model: string,
    content: string,
    done: WorkerDoneEvent,
    toolCalls: readonly ParsedToolCall[] = [],
  ): Record<string, unknown> {
    const hasCalls = toolCalls.length > 0;
    const message: Record<string, unknown> = {
      role: 'assistant',
      content: hasCalls && !content ? null : content,
      ...(hasCalls ? { tool_calls: toolCalls } : {}),
    };
    const finish = hasCalls ? 'tool_calls' : done.finishReason;
    return {
      ...OpenAiResponseBuilder.wrap(id, 'chat.completion', model, {
        index: 0,
        message,
        finish_reason: finish,
      }),
      usage: OpenAiResponseBuilder.usage(done),
      timings: OpenAiResponseBuilder.timings(done),
    };
  }

  static timings(done: WorkerDoneEvent): Record<string, unknown> {
    return {
      prefill_ms: done.prefillMs,
      decode_ms: done.decodeMs,
      decode_tok_per_sec: done.decodeTokSec,
      mean_tok_per_step: done.meanTokPerStep,
      rss_gb: done.rssGB,
      cached_tokens: done.cachedTokens ?? 0,
      cache_mode: done.cacheMode ?? 'none',
    };
  }

  static chunk(id: string, object: string, model: string, choice: Record<string, unknown>): string {
    return `data: ${JSON.stringify(OpenAiResponseBuilder.wrap(id, object, model, choice))}\n\n`;
  }

  static textCompletion(
    id: string,
    model: string,
    text: string,
    done: WorkerDoneEvent,
  ): Record<string, unknown> {
    return {
      ...OpenAiResponseBuilder.wrap(id, 'text_completion', model, {
        index: 0,
        text,
        finish_reason: done.finishReason,
      }),
      usage: OpenAiResponseBuilder.usage(done),
    };
  }

  static error(message: string, type = 'invalid_request_error'): Record<string, unknown> {
    return { error: { message, type } };
  }
}
