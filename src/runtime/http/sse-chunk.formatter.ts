import { WorkerDoneEvent } from '../dtos/worker-protocol.dto';
import { OpenAiFinishReason, OpenAiResponseBuilder } from './openai-response.builder';
import { StreamDispatchParams } from './stream.helper';
import { StreamToolEvent } from './tool-call-stream.parser';

export class SseChunkFormatter {
  static formatText(
    params: StreamDispatchParams,
    piece: string,
    reason: OpenAiFinishReason,
  ): string {
    const { id } = params.request;
    if (params.kind === 'chat') {
      const delta = piece ? { content: piece } : {};
      return OpenAiResponseBuilder.chunk(id, 'chat.completion.chunk', params.model, {
        index: 0,
        delta,
        finish_reason: reason,
      });
    }
    const body = {
      id,
      object: 'text_completion',
      created: Math.floor(Date.now() / 1000),
      model: params.model,
      choices: [{ index: 0, text: piece, finish_reason: reason }],
    };
    return `data: ${JSON.stringify(body)}\n\n`;
  }

  static emitToolEvents(
    params: StreamDispatchParams,
    events: readonly StreamToolEvent[],
    push: (chunk: string) => void,
  ): void {
    for (const ev of events) {
      if (ev.kind === 'text' && ev.text.length > 0) {
        push(SseChunkFormatter.formatText(params, ev.text, null));
      } else if (ev.kind === 'tool_call') {
        const delta = { tool_calls: [{ index: ev.index, ...ev.call }] };
        push(
          OpenAiResponseBuilder.chunk(params.request.id, 'chat.completion.chunk', params.model, {
            index: 0,
            delta,
            finish_reason: null,
          }),
        );
      }
    }
  }

  static formatFinal(
    params: StreamDispatchParams,
    done: WorkerDoneEvent,
    reason: OpenAiFinishReason,
  ): string {
    const isChat = params.kind === 'chat';
    const choice = isChat
      ? { index: 0, delta: {}, finish_reason: reason }
      : { index: 0, text: '', finish_reason: reason };
    const payload = {
      id: params.request.id,
      object: isChat ? 'chat.completion.chunk' : 'text_completion',
      created: Math.floor(Date.now() / 1000),
      model: params.model,
      choices: [choice],
      usage: OpenAiResponseBuilder.usage(done),
      timings: OpenAiResponseBuilder.timings(done),
    };
    return `data: ${JSON.stringify(payload)}\n\n`;
  }
}
