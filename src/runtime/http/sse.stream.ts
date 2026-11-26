import { WorkerDoneEvent } from '../dtos/worker-protocol.dto';
import { ToolProtocolRegistry } from '../protocols/tool-protocol.registry';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { NativeWorkerAdapter } from '../worker/native-worker.adapter';
import { OpenAiFinishReason, OpenAiResponseBuilder } from './openai-response.builder';
import { SseChunkFormatter } from './sse-chunk.formatter';
import { StreamDispatchParams } from './stream.helper';
import { ToolCallStreamParser } from './tool-call-stream.parser';

export class SseStream {
  static build(
    worker: NativeWorkerAdapter,
    tokenizer: BpeTokenizer,
    params: StreamDispatchParams,
  ): ReadableStream<Uint8Array> {
    const enc = new TextEncoder();
    const dec = new TextDecoder('utf-8');
    const parser =
      params.kind === 'chat' && params.hasTools && params.toolProtocol !== 'none'
        ? new ToolCallStreamParser(ToolProtocolRegistry.get(params.toolProtocol))
        : null;
    return new ReadableStream<Uint8Array>({
      async start(controller) {
        const push = (chunk: string) => controller.enqueue(enc.encode(chunk));
        const send = (piece: string) => {
          if (!piece) {
            return;
          }
          if (parser) {
            SseChunkFormatter.emitToolEvents(params, parser.push(piece), push);
          } else {
            push(SseChunkFormatter.formatText(params, piece, null));
          }
        };
        try {
          if (params.kind === 'chat') {
            const roleChunk = OpenAiResponseBuilder.chunk(
              params.request.id,
              'chat.completion.chunk',
              params.model,
              { index: 0, delta: { role: 'assistant' }, finish_reason: null },
            );
            push(roleChunk);
          }
          let doneEvent: WorkerDoneEvent | null = null;
          for await (const ev of worker.generate(params.request)) {
            if (ev.type === 'token') {
              send(dec.decode(tokenizer.decodeTokenBytes(ev.tokenId), { stream: true }));
            } else {
              doneEvent = ev;
            }
          }
          send(dec.decode());
          if (parser) {
            SseChunkFormatter.emitToolEvents(params, parser.flush(), push);
          }
          const reason: OpenAiFinishReason = parser?.hasToolCalls
            ? 'tool_calls'
            : (doneEvent?.finishReason ?? 'length');
          const tail = doneEvent
            ? SseChunkFormatter.formatFinal(params, doneEvent, reason)
            : SseChunkFormatter.formatText(params, '', reason);
          push(tail);
          push('data: [DONE]\n\n');
        } finally {
          controller.close();
        }
      },
    });
  }
}
