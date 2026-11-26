import { ToolProtocolKind } from '../../compiler/ir/chat-spec.dto';
import { WorkerDoneEvent } from '../dtos/worker-protocol.dto';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { NativeWorkerAdapter, WorkerGenerateRequest } from '../worker/native-worker.adapter';

export interface StreamDispatchParams {
  readonly kind: 'chat' | 'completion';
  readonly request: WorkerGenerateRequest;
  readonly model: string;
  readonly stops: readonly string[];
  readonly stream: boolean;
  readonly hasTools?: boolean;
  readonly toolProtocol: ToolProtocolKind;
}

export interface CollectedGeneration {
  readonly text: string;
  readonly done: WorkerDoneEvent;
}

interface TrimmedStop {
  readonly text: string;
  readonly matched: boolean;
}

export class StreamHelper {
  static normalizeStops(stop?: string | readonly string[]): string[] {
    if (!stop) {
      return [];
    }
    return (typeof stop === 'string' ? [stop] : [...stop]).filter((s) => s.length > 0);
  }

  private static trimStops(text: string, stops: readonly string[]): TrimmedStop {
    let earliest = -1;
    for (const stop of stops) {
      const idx = text.indexOf(stop);
      if (idx >= 0 && (earliest < 0 || idx < earliest)) {
        earliest = idx;
      }
    }
    return earliest < 0
      ? { text, matched: false }
      : { text: text.slice(0, earliest), matched: true };
  }

  static async collectFull(
    worker: NativeWorkerAdapter,
    tokenizer: BpeTokenizer,
    params: StreamDispatchParams,
  ): Promise<CollectedGeneration> {
    const decoder = new TextDecoder('utf-8');
    let text = '';
    let doneEvent: WorkerDoneEvent | null = null;
    for await (const event of worker.generate(params.request)) {
      if (event.type === 'token') {
        text += decoder.decode(tokenizer.decodeTokenBytes(event.tokenId), { stream: true });
      } else {
        doneEvent = event;
      }
    }
    text += decoder.decode();
    if (!doneEvent) {
      throw new Error('Worker stream terminated without done event');
    }
    const trimmed = StreamHelper.trimStops(text, params.stops);
    const done = trimmed.matched ? { ...doneEvent, finishReason: 'stop' as const } : doneEvent;
    return { text: trimmed.text, done };
  }
}
