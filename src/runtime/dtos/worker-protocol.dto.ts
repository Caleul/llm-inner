export interface WorkerGenerateRequest {
  readonly id: string;
  readonly tokens: readonly number[];
  readonly maxTokens: number;
  readonly stopTokens: readonly number[];
  readonly cachePrefixLen?: number;
  readonly temperature?: number;
  readonly topP?: number;
  readonly topK?: number;
  readonly seed?: number;
}

export interface WorkerReadyEvent {
  readonly type: 'ready';
  readonly model?: string;
  readonly mode: string;
  readonly lmhead: string;
  readonly maxCtx: number;
  readonly prefillB?: number;
  readonly mlock?: boolean;
  readonly lockedGB?: number;
  readonly prefixCacheSlots?: number;
  readonly prewarmedEfforts?: number;
  readonly residency?: string;
  readonly weights?: string;
  readonly rssGB: number;
  readonly loadSec: number;
}

export interface WorkerTokenEvent {
  readonly type: 'token';
  readonly id: string;
  readonly tokenId: number;
}

export interface WorkerDoneEvent {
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

export interface WorkerErrorEvent {
  readonly type: 'error';
  readonly id: string;
  readonly message: string;
}

export type WorkerEvent = WorkerReadyEvent | WorkerTokenEvent | WorkerDoneEvent | WorkerErrorEvent;
