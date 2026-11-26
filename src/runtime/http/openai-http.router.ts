import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { ServeConfig } from '../dtos/serve-config.dto';
import { SystemMetricsCollector } from '../metrics/system-metrics.collector';
import { ToolProtocolRegistry } from '../protocols/tool-protocol.registry';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { NativeWorkerAdapter } from '../worker/native-worker.adapter';
import { ChatUiAsset } from './chat-ui.asset';
import { CORS_HEADERS, JSON_HEADERS, SSE_HEADERS } from './http-headers.constant';
import { OpenAiRequestMapper } from './openai-request.mapper';
import { OpenAiResponseBuilder } from './openai-response.builder';
import { SseStream } from './sse.stream';
import { StreamDispatchParams, StreamHelper } from './stream.helper';

export class OpenAiHttpRouter {
  constructor(
    private readonly config: ServeConfig,
    private readonly manifest: ArtifactManifest,
    private readonly tokenizer: BpeTokenizer,
    private readonly worker: NativeWorkerAdapter,
  ) {}

  private get modelName(): string {
    return this.config.modelNameOverride ?? this.manifest.model.name;
  }

  private json(body: unknown, status = 200): Response {
    return new Response(JSON.stringify(body), { status, headers: JSON_HEADERS });
  }

  private async dispatch(params: StreamDispatchParams): Promise<Response> {
    if (params.stream) {
      return new Response(SseStream.build(this.worker, this.tokenizer, params), {
        status: 200,
        headers: SSE_HEADERS,
      });
    }
    const { text, done } = await StreamHelper.collectFull(this.worker, this.tokenizer, params);
    if (params.kind === 'chat') {
      const protocol = ToolProtocolRegistry.get(this.manifest.chat.toolProtocol);
      const extracted = params.hasTools ? protocol.extract(text) : { content: text, toolCalls: [] };
      const body = OpenAiResponseBuilder.chatCompletion(
        params.request.id,
        params.model,
        extracted.content,
        done,
        extracted.toolCalls,
      );
      return this.json(body);
    }
    return this.json(
      OpenAiResponseBuilder.textCompletion(params.request.id, params.model, text, done),
    );
  }

  async handle(req: Request): Promise<Response> {
    const { pathname } = new URL(req.url);
    if (req.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }
    if (req.method === 'GET' && (pathname === '/' || pathname === '/chat')) {
      return ChatUiAsset.response();
    }
    if (req.method === 'GET' && pathname === '/health') {
      const { ready } = this.worker.getStatus();
      return this.json({
        status: 'ok',
        model: this.modelName,
        family: this.manifest.model.family,
        backend: this.manifest.backend.id,
        worker: ready,
      });
    }
    if (req.method === 'GET' && pathname === '/v1/metrics') {
      const { pid, ready, lastDone } = this.worker.getStatus();
      return this.json(SystemMetricsCollector.collect(this.modelName, pid, ready, lastDone));
    }
    if (req.method === 'GET' && pathname === '/v1/models') {
      return this.json(OpenAiResponseBuilder.modelsList(this.modelName));
    }
    if (req.method === 'POST' && pathname === '/v1/chat/completions') {
      const body = await req.json();
      return this.dispatch(
        OpenAiRequestMapper.fromChat(body, this.config, this.manifest, this.tokenizer),
      );
    }
    if (req.method === 'POST' && pathname === '/v1/completions') {
      const body = await req.json();
      return this.dispatch(
        OpenAiRequestMapper.fromCompletion(body, this.config, this.manifest, this.tokenizer),
      );
    }
    return this.json(OpenAiResponseBuilder.error('Not found', 'not_found_error'), 404);
  }
}
