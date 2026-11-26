import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { ServeConfig } from '../dtos/serve-config.dto';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { NativeWorkerAdapter } from '../worker/native-worker.adapter';
import { JSON_HEADERS } from './http-headers.constant';
import { OpenAiHttpRouter } from './openai-http.router';
import { OpenAiResponseBuilder } from './openai-response.builder';

export class OpenAiHttpServer {
  private server: ReturnType<typeof Bun.serve> | null = null;
  private readonly router: OpenAiHttpRouter;

  constructor(
    private readonly config: ServeConfig,
    manifest: ArtifactManifest,
    tokenizer: BpeTokenizer,
    worker: NativeWorkerAdapter,
  ) {
    this.router = new OpenAiHttpRouter(config, manifest, tokenizer, worker);
  }

  start(): ReturnType<typeof Bun.serve> {
    this.server = Bun.serve({
      hostname: this.config.host,
      port: this.config.port,
      idleTimeout: 255,
      fetch: async (req) => {
        try {
          return await this.router.handle(req);
        } catch (error: unknown) {
          const msg = error instanceof Error ? error.message : String(error);
          return new Response(JSON.stringify(OpenAiResponseBuilder.error(msg)), {
            status: 400,
            headers: JSON_HEADERS,
          });
        }
      },
    });
    return this.server;
  }

  stop(): void {
    this.server?.stop(true);
    this.server = null;
  }
}
