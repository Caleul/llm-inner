import { randomUUID } from 'node:crypto';
import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import {
  OpenAiChatRequestSchema,
  OpenAiCompletionRequestSchema,
  ServeConfig,
} from '../dtos/serve-config.dto';
import { WorkerGenerateRequest } from '../dtos/worker-protocol.dto';
import { ToolProtocolRegistry } from '../protocols/tool-protocol.registry';
import { ChatTemplateRegistry } from '../templates/chat-template.registry';
import { resolveReasoningPlan } from '../templates/reasoning-effort.helper';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { StreamDispatchParams, StreamHelper } from './stream.helper';

export class OpenAiRequestMapper {
  private static mapSampling(input: {
    temperature?: number | null;
    top_p?: number | null;
    top_k?: number | null;
    seed?: number | null;
  }): Partial<WorkerGenerateRequest> {
    return {
      ...(input.temperature != null ? { temperature: input.temperature } : {}),
      ...(input.top_p != null ? { topP: input.top_p } : {}),
      ...(input.top_k != null ? { topK: input.top_k } : {}),
      ...(input.seed != null ? { seed: input.seed } : {}),
    };
  }

  static fromChat(
    body: unknown,
    config: ServeConfig,
    manifest: ArtifactManifest,
    tokenizer: BpeTokenizer,
  ): StreamDispatchParams {
    const parsed = OpenAiChatRequestSchema.parse(body);
    const tools = parsed.tools ?? undefined;
    const hasTools = Boolean(tools && tools.length > 0 && parsed.tool_choice !== 'none');
    const plan = resolveReasoningPlan(
      parsed.messages,
      parsed.enable_thinking,
      parsed.reasoning_effort,
      config.enableThinking,
    );
    const template = ChatTemplateRegistry.get(manifest.chat.format);
    const toolProtocol = ToolProtocolRegistry.get(manifest.chat.toolProtocol);
    const parts = template.formatParts(
      plan.messages,
      plan.thinking,
      hasTools ? tools : undefined,
      toolProtocol,
    );
    const tokens = tokenizer.encodeParts(parts);
    const cachePrefixLen = template.cachePrefixLen?.(parts, tokens, tokenizer) ?? 0;
    return {
      kind: 'chat',
      model: parsed.model ?? config.modelNameOverride ?? manifest.model.name,
      stops: StreamHelper.normalizeStops(parsed.stop ?? undefined),
      stream: parsed.stream,
      hasTools,
      toolProtocol: manifest.chat.toolProtocol,
      request: {
        id: `chatcmpl-${randomUUID().slice(0, 12)}`,
        tokens,
        maxTokens: parsed.max_completion_tokens ?? parsed.max_tokens ?? plan.defaultMaxTokens,
        stopTokens: manifest.spec.eosTokenIds,
        ...(cachePrefixLen ? { cachePrefixLen } : {}),
        ...OpenAiRequestMapper.mapSampling(parsed),
      },
    };
  }

  static fromCompletion(
    body: unknown,
    config: ServeConfig,
    manifest: ArtifactManifest,
    tokenizer: BpeTokenizer,
  ): StreamDispatchParams {
    const parsed = OpenAiCompletionRequestSchema.parse(body);
    return {
      kind: 'completion',
      model: parsed.model ?? config.modelNameOverride ?? manifest.model.name,
      stops: StreamHelper.normalizeStops(parsed.stop ?? undefined),
      stream: parsed.stream,
      toolProtocol: 'none',
      request: {
        id: `cmpl-${randomUUID().slice(0, 12)}`,
        // Raw completions: the client owns the whole prompt, control tokens included.
        tokens: tokenizer.encode(parsed.prompt),
        maxTokens: parsed.max_tokens ?? 1024,
        stopTokens: manifest.spec.eosTokenIds,
        ...OpenAiRequestMapper.mapSampling(parsed),
      },
    };
  }
}
