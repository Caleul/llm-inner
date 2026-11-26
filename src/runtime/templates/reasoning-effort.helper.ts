import { OpenAiChatMessage, ReasoningEffort } from '../dtos/serve-config.dto';
import { ChatMessageHelper } from './chat-template.contract';

export type ActiveReasoningEffort = Exclude<ReasoningEffort, 'off'>;

export interface ReasoningPlan {
  readonly thinking: boolean;
  readonly messages: readonly OpenAiChatMessage[];
  readonly defaultMaxTokens: number;
}

export const EFFORT_HINTS: Record<ActiveReasoningEffort, string> = {
  low: 'Keep internal reasoning brief and direct (a few concise steps) before answering.',
  medium: 'Think carefully through the key steps before giving a clear final answer.',
  high: 'Reason thoroughly, verify edge cases and alternatives deeply before concluding.',
};

const EFFORT_MAX_TOKENS: Record<ActiveReasoningEffort, number> = {
  low: 1024,
  medium: 2048,
  high: 4096,
};

export function resolveReasoningPlan(
  messages: readonly OpenAiChatMessage[],
  enableThinking: boolean | undefined,
  effort: ReasoningEffort | null | undefined,
  defaultThinking: boolean,
): ReasoningPlan {
  const thinking =
    effort === 'off' ? false : (enableThinking ?? (effort != null ? true : defaultThinking));
  if (!thinking || !effort || effort === 'off') {
    return { thinking, messages, defaultMaxTokens: 1024 };
  }
  const hint = EFFORT_HINTS[effort];
  const copy = messages.map((m) => ({ ...m }));
  const idx = copy.findIndex((m) => m.role === 'system' || m.role === 'developer');
  if (idx >= 0) {
    const existing = ChatMessageHelper.extractText(copy[idx]?.content);
    copy[idx] = { role: 'system', content: existing ? `${existing}\n\n${hint}` : hint };
    return { thinking, messages: copy, defaultMaxTokens: EFFORT_MAX_TOKENS[effort] };
  }
  return {
    thinking,
    messages: [{ role: 'system', content: hint }, ...copy],
    defaultMaxTokens: EFFORT_MAX_TOKENS[effort],
  };
}
