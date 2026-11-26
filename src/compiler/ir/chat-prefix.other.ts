import { EFFORT_HINTS } from '../../runtime/templates/reasoning-effort.helper';
import type { ChatPrefixDefinition } from './chat-prefix.dto';

function entry(name: string, text: string, prewarm = false): ChatPrefixDefinition {
  return { name, text, prewarm };
}

export function llama3Prefixes(): readonly ChatPrefixDefinition[] {
  const start = '<|start_header_id|>';
  const end = '<|end_header_id|>\n\n';
  const efforts = (['low', 'medium', 'high'] as const).map((effort) =>
    entry(
      `llama3.system.effort.${effort}`,
      `<|begin_of_text|>${start}system${end}${EFFORT_HINTS[effort]}<|eot_id|>`,
      true,
    ),
  );
  return [
    entry('llama3.bos', '<|begin_of_text|>'),
    entry('llama3.system.start', `<|begin_of_text|>${start}system${end}`, true),
    entry('llama3.user.start', `${start}user${end}`),
    entry('llama3.assistant.start', `${start}assistant${end}`),
    entry('llama3.turn.end', '<|eot_id|>'),
    ...efforts,
  ];
}

export function rawPrefixes(): readonly ChatPrefixDefinition[] {
  const efforts = (['low', 'medium', 'high'] as const).map((effort) =>
    entry(`raw.system.effort.${effort}`, `${EFFORT_HINTS[effort]}\n\n`, true),
  );
  return [
    entry('raw.system.start', 'system: '),
    entry('raw.user.start', 'user: '),
    entry('raw.assistant.start', 'assistant: '),
    ...efforts,
  ];
}
