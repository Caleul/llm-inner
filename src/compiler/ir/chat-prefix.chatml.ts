import { QWEN_TOOL_RULES } from '../../runtime/protocols/qwen-xml/qwen-xml.format';
import { EFFORT_HINTS } from '../../runtime/templates/reasoning-effort.helper';
import type { ChatPrefixDefinition } from './chat-prefix.dto';

const SYS_START = '<|im_start|>system\n';
const SYS_END = '<|im_end|>\n';
const USER_START = '<|im_start|>user\n';
const ASSISTANT_START = '<|im_start|>assistant\n';

function entry(name: string, text: string, prewarm = false): ChatPrefixDefinition {
  return { name, text, prewarm };
}

export function chatMlPrefixes(): readonly ChatPrefixDefinition[] {
  const toolsHeader = `${SYS_START}# Tools\n\nYou have access to the following functions:\n\n<tools>\n`;
  const toolsFooter = `\n</tools>\n\n${QWEN_TOOL_RULES}`;
  const efforts = (['low', 'medium', 'high'] as const).map((effort) =>
    entry(`chatml.system.effort.${effort}`, `${SYS_START}${EFFORT_HINTS[effort]}${SYS_END}`, true),
  );
  return [
    entry('chatml.system.start', SYS_START),
    entry('chatml.system.end', SYS_END),
    entry('chatml.user.start', USER_START),
    entry('chatml.user.tool_start', `${USER_START}<tool_response>\n`),
    entry('chatml.tool.response.end', '\n</tool_response>'),
    entry('chatml.assistant.start', ASSISTANT_START),
    entry('chatml.assistant.think_off', `${ASSISTANT_START}<think>\n\n</think>\n\n`),
    entry('chatml.tools.header', toolsHeader, true),
    entry('chatml.tools.footer', toolsFooter),
    entry('chatml.tool.rules', QWEN_TOOL_RULES),
    ...efforts,
  ];
}
