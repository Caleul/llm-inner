import { OpenAiToolCall, OpenAiToolDef } from '../../dtos/openai.dto';

export const QWEN_TOOL_RULES = [
  'If you choose to call a function ONLY reply in the following format with NO suffix:',
  '',
  '<tool_call>',
  '<function=example_function_name>',
  '<parameter=example_parameter_1>',
  'value_1',
  '</parameter>',
  '</function>',
  '</tool_call>',
  '',
  '<IMPORTANT>',
  'Reminder:',
  '- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags',
  '- Required parameters MUST be specified',
  '- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after',
  '- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls',
  '</IMPORTANT>',
].join('\n');

function parseArgsObject(raw: OpenAiToolCall['function']['arguments']): Record<string, unknown> {
  if (!raw) {
    return {};
  }
  if (typeof raw !== 'string') {
    return raw;
  }
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

export class QwenToolFormatHelper {
  static formatToolsBlock(tools: readonly OpenAiToolDef[]): string {
    const defs = tools.map((t) => JSON.stringify(t)).join('\n');
    return `# Tools\n\nYou have access to the following functions:\n\n<tools>\n${defs}\n</tools>\n\n${QWEN_TOOL_RULES}`;
  }

  static formatAssistantCalls(calls: readonly OpenAiToolCall[]): string {
    return calls
      .map((call) => {
        const args = parseArgsObject(call.function.arguments);
        const params = Object.entries(args)
          .map(([k, v]) => {
            const val = typeof v === 'string' ? v : JSON.stringify(v);
            return `<parameter=${k}>\n${val}\n</parameter>\n`;
          })
          .join('');
        return `<tool_call>\n<function=${call.function.name}>\n${params}</function>\n</tool_call>`;
      })
      .join('\n');
  }
}
