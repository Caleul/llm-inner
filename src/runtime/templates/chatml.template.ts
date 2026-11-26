import { OpenAiChatMessage, OpenAiToolDef } from '../dtos/openai.dto';
import { QwenXmlToolProtocol } from '../protocols/qwen-xml/qwen-xml.tool-protocol';
import { ToolProtocol } from '../protocols/tool-protocol.contract';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { PromptBuilder, PromptPart } from '../tokenizer/prompt-parts';
import { ChatMessageHelper, ChatTemplateBase } from './chat-template.contract';

const SYS_START = '<|im_start|>system\n';
const SYS_END = '<|im_end|>\n';

export class ChatMlTemplate extends ChatTemplateBase {
  readonly kind = 'chatml' as const;
  private static readonly DEFAULT_PROTOCOL = new QwenXmlToolProtocol();

  formatParts(
    messages: readonly OpenAiChatMessage[],
    enableThinking: boolean,
    tools?: readonly OpenAiToolDef[],
    toolProtocol?: ToolProtocol,
  ): readonly PromptPart[] {
    const protocol = toolProtocol ?? ChatMlTemplate.DEFAULT_PROTOCOL;
    const hasTools = Boolean(tools && tools.length > 0);
    const prompt = new PromptBuilder();
    let startIdx = 0;

    if (hasTools && tools) {
      const toolsBlock = protocol.formatToolsBlock(tools);
      const first = messages[0];
      if (first && (first.role === 'system' || first.role === 'developer')) {
        const sysText = ChatMessageHelper.extractText(first.content).trim();
        const combined = sysText ? `${toolsBlock}\n\n${sysText}` : toolsBlock;
        prompt.markup(SYS_START).content(combined).markup(SYS_END);
        startIdx = 1;
      } else {
        prompt.markup(SYS_START).content(toolsBlock).markup(SYS_END);
      }
    }

    for (let i = startIdx; i < messages.length; i += 1) {
      const msg = messages[i];
      if (!msg) {
        continue;
      }
      const text = ChatMessageHelper.extractText(msg.content);

      if (msg.role === 'tool') {
        const prev = i > startIdx ? messages[i - 1] : undefined;
        const next = messages[i + 1];
        if (prev?.role !== 'tool') {
          prompt.markup('<|im_start|>user');
        }
        prompt.markup('\n<tool_response>\n').content(text).markup('\n</tool_response>');
        if (next?.role !== 'tool') {
          prompt.markup('<|im_end|>\n');
        }
        continue;
      }

      if (msg.role === 'assistant' && msg.tool_calls && msg.tool_calls.length > 0) {
        const calls = protocol.formatAssistantCalls(msg.tool_calls);
        const body = text.trim() ? `${text.trim()}\n\n${calls}` : calls;
        prompt.markup('<|im_start|>assistant\n');
        if (msg.reasoning_content) {
          prompt.markup('<think>\n').content(msg.reasoning_content.trim()).markup('\n</think>\n\n');
        } else if (!enableThinking && !body.startsWith('<think>')) {
          prompt.markup('<think>\n\n</think>\n\n');
        }
        prompt.content(body).markup('<|im_end|>\n');
        continue;
      }

      const role = ChatMessageHelper.mapRole(msg.role);
      prompt.markup(`<|im_start|>${role}\n`).content(text).markup('<|im_end|>\n');
    }

    prompt.markup('<|im_start|>assistant\n');
    if (!enableThinking) {
      prompt.markup('<think>\n\n</think>\n\n');
    }
    return prompt.build();
  }

  /** Token length of the leading system block, when the engine can reuse it as a cached prefix. */
  cachePrefixLen(parts: readonly PromptPart[], tokens: readonly number[], tok: BpeTokenizer) {
    const first = parts[0];
    const end = parts.findIndex((part) => part.trusted && part.text === SYS_END);
    if (!first?.trusted || first.text !== SYS_START || end < 0) {
      return 0;
    }
    const prefix = tok.encodeParts(parts.slice(0, end + 1));
    const reusable = prefix.length >= 16 && prefix.length < tokens.length;
    return reusable && prefix.every((id, idx) => id === tokens[idx]) ? prefix.length : 0;
  }
}
