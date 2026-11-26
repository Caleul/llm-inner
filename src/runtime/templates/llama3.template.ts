import { OpenAiChatMessage, OpenAiToolDef } from '../dtos/openai.dto';
import { ToolProtocol } from '../protocols/tool-protocol.contract';
import { PromptBuilder, PromptPart } from '../tokenizer/prompt-parts';
import { ChatMessageHelper, ChatTemplateBase } from './chat-template.contract';

export class Llama3Template extends ChatTemplateBase {
  readonly kind = 'llama3' as const;

  formatParts(
    messages: readonly OpenAiChatMessage[],
    _enableThinking: boolean,
    _tools?: readonly OpenAiToolDef[],
    _toolProtocol?: ToolProtocol,
  ): readonly PromptPart[] {
    const prompt = new PromptBuilder().markup('<|begin_of_text|>');
    for (const message of messages) {
      const role = ChatMessageHelper.mapRole(message.role);
      prompt
        .markup(`<|start_header_id|>${role}<|end_header_id|>\n\n`)
        .content(ChatMessageHelper.extractText(message.content))
        .markup('<|eot_id|>');
    }
    prompt.markup('<|start_header_id|>assistant<|end_header_id|>\n\n');
    return prompt.build();
  }
}

export class RawChatTemplate extends ChatTemplateBase {
  readonly kind = 'raw' as const;

  formatParts(
    messages: readonly OpenAiChatMessage[],
    _enableThinking: boolean,
    _tools?: readonly OpenAiToolDef[],
    _toolProtocol?: ToolProtocol,
  ): readonly PromptPart[] {
    const prompt = new PromptBuilder();
    messages.forEach((message, idx) => {
      if (idx > 0) {
        prompt.markup('\n');
      }
      prompt
        .markup(`${ChatMessageHelper.mapRole(message.role)}: `)
        .content(ChatMessageHelper.extractText(message.content));
    });
    prompt.markup('\nassistant: ');
    return prompt.build();
  }
}
