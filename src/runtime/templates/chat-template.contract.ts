import { ChatTemplateKind } from '../../compiler/ir/chat-spec.dto';
import { OpenAiChatMessage, OpenAiToolDef } from '../dtos/openai.dto';
import { ToolProtocol } from '../protocols/tool-protocol.contract';
import { BpeTokenizer } from '../tokenizer/bpe.tokenizer';
import { PromptPart, promptText } from '../tokenizer/prompt-parts';

export interface ChatTemplateStrategy {
  readonly kind: ChatTemplateKind;

  /** Prompt as markup (trusted) and message content (untrusted); encode with `encodeParts`. */
  formatParts(
    messages: readonly OpenAiChatMessage[],
    enableThinking: boolean,
    tools?: readonly OpenAiToolDef[],
    toolProtocol?: ToolProtocol,
  ): readonly PromptPart[];

  /** Display form of `formatParts`. */
  format(
    messages: readonly OpenAiChatMessage[],
    enableThinking: boolean,
    tools?: readonly OpenAiToolDef[],
    toolProtocol?: ToolProtocol,
  ): string;

  cachePrefixLen?(
    parts: readonly PromptPart[],
    tokens: readonly number[],
    tokenizer: BpeTokenizer,
  ): number;
}

export abstract class ChatTemplateBase implements ChatTemplateStrategy {
  abstract readonly kind: ChatTemplateKind;

  abstract formatParts(
    messages: readonly OpenAiChatMessage[],
    enableThinking: boolean,
    tools?: readonly OpenAiToolDef[],
    toolProtocol?: ToolProtocol,
  ): readonly PromptPart[];

  format(
    messages: readonly OpenAiChatMessage[],
    enableThinking: boolean,
    tools?: readonly OpenAiToolDef[],
    toolProtocol?: ToolProtocol,
  ): string {
    return promptText(this.formatParts(messages, enableThinking, tools, toolProtocol));
  }
}

export class ChatMessageHelper {
  static extractText(content: OpenAiChatMessage['content']): string {
    if (!content) {
      return '';
    }
    if (typeof content === 'string') {
      return content;
    }
    return content
      .filter((part) => part.type === 'text' && typeof part.text === 'string')
      .map((part) => part.text ?? '')
      .join('');
  }

  static mapRole(role: OpenAiChatMessage['role']): string {
    if (role === 'developer') {
      return 'system';
    }
    if (role === 'tool') {
      return 'user';
    }
    return role;
  }
}
