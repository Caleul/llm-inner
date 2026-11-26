import { ChatTemplateKind } from '../../compiler/ir/chat-spec.dto';
import { ChatTemplateStrategy } from './chat-template.contract';
import { ChatMlTemplate } from './chatml.template';
import { Llama3Template, RawChatTemplate } from './llama3.template';

export class ChatTemplateRegistry {
  private static readonly TEMPLATES: Record<ChatTemplateKind, ChatTemplateStrategy> = {
    chatml: new ChatMlTemplate(),
    llama3: new Llama3Template(),
    raw: new RawChatTemplate(),
  };

  static get(kind: ChatTemplateKind): ChatTemplateStrategy {
    return ChatTemplateRegistry.TEMPLATES[kind];
  }
}
