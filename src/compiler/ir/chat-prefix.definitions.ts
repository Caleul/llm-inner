import { chatMlPrefixes } from './chat-prefix.chatml';
import type { ChatPrefixDefinition } from './chat-prefix.dto';
import { llama3Prefixes, rawPrefixes } from './chat-prefix.other';
import type { ChatTemplateKind } from './chat-spec.dto';

export function chatPrefixDefinitions(template: ChatTemplateKind): readonly ChatPrefixDefinition[] {
  if (template === 'llama3') {
    return llama3Prefixes();
  }
  if (template === 'raw') {
    return rawPrefixes();
  }
  return chatMlPrefixes();
}
