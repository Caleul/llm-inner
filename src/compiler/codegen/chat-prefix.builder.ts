import { readFileSync } from 'node:fs';
import { BpeTokenizer } from '../../runtime/tokenizer/bpe.tokenizer';
import type { HfTokenizerJson } from '../../runtime/tokenizer/tokenizer.types';
import { chatPrefixDefinitions } from '../ir/chat-prefix.definitions';
import type { ChatPrefixVector } from '../ir/chat-prefix.dto';
import type { ModelSpec } from '../ir/model-spec.dto';
import { ChatPrefixSerializer } from './chat-prefix.serializer';

export class ChatPrefixBuilder {
  static build(spec: ModelSpec, tokenizerPath: string): readonly ChatPrefixVector[] {
    const doc = JSON.parse(readFileSync(tokenizerPath, 'utf8')) as HfTokenizerJson;
    const tokenizer = new BpeTokenizer(doc, {
      preTokenizerId: spec.tokenizer.preTokenizerId,
      preTokenizerPattern: spec.tokenizer.preTokenizerPattern,
      normalizer: spec.tokenizer.normalizer,
    });
    return chatPrefixDefinitions(spec.chatTemplate).map((entry) => ({
      name: entry.name,
      ids: tokenizer.encode(entry.text),
      prewarm: entry.prewarm,
    }));
  }

  static serialize(spec: ModelSpec, tokenizerPath: string, outPath: string): number {
    const entries = ChatPrefixBuilder.build(spec, tokenizerPath);
    if (entries.some((entry) => entry.ids.length === 0)) {
      throw new Error('chat prefix entry encoded to zero tokens');
    }
    return ChatPrefixSerializer.serializeFile(entries, outPath);
  }
}
