import { QWEN2_PRE_TOKENIZER } from '../../shared/tokenizer-patterns';
import { AddedTokens } from './added-tokens';
import { BpeByteMap } from './bpe-byte-map';
import { BpeMerger } from './bpe-merger';
import { PromptPart } from './prompt-parts';
import { BpeTokenizerOptions, HfTokenizerJson } from './tokenizer.types';

export class BpeTokenizer {
  private static readonly DEFAULT_PRE_TOKENIZER = new RegExp(QWEN2_PRE_TOKENIZER, 'gu');
  private readonly vocab: Map<string, number>;
  private readonly idToBytes: Map<number, Uint8Array>;
  private readonly merger: BpeMerger;
  private readonly preTokenizer: RegExp;
  private readonly added: AddedTokens;
  private readonly utf8Encoder = new TextEncoder();

  constructor(doc: HfTokenizerJson, options: BpeTokenizerOptions = {}) {
    this.vocab = new Map(Object.entries(doc.model.vocab));
    this.idToBytes = new Map();
    this.merger = new BpeMerger(doc.model.merges);
    this.preTokenizer = options.preTokenizerPattern
      ? new RegExp(options.preTokenizerPattern, 'gu')
      : BpeTokenizer.DEFAULT_PRE_TOKENIZER;
    for (const [piece, id] of this.vocab.entries()) {
      this.idToBytes.set(id, BpeByteMap.pieceToBytes(piece));
    }
    this.added = new AddedTokens(doc.added_tokens ?? []);
    for (const [content, id] of this.added.ids) {
      this.idToBytes.set(id, this.utf8Encoder.encode(content));
    }
  }

  /** Encodes trusted text: every added token, control tokens included, is recognized. */
  encode(text: string): number[] {
    return this.encodeParts([{ text, trusted: true }]);
  }

  /**
   * Encodes a templated prompt. Control tokens are only recognized in trusted parts; the plain
   * text between added tokens is pretokenized as one span across part boundaries, so benign
   * prompts encode exactly as `encode(promptText(parts))`.
   */
  encodeParts(parts: readonly PromptPart[]): number[] {
    const ids: number[] = [];
    let pending = '';
    for (const part of parts) {
      for (const chunk of this.added.split(part.text, part.trusted)) {
        const addedId = chunk ? this.added.idOf(chunk, part.trusted) : undefined;
        if (addedId === undefined) {
          pending += chunk;
          continue;
        }
        this.encodePlain(pending, ids);
        pending = '';
        ids.push(addedId);
      }
    }
    this.encodePlain(pending, ids);
    return ids;
  }

  private encodePlain(text: string, ids: number[]): void {
    if (!text) {
      return;
    }
    for (const match of text.normalize('NFC').matchAll(this.preTokenizer)) {
      let encoded = '';
      for (const byte of this.utf8Encoder.encode(match[0])) {
        encoded += BpeByteMap.BYTE_TO_CHAR[byte] ?? '';
      }
      for (const piece of this.merger.split(encoded)) {
        const id = this.vocab.get(piece);
        if (id !== undefined) {
          ids.push(id);
        }
      }
    }
  }

  decodeTokenBytes(tokenId: number): Uint8Array {
    return this.idToBytes.get(tokenId) ?? new Uint8Array(0);
  }

  decode(ids: readonly number[]): string {
    const decoder = new TextDecoder('utf-8');
    let out = '';
    for (const id of ids) {
      out += decoder.decode(this.decodeTokenBytes(id), { stream: true });
    }
    return out + decoder.decode();
  }
}
