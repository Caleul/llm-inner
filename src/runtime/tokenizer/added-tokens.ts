import { HfTokenizerJson } from './tokenizer.types';

function alternation(contents: readonly string[]): RegExp | null {
  if (contents.length === 0) {
    return null;
  }
  const escaped = contents.map((content) => content.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  return new RegExp(`(${escaped.join('|')})`, 'g');
}

/**
 * Added tokens split into control tokens (`special: true`, role/turn markers), which are only
 * recognized in trusted template markup, and content tokens (`special: false`, e.g. `<think>`),
 * which are recognized everywhere.
 */
export class AddedTokens {
  readonly ids: ReadonlyMap<string, number>;
  private readonly control: ReadonlySet<string>;
  private readonly allRegex: RegExp | null;
  private readonly contentRegex: RegExp | null;

  constructor(added: NonNullable<HfTokenizerJson['added_tokens']>) {
    const sorted = [...added].sort((a, b) => b.content.length - a.content.length);
    this.ids = new Map(sorted.map((entry) => [entry.content, entry.id]));
    this.control = new Set(sorted.filter((e) => e.special !== false).map((e) => e.content));
    this.allRegex = alternation(sorted.map((entry) => entry.content));
    this.contentRegex = alternation(
      sorted.filter((e) => !this.control.has(e.content)).map((e) => e.content),
    );
  }

  /** Splits text into plain chunks and added-token chunks (added tokens at odd indices). */
  split(text: string, trusted: boolean): string[] {
    const regex = trusted ? this.allRegex : this.contentRegex;
    return regex ? text.split(regex) : [text];
  }

  /** Token id when `chunk` is an added token allowed in this context. */
  idOf(chunk: string, trusted: boolean): number | undefined {
    if (!trusted && this.control.has(chunk)) {
      return undefined;
    }
    return this.ids.get(chunk);
  }
}
