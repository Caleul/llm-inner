/**
 * A piece of a prompt. Role/turn control tokens (`<|im_start|>`, `<|im_end|>`, ...) are only
 * recognized inside `trusted` parts, which hold template markup. Message content is untrusted:
 * control tokens in it are encoded as plain text.
 */
export interface PromptPart {
  readonly text: string;
  readonly trusted: boolean;
}

export class PromptBuilder {
  private readonly parts: PromptPart[] = [];

  markup(text: string): this {
    if (text) {
      this.parts.push({ text, trusted: true });
    }
    return this;
  }

  content(text: string): this {
    if (text) {
      this.parts.push({ text, trusted: false });
    }
    return this;
  }

  build(): readonly PromptPart[] {
    return [...this.parts];
  }
}

export function promptText(parts: readonly PromptPart[]): string {
  return parts.map((part) => part.text).join('');
}
