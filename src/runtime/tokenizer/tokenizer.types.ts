export interface HfTokenizerJson {
  readonly model: {
    readonly vocab: Record<string, number>;
    readonly merges: readonly (string | readonly [string, string])[];
  };
  readonly added_tokens?: ReadonlyArray<{
    readonly id: number;
    readonly content: string;
    /** `true` for role/turn control tokens; absent is treated as `true`. */
    readonly special?: boolean;
  }>;
}

export interface BpeTokenizerOptions {
  readonly preTokenizerPattern?: string;
}
