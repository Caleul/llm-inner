export interface ChatPrefixDefinition {
  readonly name: string;
  readonly text: string;
  readonly prewarm: boolean;
}

export interface ChatPrefixVector {
  readonly name: string;
  readonly ids: readonly number[];
  readonly prewarm: boolean;
}
