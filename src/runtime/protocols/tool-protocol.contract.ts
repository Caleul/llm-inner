import { OpenAiToolCall, OpenAiToolDef } from '../dtos/openai.dto';

export interface ParsedToolFunction {
  readonly name: string;
  readonly arguments: string;
}

export interface ParsedToolCall {
  readonly id: string;
  readonly type: 'function';
  readonly function: ParsedToolFunction;
}

export interface ExtractedToolCalls {
  readonly content: string;
  readonly toolCalls: readonly ParsedToolCall[];
}

export interface ToolProtocol {
  readonly id: string;
  readonly openTag: string;
  readonly closeTag: string;

  formatToolsBlock(tools: readonly OpenAiToolDef[]): string;

  formatAssistantCalls(calls: readonly OpenAiToolCall[]): string;

  parseBlock(inner: string): ParsedToolCall | null;

  extract(raw: string): ExtractedToolCalls;
}
