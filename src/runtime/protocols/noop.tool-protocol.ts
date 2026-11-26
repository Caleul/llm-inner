import { OpenAiToolCall, OpenAiToolDef } from '../dtos/openai.dto';
import { ExtractedToolCalls, ParsedToolCall, ToolProtocol } from './tool-protocol.contract';

export class NoopToolProtocol implements ToolProtocol {
  readonly id = 'none';
  readonly openTag = '';
  readonly closeTag = '';

  formatToolsBlock(_tools: readonly OpenAiToolDef[]): string {
    return '';
  }

  formatAssistantCalls(_calls: readonly OpenAiToolCall[]): string {
    return '';
  }

  parseBlock(_inner: string): ParsedToolCall | null {
    return null;
  }

  extract(raw: string): ExtractedToolCalls {
    return { content: raw, toolCalls: [] };
  }
}
