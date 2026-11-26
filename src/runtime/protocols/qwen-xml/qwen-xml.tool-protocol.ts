import { OpenAiToolCall, OpenAiToolDef } from '../../dtos/openai.dto';
import { ExtractedToolCalls, ParsedToolCall, ToolProtocol } from '../tool-protocol.contract';
import { QwenToolFormatHelper } from './qwen-xml.format';
import { QwenToolParseHelper } from './qwen-xml.parse';

export class QwenXmlToolProtocol implements ToolProtocol {
  readonly id = 'qwen_xml';
  readonly openTag = '<tool_call>';
  readonly closeTag = '</tool_call>';

  formatToolsBlock(tools: readonly OpenAiToolDef[]): string {
    return QwenToolFormatHelper.formatToolsBlock(tools);
  }

  formatAssistantCalls(calls: readonly OpenAiToolCall[]): string {
    return QwenToolFormatHelper.formatAssistantCalls(calls);
  }

  parseBlock(inner: string): ParsedToolCall | null {
    return QwenToolParseHelper.parseBlock(inner);
  }

  extract(raw: string): ExtractedToolCalls {
    return QwenToolParseHelper.extract(raw);
  }
}
