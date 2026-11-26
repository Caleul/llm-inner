import { QwenXmlToolProtocol } from '../protocols/qwen-xml/qwen-xml.tool-protocol';
import { ParsedToolCall, ToolProtocol } from '../protocols/tool-protocol.contract';

export interface StreamTextEvent {
  readonly kind: 'text';
  readonly text: string;
}

export interface StreamCallEvent {
  readonly kind: 'tool_call';
  readonly index: number;
  readonly call: ParsedToolCall;
}

export type StreamToolEvent = StreamTextEvent | StreamCallEvent;

function trailingPrefixLen(text: string, tag: string): number {
  const max = Math.min(text.length, tag.length - 1);
  for (let len = max; len > 0; len -= 1) {
    if (text.endsWith(tag.slice(0, len))) {
      return len;
    }
  }
  return 0;
}

export class ToolCallStreamParser {
  private buf = '';
  private inTool = false;
  private callCount = 0;

  constructor(private readonly protocol: ToolProtocol = new QwenXmlToolProtocol()) {}

  get hasToolCalls(): boolean {
    return this.callCount > 0;
  }

  push(chunk: string): StreamToolEvent[] {
    this.buf += chunk;
    const events: StreamToolEvent[] = [];
    while (this.buf.length > 0) {
      if (!this.inTool) {
        const openIdx = this.buf.indexOf(this.protocol.openTag);
        if (openIdx >= 0) {
          if (openIdx > 0) {
            events.push({ kind: 'text', text: this.buf.slice(0, openIdx) });
          }
          this.buf = this.buf.slice(openIdx + this.protocol.openTag.length);
          this.inTool = true;
          continue;
        }
        const hold = trailingPrefixLen(this.buf, this.protocol.openTag);
        const emitLen = this.buf.length - hold;
        if (emitLen > 0) {
          events.push({ kind: 'text', text: this.buf.slice(0, emitLen) });
          this.buf = this.buf.slice(emitLen);
        }
        break;
      }
      const closeIdx = this.buf.indexOf(this.protocol.closeTag);
      if (closeIdx < 0) {
        break;
      }
      const inner = this.buf.slice(0, closeIdx);
      this.buf = this.buf.slice(closeIdx + this.protocol.closeTag.length);
      this.inTool = false;
      const parsed = this.protocol.parseBlock(inner);
      if (parsed) {
        events.push({ kind: 'tool_call', index: this.callCount, call: parsed });
        this.callCount += 1;
      } else {
        const open = this.protocol.openTag;
        const close = this.protocol.closeTag;
        events.push({ kind: 'text', text: `${open}${inner}${close}` });
      }
    }
    return events;
  }

  flush(): StreamToolEvent[] {
    if (!this.buf) {
      return [];
    }
    const rest = this.inTool ? `${this.protocol.openTag}${this.buf}` : this.buf;
    this.buf = '';
    this.inTool = false;
    return rest ? [{ kind: 'text', text: rest }] : [];
  }
}
