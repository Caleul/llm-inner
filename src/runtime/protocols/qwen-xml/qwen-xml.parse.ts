import { randomUUID } from 'node:crypto';
import { ExtractedToolCalls, ParsedToolCall } from '../tool-protocol.contract';

interface JsonCallCandidate {
  readonly name?: string;
  readonly arguments?: unknown;
}

function coerceParamValue(raw: string): unknown {
  const t = raw.trim();
  if (t === 'true' || t === 'false' || t === 'null') {
    return JSON.parse(t);
  }
  if (/^-?\d+(\.\d+)?$/.test(t)) {
    return Number(t);
  }
  if ((t.startsWith('{') && t.endsWith('}')) || (t.startsWith('[') && t.endsWith(']'))) {
    try {
      return JSON.parse(t);
    } catch {
      return raw;
    }
  }
  return raw;
}

function makeCall(name: string, argsJson: string): ParsedToolCall {
  return {
    id: `call_${randomUUID().slice(0, 12)}`,
    type: 'function',
    function: { name, arguments: argsJson },
  };
}

export class QwenToolParseHelper {
  static parseBlock(inner: string): ParsedToolCall | null {
    const body = inner.trim();
    const fnMatch = body.match(/<function=([^>\s]+)>([\s\S]*?)(?:<\/function>|$)/);
    if (fnMatch) {
      const args: Record<string, unknown> = {};
      for (const m of (fnMatch[2] ?? '').matchAll(
        /<parameter=([^>\s]+)>([\s\S]*?)<\/parameter>/g,
      )) {
        const key = (m[1] ?? '').trim();
        const val = (m[2] ?? '').replace(/^\r?\n/, '').replace(/\r?\n$/, '');
        if (key) {
          args[key] = coerceParamValue(val);
        }
      }
      return makeCall((fnMatch[1] ?? '').trim(), JSON.stringify(args));
    }
    try {
      const obj = JSON.parse(body) as JsonCallCandidate;
      if (typeof obj?.name === 'string' && obj.name.length > 0) {
        const argsStr =
          typeof obj.arguments === 'string' ? obj.arguments : JSON.stringify(obj.arguments ?? {});
        return makeCall(obj.name, argsStr);
      }
    } catch {
      return null;
    }
    return null;
  }

  static extract(raw: string): ExtractedToolCalls {
    const toolCalls: ParsedToolCall[] = [];
    const content = raw
      .replace(/<tool_call>([\s\S]*?)<\/tool_call>/g, (full, inner: string) => {
        const parsed = QwenToolParseHelper.parseBlock(inner);
        if (!parsed) {
          return full;
        }
        toolCalls.push(parsed);
        return '';
      })
      .trim();
    return { content, toolCalls };
  }
}
