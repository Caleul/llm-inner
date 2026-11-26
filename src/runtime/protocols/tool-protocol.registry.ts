import { ToolProtocolKind } from '../../compiler/ir/chat-spec.dto';
import { NoopToolProtocol } from './noop.tool-protocol';
import { QwenXmlToolProtocol } from './qwen-xml/qwen-xml.tool-protocol';
import { ToolProtocol } from './tool-protocol.contract';

const PROTOCOLS: Record<ToolProtocolKind, ToolProtocol> = {
  qwen_xml: new QwenXmlToolProtocol(),
  none: new NoopToolProtocol(),
};

export class ToolProtocolRegistry {
  static get(kind: ToolProtocolKind): ToolProtocol {
    return PROTOCOLS[kind];
  }
}
