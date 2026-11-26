import { z } from 'zod';

export const CHAT_TEMPLATE_KINDS = ['chatml', 'llama3', 'raw'] as const;
export type ChatTemplateKind = (typeof CHAT_TEMPLATE_KINDS)[number];

export const TOOL_PROTOCOLS = ['qwen_xml', 'none'] as const;
export type ToolProtocolKind = (typeof TOOL_PROTOCOLS)[number];

export const ChatTemplateSpecSchema = z.object({
  format: z.enum(CHAT_TEMPLATE_KINDS).default('raw'),
  toolProtocol: z.enum(TOOL_PROTOCOLS).default('none'),
  templatePath: z.string().min(1).optional(),
  sourcePath: z.string().min(1).optional(),
});
export type ChatTemplateSpec = z.infer<typeof ChatTemplateSpecSchema>;
