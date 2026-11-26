import { z } from 'zod';

export const ReasoningEffortSchema = z.enum(['off', 'low', 'medium', 'high']);
export type ReasoningEffort = z.infer<typeof ReasoningEffortSchema>;

const ContentPartSchema = z.object({ type: z.string(), text: z.string().optional() });
const ContentUnion = z.union([z.string(), z.array(ContentPartSchema)]);

export const OpenAiToolCallSchema = z.object({
  id: z.string().optional(),
  type: z.string().optional(),
  function: z.object({
    name: z.string().min(1),
    arguments: z.union([z.string(), z.record(z.string(), z.unknown())]).optional(),
  }),
});
export type OpenAiToolCall = z.infer<typeof OpenAiToolCallSchema>;

export const OpenAiToolDefSchema = z.object({
  type: z.string().default('function'),
  function: z.object({
    name: z.string().min(1),
    description: z.string().optional(),
    parameters: z.unknown().optional(),
  }),
});
export type OpenAiToolDef = z.infer<typeof OpenAiToolDefSchema>;

export const OpenAiChatMessageSchema = z.object({
  role: z.enum(['system', 'user', 'assistant', 'developer', 'tool']),
  content: ContentUnion.nullable().optional(),
  tool_calls: z.array(OpenAiToolCallSchema).nullable().optional(),
  tool_call_id: z.string().nullable().optional(),
  name: z.string().nullable().optional(),
  reasoning_content: z.string().nullable().optional(),
});
export type OpenAiChatMessage = z.infer<typeof OpenAiChatMessageSchema>;

const StopUnion = z.union([z.string(), z.array(z.string())]);
const StopSchema = StopUnion.nullable().optional();

const SamplingFields = {
  temperature: z.number().min(0).max(2).nullable().optional(),
  top_p: z.number().gt(0).max(1).nullable().optional(),
  top_k: z.number().int().min(0).max(1_000_000).nullable().optional(),
  seed: z.number().int().min(0).nullable().optional(),
};

export const OpenAiChatRequestSchema = z.object({
  model: z.string().optional(),
  messages: z.array(OpenAiChatMessageSchema).min(1),
  max_tokens: z.number().int().min(1).max(32768).nullable().optional(),
  max_completion_tokens: z.number().int().min(1).max(32768).nullable().optional(),
  stream: z.boolean().default(false),
  stop: StopSchema,
  tools: z.array(OpenAiToolDefSchema).nullable().optional(),
  tool_choice: z.unknown().optional(),
  enable_thinking: z.boolean().optional(),
  reasoning_effort: ReasoningEffortSchema.nullable().optional(),
  ...SamplingFields,
});
export type OpenAiChatRequest = z.infer<typeof OpenAiChatRequestSchema>;

export const OpenAiCompletionRequestSchema = z.object({
  model: z.string().optional(),
  prompt: z.string().min(1),
  max_tokens: z.number().int().min(1).max(32768).nullable().optional(),
  stream: z.boolean().default(false),
  stop: StopSchema,
  ...SamplingFields,
});
export type OpenAiCompletionRequest = z.infer<typeof OpenAiCompletionRequestSchema>;
