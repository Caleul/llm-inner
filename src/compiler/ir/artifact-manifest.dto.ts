import { z } from 'zod';
import { BackendDescriptorSchema } from './backend.dto';
import { ChatTemplateSpecSchema } from './chat-spec.dto';
import { ModelSpecSchema } from './model-spec.dto';
import { ArtifactTokenizerSchema } from './tokenizer-spec.dto';
import { TuningSpecSchema } from './tuning.dto';

export const ArtifactPathsSchema = z.object({
  srcDir: z.string().min(1),
  shadersDir: z.string().min(1).optional(),
  binDir: z.string().min(1),
  weightsDir: z.string().min(1),
  weightsBundle: z.string().min(1).optional(),
  engineSource: z.string().min(1).optional(),
  repackSource: z.string().min(1).optional(),
  engineBinary: z.string().min(1),
  repackBinary: z.string().min(1).optional(),
});
export type ArtifactPaths = z.infer<typeof ArtifactPathsSchema>;

export const ArtifactModelSchema = z.object({
  name: z.string().min(1),
  slug: z.string().min(1),
  family: z.string().min(1),
});
export type ArtifactModel = z.infer<typeof ArtifactModelSchema>;

export const CertificationSchema = z.object({
  suite: z.string().min(1),
  exact: z.boolean().default(false),
  reportPath: z.string().min(1).optional(),
});
export type Certification = z.infer<typeof CertificationSchema>;

export const ArtifactManifestV2Schema = z.object({
  schemaVersion: z.literal(2),
  generatedAt: z.string().min(1),
  profileId: z.string().min(1),
  checkpointDir: z.string().min(1),
  model: ArtifactModelSchema,
  paths: ArtifactPathsSchema,
  spec: ModelSpecSchema,
  backend: BackendDescriptorSchema,
  tokenizer: ArtifactTokenizerSchema,
  chat: ChatTemplateSpecSchema,
  tuning: TuningSpecSchema,
  certification: CertificationSchema.optional(),
});
export type ArtifactManifest = z.infer<typeof ArtifactManifestV2Schema>;
