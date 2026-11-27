import { z } from 'zod';
import { BackendDescriptorSchema } from './backend.dto';
import { ChatTemplateSpecSchema } from './chat-spec.dto';
import { ModelSpecSchema } from './model-spec.dto';
import { ArtifactTokenizerSchema } from './tokenizer-spec.dto';
import { TuningSpecSchema } from './tuning.dto';

export const ARTIFACT_LAYOUTS = ['single', 'split'] as const;
export const ArtifactLayoutSchema = z.enum(ARTIFACT_LAYOUTS);
export type ArtifactLayout = z.infer<typeof ArtifactLayoutSchema>;

export const ArtifactPathsSchema = z.object({
  srcDir: z.string().min(1),
  shadersDir: z.string().min(1).optional(),
  binDir: z.string().min(1),
  weightsDir: z.string().min(1),
  weightsBundle: z.string().min(1).optional(),
  /* v2 shipping layout: single = engine.m/engine.cu, split = engine.h + engine.c + backend. */
  layout: ArtifactLayoutSchema.optional(),
  engineSource: z.string().min(1).optional(),
  engineHeader: z.string().min(1).optional(),
  backendSource: z.string().min(1).optional(),
  engineSources: z.array(z.string().min(1)).min(1).optional(),
  engineBinary: z.string().min(1),
  draftLibrary: z.string().min(1).optional(),
  /* Legacy fields still accepted when loading pre-F1 manifests. */
  repackSource: z.string().min(1).optional(),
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
