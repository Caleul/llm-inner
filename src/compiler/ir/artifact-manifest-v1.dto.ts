import { z } from 'zod';
import { ArtifactPathsSchema } from './artifact-manifest.dto';
import { ModelSpecSchema } from './model-spec.dto';

export const ArtifactManifestV1Schema = z.object({
  schemaVersion: z.literal(1),
  generatedAt: z.string().min(1),
  profileId: z.string().min(1),
  checkpointDir: z.string().min(1),
  tokenizerPath: z.string().min(1),
  paths: ArtifactPathsSchema,
  spec: ModelSpecSchema,
});
export type ArtifactManifestV1 = z.infer<typeof ArtifactManifestV1Schema>;
