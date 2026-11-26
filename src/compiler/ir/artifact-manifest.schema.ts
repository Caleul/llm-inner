import { z } from 'zod';
import { ArtifactManifestV2Schema } from './artifact-manifest.dto';
import { ArtifactManifestV1Schema } from './artifact-manifest-v1.dto';

export const ArtifactManifestSchema = z.discriminatedUnion('schemaVersion', [
  ArtifactManifestV2Schema,
  ArtifactManifestV1Schema,
]);
export type ArtifactManifestRaw = z.infer<typeof ArtifactManifestSchema>;
