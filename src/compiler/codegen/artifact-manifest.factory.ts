import { relative } from 'node:path';
import {
  ArtifactLayout,
  ArtifactManifest,
  ArtifactManifestV2Schema,
} from '../ir/artifact-manifest.dto';
import { BackendDescriptor } from '../ir/backend.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { TokenizerAssets } from './artifact-assets';

export interface ArtifactManifestInput {
  readonly rootDir: string;
  readonly profileId: string;
  readonly checkpointDir: string;
  readonly srcDir: string;
  readonly binDir: string;
  readonly weightsDir: string;
  readonly weightsBundle: string | null;
  readonly tokenizer: TokenizerAssets;
  readonly layout: ArtifactLayout;
  readonly engineSource: string;
  readonly engineHeader: string | null;
  readonly backendSource: string | null;
  readonly engineSources: readonly string[];
  readonly engineBinary: string;
  readonly draftLibrary: string | null;
  readonly spec: ModelSpec;
  readonly backend: BackendDescriptor;
  readonly certified: boolean;
}

export class ArtifactManifestFactory {
  static create(input: ArtifactManifestInput): ArtifactManifest {
    const rel = (path: string): string => relative(input.rootDir, path) || '.';
    const weights = input.weightsBundle ?? input.weightsDir;
    return ArtifactManifestV2Schema.parse({
      schemaVersion: 2,
      generatedAt: new Date().toISOString(),
      profileId: input.profileId,
      checkpointDir: input.checkpointDir,
      model: {
        name: input.spec.modelName,
        slug: input.spec.slug,
        family: input.spec.family,
      },
      paths: {
        srcDir: rel(input.srcDir),
        binDir: rel(input.binDir),
        weightsDir: rel(weights),
        ...(input.weightsBundle ? { weightsBundle: rel(input.weightsBundle) } : {}),
        layout: input.layout,
        ...(input.engineSource ? { engineSource: rel(input.engineSource) } : {}),
        ...(input.engineHeader ? { engineHeader: rel(input.engineHeader) } : {}),
        ...(input.backendSource ? { backendSource: rel(input.backendSource) } : {}),
        engineSources: input.engineSources.map(rel),
        engineBinary: rel(input.engineBinary),
        ...(input.draftLibrary ? { draftLibrary: rel(input.draftLibrary) } : {}),
      },
      spec: input.spec,
      backend: input.backend,
      tokenizer: {
        ...input.spec.tokenizer,
        path: rel(input.tokenizer.path),
        entry: input.tokenizer.entry,
        ...(input.tokenizer.fallbackPath
          ? { fallbackPath: rel(input.tokenizer.fallbackPath) }
          : {}),
      },
      chat: {
        format: input.spec.chatTemplate,
        toolProtocol: input.spec.toolProtocol,
      },
      tuning: input.spec.tuning,
      certification: {
        suite: `${input.profileId}-${input.backend.id}`,
        exact: input.certified,
      },
    });
  }
}
