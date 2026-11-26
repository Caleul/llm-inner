import { relative } from 'node:path';
import { ArtifactManifest, ArtifactManifestV2Schema } from '../ir/artifact-manifest.dto';
import { BackendDescriptor } from '../ir/backend.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export interface ArtifactManifestInput {
  readonly rootDir: string;
  readonly profileId: string;
  readonly checkpointDir: string;
  readonly srcDir: string;
  readonly binDir: string;
  readonly weightsDir: string;
  readonly weightsBundle: string | null;
  readonly tokenizerPath: string;
  readonly tokenizerSpecPath: string;
  readonly chatTemplatePath: string;
  readonly chatSourcePath: string | null;
  readonly engineSource: string;
  readonly repackSource: string;
  readonly engineBinary: string;
  readonly repackBinary: string;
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
        engineSource: rel(input.engineSource),
        repackSource: rel(input.repackSource),
        engineBinary: rel(input.engineBinary),
        repackBinary: rel(input.repackBinary),
      },
      spec: input.spec,
      backend: input.backend,
      tokenizer: {
        ...input.spec.tokenizer,
        path: rel(input.tokenizerPath),
        specPath: rel(input.tokenizerSpecPath),
      },
      chat: {
        format: input.spec.chatTemplate,
        toolProtocol: input.spec.toolProtocol,
        templatePath: rel(input.chatTemplatePath),
        ...(input.chatSourcePath ? { sourcePath: rel(input.chatSourcePath) } : {}),
      },
      tuning: input.spec.tuning,
      certification: {
        suite: `${input.profileId}-${input.backend.id}`,
        exact: input.certified,
      },
    });
  }
}
