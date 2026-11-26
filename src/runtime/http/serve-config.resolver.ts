import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { ServeConfig, ServeConfigSchema } from '../dtos/serve-config.dto';

export class ServeConfigResolver {
  static resolve(partial: Partial<ServeConfig>, manifest: ArtifactManifest): ServeConfig {
    if (!partial.artifactDir) {
      throw new Error('Missing required option --artifact=<dir>');
    }
    return ServeConfigSchema.parse({
      ...manifest.tuning,
      ...partial,
      artifactDir: partial.artifactDir,
      options: { ...manifest.tuning.options, ...(partial.options ?? {}) },
    });
  }
}
