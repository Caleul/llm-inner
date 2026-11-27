import { ArtifactLayout } from '../ir/artifact-manifest.dto';

export interface BuiltArtifactResult {
  readonly artifactDir: string;
  readonly engineBinary: string;
  readonly layout: ArtifactLayout;
  readonly engineSources: readonly string[];
  readonly draftLibrary?: string;
  /* Legacy fields: F1 no longer emits repack/test binaries, kept optional for callers. */
  readonly repackBinaries?: readonly string[];
  readonly testBinary?: string | null;
}

export interface BuildArtifactOptions {
  /** Overrides the manifest declaration (compile --draft-lib / --no-draft-lib). */
  readonly draftLibrary?: boolean;
}

export abstract class ToolchainContract {
  abstract readonly id: string;

  abstract buildArtifact(
    artifactDir: string,
    force: boolean,
    options?: BuildArtifactOptions,
  ): Promise<BuiltArtifactResult>;

  abstract executeBinary(binaryPath: string, args: readonly string[]): Promise<number>;
}
