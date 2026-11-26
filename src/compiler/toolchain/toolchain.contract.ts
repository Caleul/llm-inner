export interface BuiltArtifactResult {
  readonly artifactDir: string;
  readonly engineBinary: string;
  readonly repackBinaries: readonly string[];
  readonly testBinary: string | null;
}

export abstract class ToolchainContract {
  abstract readonly id: string;

  abstract buildArtifact(artifactDir: string, force: boolean): Promise<BuiltArtifactResult>;

  abstract executeBinary(binaryPath: string, args: readonly string[]): Promise<number>;
}
