import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { ArtifactManifestSchema } from '../../compiler/ir/artifact-manifest.schema';
import { BenchmarkReport, BenchmarkReportSchema } from '../dtos/benchmark-report.dto';
import { normalizeArtifactPaths } from './artifact-manifest.paths';
import { upgradeManifestV1 } from './artifact-manifest.upgrader';

export class ArtifactManifestLoader {
  static load(artifactDir: string): ArtifactManifest {
    const rootDir = resolve(artifactDir);
    const manifestPath = join(rootDir, 'manifest.json');
    if (!existsSync(manifestPath)) {
      throw new Error(`Artifact manifest not found: ${manifestPath}`);
    }
    const raw = ArtifactManifestSchema.parse(JSON.parse(readFileSync(manifestPath, 'utf8')));
    const manifest = raw.schemaVersion === 1 ? upgradeManifestV1(raw) : raw;
    return normalizeArtifactPaths(manifest, rootDir);
  }

  static loadBenchmarkReport(reportPath: string): BenchmarkReport {
    return BenchmarkReportSchema.parse(JSON.parse(readFileSync(resolve(reportPath), 'utf8')));
  }
}
