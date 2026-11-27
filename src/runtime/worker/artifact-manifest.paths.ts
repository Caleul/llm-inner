import { existsSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';
import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';

function resolvePath(rootDir: string, path: string): string {
  if (isAbsolute(path)) {
    return path;
  }
  const fromRoot = resolve(rootDir, path);
  if (existsSync(fromRoot)) {
    return fromRoot;
  }
  const fromCwd = resolve(path);
  if (existsSync(fromCwd)) {
    return fromCwd;
  }
  return fromRoot;
}

export function normalizeArtifactPaths(
  manifest: ArtifactManifest,
  rootDir: string,
): ArtifactManifest {
  const p = manifest.paths;
  const weightsDir = resolvePath(rootDir, p.weightsDir);
  const weightsBundle = p.weightsBundle ? resolvePath(rootDir, p.weightsBundle) : undefined;
  /* Compatibility: pre-F1 qwen3.5-0.8b pointed weightsDir at a missing "weights"
   * directory while the standalone model.weights lived at the artifact root. */
  const fallbackBundle =
    !weightsBundle && !existsSync(weightsDir) && existsSync(join(rootDir, 'model.weights'))
      ? join(rootDir, 'model.weights')
      : undefined;
  const paths = {
    ...p,
    srcDir: resolvePath(rootDir, p.srcDir),
    binDir: resolvePath(rootDir, p.binDir),
    weightsDir: fallbackBundle ?? weightsDir,
    engineBinary: resolvePath(rootDir, p.engineBinary),
    ...(p.shadersDir ? { shadersDir: resolvePath(rootDir, p.shadersDir) } : {}),
    ...(weightsBundle
      ? { weightsBundle }
      : fallbackBundle
        ? { weightsBundle: fallbackBundle }
        : {}),
    ...(p.engineSource ? { engineSource: resolvePath(rootDir, p.engineSource) } : {}),
    ...(p.engineHeader ? { engineHeader: resolvePath(rootDir, p.engineHeader) } : {}),
    ...(p.backendSource ? { backendSource: resolvePath(rootDir, p.backendSource) } : {}),
    ...(p.engineSources
      ? { engineSources: p.engineSources.map((source) => resolvePath(rootDir, source)) }
      : {}),
    ...(p.draftLibrary ? { draftLibrary: resolvePath(rootDir, p.draftLibrary) } : {}),
    ...(p.repackSource ? { repackSource: resolvePath(rootDir, p.repackSource) } : {}),
    ...(p.repackBinary ? { repackBinary: resolvePath(rootDir, p.repackBinary) } : {}),
  };
  const tokenizer = {
    ...manifest.tokenizer,
    path: resolvePath(rootDir, manifest.tokenizer.path),
    ...(manifest.tokenizer.fallbackPath
      ? { fallbackPath: resolvePath(rootDir, manifest.tokenizer.fallbackPath) }
      : {}),
    ...(manifest.tokenizer.specPath
      ? { specPath: resolvePath(rootDir, manifest.tokenizer.specPath) }
      : {}),
  };
  const chat = {
    ...manifest.chat,
    ...(manifest.chat.templatePath
      ? { templatePath: resolvePath(rootDir, manifest.chat.templatePath) }
      : {}),
    ...(manifest.chat.sourcePath
      ? { sourcePath: resolvePath(rootDir, manifest.chat.sourcePath) }
      : {}),
  };
  const certification = manifest.certification
    ? {
        ...manifest.certification,
        ...(manifest.certification.reportPath
          ? { reportPath: resolvePath(rootDir, manifest.certification.reportPath) }
          : {}),
      }
    : undefined;
  return { ...manifest, paths, tokenizer, chat, ...(certification ? { certification } : {}) };
}
