import { existsSync } from 'node:fs';
import { isAbsolute, resolve } from 'node:path';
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
  const paths = {
    ...p,
    srcDir: resolvePath(rootDir, p.srcDir),
    binDir: resolvePath(rootDir, p.binDir),
    weightsDir: resolvePath(rootDir, p.weightsDir),
    engineBinary: resolvePath(rootDir, p.engineBinary),
    ...(p.shadersDir ? { shadersDir: resolvePath(rootDir, p.shadersDir) } : {}),
    ...(p.weightsBundle ? { weightsBundle: resolvePath(rootDir, p.weightsBundle) } : {}),
    ...(p.engineSource ? { engineSource: resolvePath(rootDir, p.engineSource) } : {}),
    ...(p.repackSource ? { repackSource: resolvePath(rootDir, p.repackSource) } : {}),
    ...(p.repackBinary ? { repackBinary: resolvePath(rootDir, p.repackBinary) } : {}),
  };
  const tokenizer = {
    ...manifest.tokenizer,
    path: resolvePath(rootDir, manifest.tokenizer.path),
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
