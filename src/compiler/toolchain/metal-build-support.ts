import { existsSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { ArtifactLayout } from '../ir/artifact-manifest.dto';

export interface MetalLayout {
  readonly layout: ArtifactLayout;
  readonly sources: readonly string[];
}

export interface CompileFlags {
  readonly defines?: readonly string[];
  readonly linkFlags?: readonly string[];
}

export function maxMtime(paths: readonly string[]): number {
  return paths.reduce((max, path) => Math.max(max, statSync(path).mtimeMs), 0);
}

export function needsBuild(sources: readonly string[], binPath: string, force: boolean): boolean {
  if (force || !existsSync(binPath)) {
    return true;
  }
  return maxMtime(sources) > statSync(binPath).mtimeMs;
}

export function detectMetalLayout(srcDir: string): MetalLayout {
  const single = join(srcDir, 'engine.m');
  if (existsSync(single)) {
    return { layout: 'single', sources: [single] };
  }
  const header = join(srcDir, 'engine.h');
  const core = join(srcDir, 'engine.c');
  const backend = join(srcDir, 'engine_metal.m');
  if (existsSync(header) && existsSync(core) && existsSync(backend)) {
    return { layout: 'split', sources: [header, core, backend] };
  }
  throw new Error(
    `Missing engine sources in ${srcDir}: expected engine.m (single) or engine.h + engine.c + engine_metal.m (split)`,
  );
}

export function manifestDraftLibrary(rootDir: string): boolean {
  const manifestPath = join(rootDir, 'manifest.json');
  if (!existsSync(manifestPath)) {
    return false;
  }
  try {
    const raw = JSON.parse(readFileSync(manifestPath, 'utf8')) as {
      paths?: { draftLibrary?: unknown };
    };
    return typeof raw.paths?.draftLibrary === 'string';
  } catch {
    return false;
  }
}
