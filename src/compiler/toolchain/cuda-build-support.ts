import { existsSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { ArtifactLayout } from '../ir/artifact-manifest.dto';

export interface CudaLayout {
  readonly layout: ArtifactLayout;
  readonly sources: readonly string[];
  readonly core?: string;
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

export function detectCudaLayout(srcDir: string): CudaLayout {
  const single = join(srcDir, 'engine.cu');
  if (existsSync(single)) {
    return { layout: 'single', sources: [single] };
  }
  const header = join(srcDir, 'engine.h');
  const backend = join(srcDir, 'engine_cuda.cu');
  const core = join(srcDir, 'engine.c');
  if (existsSync(header) && existsSync(backend)) {
    return {
      layout: 'split',
      sources: existsSync(core) ? [header, core, backend] : [header, backend],
      ...(existsSync(core) ? { core } : {}),
    };
  }
  throw new Error(
    `Missing CUDA engine sources in ${srcDir}: expected engine.cu (single) or engine.h + engine_cuda.cu (split)`,
  );
}

export function nvccArgs(inputs: readonly string[], out: string): string[] {
  const arch = process.env.CUDA_ARCH ?? 'sm_80';
  return [
    'nvcc',
    '-O3',
    `-arch=${arch}`,
    '--expt-relaxed-constexpr',
    ...inputs,
    '-lcublas',
    '-lm',
    '-o',
    out,
  ];
}

/* The portable core is compiled as C11 by the host compiler, then linked with
 * nvcc so the CUDA runtime is resolved by the device TU only. */
export function ccCoreArgs(core: string, out: string, includeDir: string): string[] {
  return ['cc', '-O3', '-std=c11', `-I${includeDir}`, '-c', core, '-o', out];
}

export function nvccBackendArgs(backend: string, out: string, includeDir: string): string[] {
  const arch = process.env.CUDA_ARCH ?? 'sm_80';
  return [
    'nvcc',
    '-O3',
    '-std=c++17',
    `-arch=${arch}`,
    '--expt-relaxed-constexpr',
    `-I${includeDir}`,
    '-c',
    backend,
    '-o',
    out,
  ];
}

export function nvccLinkArgs(objects: readonly string[], out: string): string[] {
  return ['nvcc', '-O3', ...objects, '-lcublas', '-lm', '-o', out];
}
