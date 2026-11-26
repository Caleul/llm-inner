import { existsSync, mkdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import { BuiltArtifactResult, ToolchainContract } from './toolchain.contract';

function needsBuild(srcPath: string, binPath: string, force: boolean): boolean {
  if (force || !existsSync(binPath)) {
    return true;
  }
  return statSync(srcPath).mtimeMs > statSync(binPath).mtimeMs;
}

@Injectable()
export class NvccCudaAdapter extends ToolchainContract {
  readonly id = 'cuda';

  private async runCompiler(args: readonly string[], label: string): Promise<void> {
    const code = await Bun.spawn([...args], {
      stdio: ['inherit', 'inherit', 'inherit'],
    }).exited;
    if (code !== 0) {
      throw new Error(`CUDA native build failed for ${label} (exit ${code})`);
    }
  }

  private static engineArgs(src: string, out: string): string[] {
    const arch = process.env.CUDA_ARCH ?? 'sm_80';
    return [
      'nvcc',
      '-O3',
      '-std=c++17',
      `-arch=${arch}`,
      '--expt-relaxed-constexpr',
      src,
      '-lcublas',
      '-lm',
      '-o',
      out,
    ];
  }

  async buildArtifact(artifactDir: string, force: boolean): Promise<BuiltArtifactResult> {
    const rootDir = resolve(artifactDir);
    const srcDir = join(rootDir, 'src');
    const binDir = join(rootDir, 'bin');
    const engineSrc = join(srcDir, 'engine.cu');
    const repackSrc = join(srcDir, 'repack.c');
    const engineBin = join(binDir, 'engine');
    const repackBin = join(binDir, 'repack');

    if (!existsSync(engineSrc)) {
      throw new Error(`Missing amalgamated CUDA engine source (engine.cu) in ${srcDir}`);
    }
    mkdirSync(binDir, { recursive: true });
    if (needsBuild(engineSrc, engineBin, force)) {
      await this.runCompiler(NvccCudaAdapter.engineArgs(engineSrc, engineBin), 'cuda-engine');
    }
    const repackBinaries: string[] = [];
    if (existsSync(repackSrc)) {
      if (needsBuild(repackSrc, repackBin, force)) {
        await this.runCompiler(
          ['cc', '-O3', repackSrc, '-lpthread', '-lm', '-o', repackBin],
          'repack',
        );
      }
      repackBinaries.push(repackBin);
    }
    return {
      artifactDir: rootDir,
      engineBinary: engineBin,
      repackBinaries,
      testBinary: null,
    };
  }

  async executeBinary(binaryPath: string, args: readonly string[]): Promise<number> {
    return Bun.spawn([binaryPath, ...args], {
      stdio: ['inherit', 'inherit', 'inherit'],
    }).exited;
  }
}
