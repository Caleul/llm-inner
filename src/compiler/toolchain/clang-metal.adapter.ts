import { existsSync, mkdirSync, rmSync, statSync } from 'node:fs';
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
export class ClangMetalAdapter extends ToolchainContract {
  readonly id = 'metal';

  private async runCompiler(args: readonly string[], label: string): Promise<void> {
    const code = await Bun.spawn([...args], {
      stdio: ['inherit', 'inherit', 'inherit'],
    }).exited;
    if (code !== 0) {
      throw new Error(`Native build failed for ${label} (clang exit ${code})`);
    }
  }

  private static engineArgs(src: string, out: string, extra: readonly string[] = []): string[] {
    const frameworks = ['-framework', 'Metal', '-framework', 'Foundation', '-lm'];
    return ['clang', '-O3', '-mcpu=native', ...extra, src, '-fobjc-arc', ...frameworks, '-o', out];
  }

  async buildArtifact(artifactDir: string, force: boolean): Promise<BuiltArtifactResult> {
    const rootDir = resolve(artifactDir);
    const srcDir = join(rootDir, 'src');
    const binDir = join(rootDir, 'bin');
    const engineSrc = join(srcDir, 'engine.m');
    const repackSrc = join(srcDir, 'repack.c');
    const engineBin = join(binDir, 'engine');
    const draftLib = join(binDir, 'libllm_draft.dylib');
    const repackBin = join(binDir, 'repack');
    const testsSrc = join(srcDir, 'engine_tests.m');
    const testsBin = join(binDir, 'engine-tests');

    if (!existsSync(engineSrc) || !existsSync(repackSrc)) {
      throw new Error(`Missing amalgamated sources (engine.m / repack.c) in ${srcDir}`);
    }
    mkdirSync(binDir, { recursive: true });
    rmSync(join(binDir, 'superblock512-repack'), { force: true });
    rmSync(join(binDir, 'lmhead-exact-i8-repack'), { force: true });

    if (needsBuild(engineSrc, engineBin, force)) {
      await this.runCompiler(ClangMetalAdapter.engineArgs(engineSrc, engineBin), 'engine');
    }
    if (needsBuild(engineSrc, draftLib, force)) {
      await this.runCompiler(
        ClangMetalAdapter.engineArgs(engineSrc, draftLib, [
          '-DCOMPILE_DRAFT_LIB=1',
          '-dynamiclib',
          '-fvisibility=hidden',
        ]),
        'libllm_draft.dylib',
      );
    }
    const hasTests = existsSync(testsSrc);
    if (
      hasTests &&
      (needsBuild(testsSrc, testsBin, force) || needsBuild(engineSrc, testsBin, false))
    ) {
      await this.runCompiler(
        ClangMetalAdapter.engineArgs(testsSrc, testsBin, [`-I${srcDir}`]),
        'engine-tests',
      );
    }
    if (needsBuild(repackSrc, repackBin, force)) {
      await this.runCompiler(
        ['clang', '-O3', '-mcpu=native', repackSrc, '-lm', '-o', repackBin],
        'repack',
      );
    }
    return {
      artifactDir: rootDir,
      engineBinary: engineBin,
      repackBinaries: [repackBin],
      testBinary: hasTests ? testsBin : null,
    };
  }

  async executeBinary(binaryPath: string, args: readonly string[]): Promise<number> {
    return Bun.spawn([binaryPath, ...args], {
      stdio: ['inherit', 'inherit', 'inherit'],
    }).exited;
  }
}
