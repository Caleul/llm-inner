import { mkdirSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import { detectMetalLayout, manifestDraftLibrary, needsBuild } from './metal-build-support';
import { compileMetal } from './metal-compiler';
import { BuildArtifactOptions, BuiltArtifactResult, ToolchainContract } from './toolchain.contract';

@Injectable()
export class ClangMetalAdapter extends ToolchainContract {
  readonly id = 'metal';

  async buildArtifact(
    artifactDir: string,
    force: boolean,
    options?: BuildArtifactOptions,
  ): Promise<BuiltArtifactResult> {
    const rootDir = resolve(artifactDir);
    const srcDir = join(rootDir, 'src');
    const binDir = join(rootDir, 'bin');
    const layout = detectMetalLayout(srcDir);
    const engineBin = join(binDir, 'engine');
    const draftLib = join(binDir, 'libllm_draft.dylib');
    const draftEnabled = options?.draftLibrary ?? manifestDraftLibrary(rootDir);
    mkdirSync(binDir, { recursive: true });
    for (const stale of [
      'engine-tests',
      'repack',
      'engine.compat',
      'superblock512-repack',
      'lmhead-exact-i8-repack',
    ]) {
      rmSync(join(binDir, stale), { force: true });
    }
    if (needsBuild(layout.sources, engineBin, force)) {
      await compileMetal(layout, engineBin, {}, 'engine');
    }
    if (draftEnabled) {
      if (needsBuild(layout.sources, draftLib, force)) {
        await compileMetal(
          layout,
          draftLib,
          {
            defines: ['-DCOMPILE_DRAFT_LIB=1'],
            linkFlags: [
              '-dynamiclib',
              '-fvisibility=hidden',
              '-install_name',
              '@rpath/libllm_draft.dylib',
            ],
          },
          'libllm_draft.dylib',
        );
      }
    } else {
      rmSync(draftLib, { force: true });
    }
    return {
      artifactDir: rootDir,
      engineBinary: engineBin,
      layout: layout.layout,
      engineSources: layout.sources,
      ...(draftEnabled ? { draftLibrary: draftLib } : {}),
      repackBinaries: [],
      testBinary: null,
    };
  }

  async executeBinary(binaryPath: string, args: readonly string[]): Promise<number> {
    return Bun.spawn([binaryPath, ...args], {
      stdio: ['inherit', 'inherit', 'inherit'],
    }).exited;
  }
}
