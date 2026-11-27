import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import {
  ccCoreArgs,
  detectCudaLayout,
  needsBuild,
  nvccArgs,
  nvccBackendArgs,
  nvccLinkArgs,
} from './cuda-build-support';
import { BuildArtifactOptions, BuiltArtifactResult, ToolchainContract } from './toolchain.contract';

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

  async buildArtifact(
    artifactDir: string,
    force: boolean,
    options?: BuildArtifactOptions,
  ): Promise<BuiltArtifactResult> {
    const rootDir = resolve(artifactDir);
    const srcDir = join(rootDir, 'src');
    const binDir = join(rootDir, 'bin');
    const layout = detectCudaLayout(srcDir);
    if (options?.draftLibrary) {
      throw new Error('Draft library is only supported by the metal backend');
    }
    const engineBin = join(binDir, 'engine');
    mkdirSync(binDir, { recursive: true });
    if (needsBuild(layout.sources, engineBin, force)) {
      if (layout.layout === 'single') {
        await this.runCompiler(nvccArgs([layout.sources[0] ?? ''], engineBin), 'cuda-engine');
      } else {
        const backend = layout.sources[layout.sources.length - 1] ?? '';
        if (!layout.core) {
          throw new Error('CUDA split build requires src/engine.c');
        }
        const objDir = mkdtempSync(join(tmpdir(), 'llm-inner-cuda-'));
        try {
          const coreObj = join(objDir, 'engine.o');
          const backendObj = join(objDir, 'engine_cuda.o');
          await this.runCompiler(ccCoreArgs(layout.core, coreObj, srcDir), 'cuda-core');
          await this.runCompiler(nvccBackendArgs(backend, backendObj, srcDir), 'cuda-backend');
          await this.runCompiler(nvccLinkArgs([coreObj, backendObj], engineBin), 'cuda-link');
        } finally {
          rmSync(objDir, { recursive: true, force: true });
        }
      }
    }
    return {
      artifactDir: rootDir,
      engineBinary: engineBin,
      layout: layout.layout,
      engineSources: layout.sources,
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
