import { Injectable } from '@nestjs/common';
import { ClangMetalAdapter } from './clang-metal.adapter';
import { NvccCudaAdapter } from './nvcc-cuda.adapter';
import { ToolchainContract } from './toolchain.contract';

@Injectable()
export class ToolchainRegistry {
  private readonly toolchains: readonly ToolchainContract[];

  constructor(
    private readonly metal: ClangMetalAdapter,
    private readonly cuda: NvccCudaAdapter,
  ) {
    this.toolchains = [this.metal, this.cuda];
  }

  resolve(backendId: string): ToolchainContract {
    const match = this.toolchains.find((tc) => tc.id === backendId);
    if (!match) {
      throw new Error(`No toolchain registered for backend "${backendId}"`);
    }
    return match;
  }
}
