import { Injectable } from '@nestjs/common';
import { BackendContract } from '../ir/backend.contract';
import { CudaBackend } from './cuda.backend';
import { MetalBackend } from './metal.backend';

@Injectable()
export class BackendRegistry {
  private readonly backends: readonly BackendContract[];

  constructor(
    private readonly metal: MetalBackend,
    private readonly cuda: CudaBackend,
  ) {
    this.backends = [this.metal, this.cuda];
  }

  listIds(): string[] {
    return this.backends.map((backend) => backend.descriptor.id);
  }

  defaultBackendId(): string {
    return process.platform === 'darwin' ? 'metal' : 'cuda';
  }

  resolve(backendId?: string): BackendContract {
    const id = backendId ?? this.defaultBackendId();
    const match = this.backends.find((backend) => backend.descriptor.id === id);
    if (!match) {
      throw new Error(
        `Backend "${id}" is not registered. Available backends: ${this.listIds().join(', ')}`,
      );
    }
    return match;
  }
}
