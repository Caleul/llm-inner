import { BackendEmitter } from './backend-emitter.contract';
import { CudaBackendEmitter } from './cuda.emitter';
import { MetalBackendEmitter } from './metal.emitter';

export class BackendEmitterRegistry {
  private readonly emitters = new Map<string, BackendEmitter>();

  register(emitter: BackendEmitter): this {
    this.emitters.set(emitter.id, emitter);
    return this;
  }

  resolve(id: string): BackendEmitter {
    const emitter = this.emitters.get(id);
    if (!emitter) {
      throw new Error(
        `No BackendEmitter registered for "${id}" (available: ${this.listIds().join(', ') || 'none'})`,
      );
    }
    return emitter;
  }

  listIds(): string[] {
    return [...this.emitters.keys()];
  }

  static withDefaults(): BackendEmitterRegistry {
    return new BackendEmitterRegistry()
      .register(new MetalBackendEmitter())
      .register(new CudaBackendEmitter());
  }
}

let defaultRegistry: BackendEmitterRegistry | null = null;

export function defaultBackendEmitters(): BackendEmitterRegistry {
  defaultRegistry ??= BackendEmitterRegistry.withDefaults();
  return defaultRegistry;
}
