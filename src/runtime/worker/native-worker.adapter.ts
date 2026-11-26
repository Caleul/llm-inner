import {
  WorkerDoneEvent,
  WorkerEvent,
  WorkerGenerateRequest,
  WorkerReadyEvent,
  WorkerTokenEvent,
} from '../dtos/worker-protocol.dto';
import { AsyncEventQueue } from './async-event.queue';
import { JsonlLineReader } from './jsonl-line.reader';

export type { WorkerGenerateRequest };

export class NativeWorkerAdapter {
  private proc: Bun.Subprocess<'pipe', 'pipe', 'inherit'> | null = null;
  private readyInfo: WorkerReadyEvent | null = null;
  private lastDone: WorkerDoneEvent | null = null;
  private activeQueue: AsyncEventQueue<WorkerEvent> | null = null;
  private queueTail: Promise<void> = Promise.resolve();

  async start(binaryPath: string, args: readonly string[]): Promise<WorkerReadyEvent> {
    const proc = Bun.spawn([binaryPath, '--serve-stdio', ...args], {
      stdin: 'pipe',
      stdout: 'pipe',
      stderr: 'inherit',
    });
    this.proc = proc;
    return new Promise<WorkerReadyEvent>((resolveReady, rejectReady) => {
      const fail = (err: unknown) => {
        if (!this.readyInfo) {
          rejectReady(err instanceof Error ? err : new Error(String(err)));
        }
      };
      void JsonlLineReader.consume<WorkerEvent>(proc.stdout, (event) => {
        if (event.type === 'ready') {
          this.readyInfo = event;
          resolveReady(event);
        } else {
          this.activeQueue?.push(event);
        }
      })
        .then(() => fail('Native engine worker exited before becoming ready'))
        .catch(fail);
    });
  }

  getStatus() {
    return { pid: this.proc?.pid ?? null, ready: this.readyInfo, lastDone: this.lastDone };
  }

  getReadyInfo(): WorkerReadyEvent | null {
    return this.readyInfo;
  }

  async *generate(
    request: WorkerGenerateRequest,
  ): AsyncGenerator<WorkerTokenEvent | WorkerDoneEvent> {
    const previous = this.queueTail;
    let release: () => void = () => undefined;
    this.queueTail = new Promise<void>((res) => {
      release = res;
    });
    await previous;
    try {
      if (!this.proc) {
        throw new Error('Native engine worker is not started');
      }
      const queue = new AsyncEventQueue<WorkerEvent>();
      this.activeQueue = queue;
      this.proc.stdin.write(`${JSON.stringify(request)}\n`);
      await this.proc.stdin.flush();
      while (true) {
        const next = await queue.next();
        if (next.type === 'error') {
          throw new Error(next.message);
        }
        if (next.type === 'token') {
          yield next;
        } else if (next.type === 'done') {
          this.lastDone = next;
          yield next;
          return;
        }
      }
    } finally {
      this.activeQueue = null;
      release();
    }
  }

  shutdown(): void {
    this.proc?.kill();
    this.proc = null;
  }
}
