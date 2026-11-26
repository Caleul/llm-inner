export class AsyncEventQueue<T> {
  private readonly items: T[] = [];
  private waiter: ((value: T) => void) | null = null;

  push(item: T): void {
    if (this.waiter) {
      const resolve = this.waiter;
      this.waiter = null;
      resolve(item);
      return;
    }
    this.items.push(item);
  }

  next(): Promise<T> {
    const first = this.items.shift();
    if (first !== undefined) {
      return Promise.resolve(first);
    }
    return new Promise<T>((resolve) => {
      this.waiter = resolve;
    });
  }
}
