export class JsonlLineReader {
  static async consume<T>(
    stream: ReadableStream<Uint8Array>,
    onMessage: (message: T) => void,
  ): Promise<void> {
    const reader = stream.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      let newlineIndex = buffer.indexOf('\n');
      while (newlineIndex >= 0) {
        const line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);
        if (line.length > 0) {
          onMessage(JSON.parse(line) as T);
        }
        newlineIndex = buffer.indexOf('\n');
      }
    }
  }
}
