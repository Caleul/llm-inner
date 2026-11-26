import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export class ChatUiAsset {
  private static cachedHtml: string | null = null;

  static html(): string {
    if (ChatUiAsset.cachedHtml === null) {
      const dir = dirname(fileURLToPath(import.meta.url));
      ChatUiAsset.cachedHtml = readFileSync(join(dir, 'chat.html'), 'utf-8');
    }
    return ChatUiAsset.cachedHtml;
  }

  static response(): Response {
    return new Response(ChatUiAsset.html(), {
      status: 200,
      headers: { 'Content-Type': 'text/html; charset=utf-8' },
    });
  }
}
