export class BpeMerger {
  private readonly mergeRanks: ReadonlyMap<string, number>;
  private readonly cache = new Map<string, string[]>();

  constructor(merges: readonly (string | readonly [string, string])[]) {
    const ranks = new Map<string, number>();
    for (let rank = 0; rank < merges.length; rank += 1) {
      const merge = merges[rank];
      if (!merge) {
        continue;
      }
      const key = typeof merge === 'string' ? merge : `${merge[0]} ${merge[1]}`;
      ranks.set(key, rank);
    }
    this.mergeRanks = ranks;
  }

  split(token: string): string[] {
    const cached = this.cache.get(token);
    if (cached) {
      return cached;
    }
    let word = Array.from(token);
    while (word.length > 1) {
      let bestRank = Number.POSITIVE_INFINITY;
      let bestPair = '';
      for (let i = 0; i < word.length - 1; i += 1) {
        const pair = `${word[i]} ${word[i + 1]}`;
        const rank = this.mergeRanks.get(pair);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = pair;
        }
      }
      if (!Number.isFinite(bestRank)) {
        break;
      }
      const [first, second] = bestPair.split(' ');
      const merged: string[] = [];
      for (let i = 0; i < word.length; i += 1) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          merged.push(`${first}${second}`);
          i += 1;
        } else {
          merged.push(word[i] ?? '');
        }
      }
      word = merged;
    }
    if (this.cache.size < 65536) {
      this.cache.set(token, word);
    }
    return word;
  }
}
