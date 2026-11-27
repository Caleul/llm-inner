export function readOption(argv: readonly string[], name: string): string | undefined {
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i] ?? '';
    if (token.startsWith(`--${name}=`)) {
      return token.slice(name.length + 3);
    }
    if (token === `--${name}`) {
      return argv[i + 1];
    }
  }
  return undefined;
}

export function parseBits(value: string): 2 | 3 | 4 | 5 | 6 {
  const bits = Number(value);
  if (bits !== 2 && bits !== 3 && bits !== 4 && bits !== 5 && bits !== 6) {
    throw new Error(`bits must be 2, 3, 4, 5 or 6 (got ${value})`);
  }
  return bits;
}
