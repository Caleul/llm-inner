export function countDiff(a: Buffer, b: Buffer): number {
  let diff = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i += 1) {
    if (a[i] !== b[i]) {
      diff += 1;
    }
  }
  return diff + Math.abs(a.length - b.length);
}
