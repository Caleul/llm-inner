export function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) {
    return sign * fraction * 2 ** -24;
  }
  if (exponent === 31) {
    return fraction === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
  }
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export function floatToHalf(value: number): number {
  if (Number.isNaN(value)) {
    return 0x7e00;
  }
  const f32 = new Float32Array([value]);
  const bits = new Uint32Array(f32.buffer)[0] ?? 0;
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  let mantissa = bits & 0x7fffff;
  if (exponent === 0xff) {
    return sign | 0x7c00 | (mantissa === 0 ? 0 : 0x200);
  }
  let halfExponent = exponent - 127 + 15;
  if (halfExponent >= 31) {
    return sign | 0x7c00;
  }
  if (halfExponent <= 0) {
    if (halfExponent < -10) {
      return sign;
    }
    mantissa = (mantissa | 0x800000) >>> (1 - halfExponent);
    const round = mantissa & 0x1fff;
    const base = mantissa >>> 13;
    const rounded = base + (round > 0x1000 || (round === 0x1000 && (base & 1) === 1) ? 1 : 0);
    return sign | rounded;
  }
  const round = mantissa & 0x1fff;
  let base = (mantissa >>> 13) & 0x3ff;
  if (round > 0x1000 || (round === 0x1000 && (base & 1) === 1)) {
    base += 1;
    if (base === 0x400) {
      base = 0;
      halfExponent += 1;
      if (halfExponent >= 31) {
        return sign | 0x7c00;
      }
    }
  }
  return sign | (halfExponent << 10) | base;
}
