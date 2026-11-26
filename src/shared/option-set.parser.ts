export type OptionMap = Record<string, string | number | boolean>;

export function addSetOption(raw: Record<string, unknown>, value: string): void {
  const eq = value.indexOf('=');
  if (eq <= 0) {
    throw new Error(`Invalid --set value: ${value}`);
  }
  const key = value.slice(0, eq);
  const text = value.slice(eq + 1);
  const parsed =
    text === 'true'
      ? true
      : text === 'false'
        ? false
        : Number.isFinite(Number(text))
          ? Number(text)
          : text;
  raw.options = { ...((raw.options as OptionMap | undefined) ?? {}), [key]: parsed };
}
