export function toProfileSlug(name: string): string {
  return name
    .toLowerCase()
    .replace(/-original$/, '')
    .replace(/[^a-z0-9._-]+/g, '-')
    .replace(/^-+|-+$/g, '');
}
