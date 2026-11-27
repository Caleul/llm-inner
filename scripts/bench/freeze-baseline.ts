/**
 * Freeze an artifact snapshot (files, sizes, hashes) and attach a baseline run.
 *
 * Usage:
 *   bun run scripts/bench/freeze-baseline.ts --run-dir=<dir> [--out=<dir>]
 *     [--artifact=artifacts/qwen3.8-27b] [--artifact=artifacts/qwen3.5-0.8b]
 *     [--no-hash] [--no-otool]
 */

import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { collectGitInfo, collectMachineInfo } from './system-info';

const ROOT = resolve(import.meta.dir, '../..');

interface FileRecord {
  artifact: string;
  path: string;
  bytes: number;
  sha256: string | null;
}

interface ArtifactSnapshot {
  path: string;
  files: FileRecord[];
  totals: { files: number; bytes: number };
  binaries: { path: string; otoolL: string }[];
}

interface FreezeOptions {
  runDir: string;
  out: string;
  artifacts: string[];
  hash: boolean;
  otool: boolean;
}

function parseOptions(argv: readonly string[]): FreezeOptions {
  const options: FreezeOptions = {
    runDir: '',
    out: '',
    artifacts: ['artifacts/qwen3.8-27b', 'artifacts/qwen3.5-0.8b'],
    hash: true,
    otool: true,
  };
  for (const arg of argv) {
    if (arg === '--help' || arg === '-h') {
      process.stdout.write('See the header of scripts/bench/freeze-baseline.ts for usage.\n');
      process.exit(0);
    }
    if (arg === '--no-hash') {
      options.hash = false;
      continue;
    }
    if (arg === '--no-otool') {
      options.otool = false;
      continue;
    }
    if (arg.startsWith('--run-dir=')) {
      options.runDir = arg.slice('--run-dir='.length);
      continue;
    }
    if (arg.startsWith('--out=')) {
      options.out = arg.slice('--out='.length);
      continue;
    }
    if (arg.startsWith('--artifact=')) {
      if (options.artifacts.length === 2) {
        options.artifacts = [];
      }
      options.artifacts.push(arg.slice('--artifact='.length));
      continue;
    }
    throw new Error(`Unknown option: ${arg}`);
  }
  if (!options.runDir) {
    throw new Error('--run-dir=<dir> is required');
  }
  if (!options.out) {
    options.out = options.runDir;
  }
  return options;
}

function walk(dir: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...walk(path));
    } else if (entry.isFile()) {
      files.push(path);
    }
  }
  return files.sort();
}

function hashFile(path: string): string | null {
  const result = Bun.spawnSync(['shasum', '-a', '256', path], {
    stdout: 'pipe',
    stderr: 'ignore',
  });
  if (result.exitCode !== 0) {
    return null;
  }
  return result.stdout.toString().trim().split(/\s+/)[0] ?? null;
}

function otoolL(path: string): string {
  const result = Bun.spawnSync(['otool', '-L', path], { stdout: 'pipe', stderr: 'ignore' });
  return result.exitCode === 0 ? result.stdout.toString().trim() : '';
}

function snapshotArtifact(artifact: string, options: FreezeOptions): ArtifactSnapshot {
  const root = resolve(ROOT, artifact);
  if (!existsSync(root)) {
    throw new Error(`Artifact not found: ${artifact}`);
  }
  const files = walk(root).map((path): FileRecord => {
    const rel = relative(root, path);
    return {
      artifact,
      path: rel,
      bytes: statSync(path).size,
      sha256: options.hash ? hashFile(path) : null,
    };
  });
  const binaries = files
    .filter((file) => /(^|\/)bin\//.test(file.path) || file.path.endsWith('.dylib'))
    .map((file) => ({
      path: file.path,
      otoolL: options.otool ? otoolL(join(root, file.path)) : '',
    }));
  return {
    path: artifact,
    files,
    totals: {
      files: files.length,
      bytes: files.reduce((sum, file) => sum + file.bytes, 0),
    },
    binaries,
  };
}

function median(values: readonly number[]): number | null {
  const clean = values.filter((value) => Number.isFinite(value));
  if (clean.length === 0) {
    return null;
  }
  const sorted = [...clean].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[middle] ?? null;
  }
  return ((sorted[middle - 1] ?? 0) + (sorted[middle] ?? 0)) / 2;
}

interface BaselineRun {
  profile?: { rows: { B: number; tokSec: number }[] };
  holdout?: {
    mode: string;
    promptIndex: number;
    summaryTokSec: { median: number };
  }[];
  prefill?: {
    kind: string;
    promptTokens: number;
    prefillB: number;
    summary: { median: number };
  }[];
}

function readmeComparison(run: BaselineRun): Record<string, unknown> {
  const cells = (mode: string): number[] =>
    (run.holdout ?? [])
      .filter((cell) => cell.mode === mode)
      .map((cell) => cell.summaryTokSec.median)
      .filter((value) => Number.isFinite(value));
  const prefill = (tokens: number, prefillB: number): number | null => {
    const cell = (run.prefill ?? []).find(
      (item) =>
        item.kind === 'synthetic' && item.promptTokens === tokens && item.prefillB === prefillB,
    );
    return cell?.summary.median ?? null;
  };
  const base = median(cells('base'));
  const adaptive = median(cells('adaptive'));
  const draft = median(cells('draft'));
  const prefill64Cell = prefill(64, 256);
  const prefill1024 = prefill(1024, 256);
  const profile64 = run.profile?.rows.find((row) => row.B === 64)?.tokSec ?? null;
  const prefill64 = profile64 ?? (prefill64Cell ? (64 * 1000) / prefill64Cell : null);
  const compare = (
    label: string,
    measured: number | null,
    reference: number,
    unit: 'tok/s' | 'ms',
  ): Record<string, unknown> => {
    if (measured === null) {
      return { label, measured: null, reference, unit, deltaPct: null, within5Pct: null };
    }
    const deltaPct = ((measured - reference) / reference) * 100;
    return { label, measured, reference, unit, deltaPct, within5Pct: Math.abs(deltaPct) <= 5 };
  };
  return {
    base: compare('decode base tok/s', base, 16.21, 'tok/s'),
    adaptive: compare('decode adaptive tok/s', adaptive, 32.86, 'tok/s'),
    draft: compare('decode draft tok/s', draft, 28.59, 'tok/s'),
    prefill64: compare('prefill 64 tok (profile B=64) tok/s', prefill64, 142.6, 'tok/s'),
    prefill1024: compare(
      'prefill 1024 tok cold @B=256 tok/s',
      prefill1024 ? (1024 * 1000) / prefill1024 : null,
      119.7,
      'tok/s',
    ),
  };
}

function main(): void {
  const options = parseOptions(process.argv.slice(2));
  const runDir = resolve(ROOT, options.runDir);
  const outDir = resolve(ROOT, options.out);
  const runJsonPath = join(runDir, 'run.json');
  if (!existsSync(runJsonPath)) {
    throw new Error(`Missing ${runJsonPath}; run scripts/bench/run-baseline.ts first`);
  }
  const run = JSON.parse(readFileSync(runJsonPath, 'utf8')) as BaselineRun &
    Record<string, unknown>;
  const git = collectGitInfo(ROOT);
  const machine = collectMachineInfo();
  const snapshots = options.artifacts.map((artifact) => snapshotArtifact(artifact, options));

  mkdirSync(outDir, { recursive: true });
  for (const name of ['run.json', 'run.md']) {
    const source = join(runDir, name);
    const target = join(outDir, name);
    if (source !== target && existsSync(source)) {
      cpSync(source, target);
    }
  }

  const allFiles = snapshots.flatMap((snapshot) => snapshot.files);
  const tsv = [
    'artifact\tpath\tbytes\tsha256',
    ...allFiles.map(
      (file) => `${file.artifact}\t${file.path}\t${file.bytes}\t${file.sha256 ?? ''}`,
    ),
  ];
  writeFileSync(join(outDir, 'files.tsv'), `${tsv.join('\n')}\n`);
  const sums = allFiles
    .filter((file) => file.sha256)
    .map((file) => `${file.sha256}  ${file.artifact}/${file.path}`)
    .join('\n');
  writeFileSync(join(outDir, 'SHA256SUMS'), `${sums}\n`);

  const snapshot = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    git,
    machine,
    run: {
      path: 'run.json',
      config: (run as Record<string, unknown>).options ?? null,
      summary: (run as Record<string, unknown>).summary ?? null,
    },
    artifacts: snapshots,
    totals: {
      artifacts: snapshots.length,
      files: allFiles.length,
      bytes: allFiles.reduce((sum, file) => sum + file.bytes, 0),
    },
    readmeComparison: readmeComparison(run),
  };
  writeFileSync(join(outDir, 'snapshot.json'), `${JSON.stringify(snapshot, null, 2)}\n`);

  const lines = [
    '# Frozen baseline',
    '',
    `**Commit:** \`${git.commitShort}\`${git.dirty ? ' (dirty)' : ''}`,
    `**Run:** \`run.json\` / \`run.md\``,
    '',
    '| Artifact | Files | Bytes | SHA256SUMS |',
    '| --- | ---: | ---: | --- |',
    ...snapshots.map(
      (item) => `| ${item.path} | ${item.totals.files} | ${item.totals.bytes} | \`SHA256SUMS\` |`,
    ),
    '',
    '## README comparison',
    '',
    '| Metric | Measured | README | Delta % | Within 5% |',
    '| --- | ---: | ---: | ---: | --- |',
    ...Object.values(snapshot.readmeComparison as Record<string, Record<string, unknown>>).map(
      (item) => {
        const measured = typeof item.measured === 'number' ? item.measured.toFixed(2) : '—';
        const delta = typeof item.deltaPct === 'number' ? item.deltaPct.toFixed(1) : '—';
        const within = item.within5Pct === null ? '—' : item.within5Pct ? 'yes' : 'no';
        return `| ${item.label} | ${measured} | ${item.reference} | ${delta} | ${within} |`;
      },
    ),
    '',
    '`files.tsv` lists every file with size; `SHA256SUMS` hashes every file. `otool -L` output is in `snapshot.json`.',
    '',
  ];
  writeFileSync(join(outDir, 'BASELINE.md'), lines.join('\n'));
  process.stdout.write(`baseline frozen in ${outDir}\n`);
  for (const item of snapshots) {
    process.stdout.write(
      `  ${item.path}: ${item.totals.files} files, ${(item.totals.bytes / 1e9).toFixed(2)} GB\n`,
    );
  }
}

try {
  main();
} catch (error) {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
}
