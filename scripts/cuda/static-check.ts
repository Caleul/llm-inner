/**
 * F7-T04 CUDA parity static check (no GPU/nvcc on this machine).
 *
 * Emits the CUDA source for base/collapse/megablock/wide-tree, parses it with
 * clang using syntax-only stubs, and asserts the BackendOps contract.
 */
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { exit } from 'node:process';

const ROOT = resolve(import.meta.dir, '../..');
const OUT = join(ROOT, '.agents/evidences-2/quality/f7-t04-cuda');
const STUBS = join(ROOT, 'test/native/cuda-stubs');

interface Variant {
  readonly name: string;
  readonly args: readonly string[];
}

const VARIANTS: Variant[] = [
  { name: 'base', args: [] },
  { name: 'collapse', args: ['--collapse'] },
  { name: 'megablock', args: ['--megablock'] },
  { name: 'wide-b16', args: ['--wide-tree', '--max-verify-b=16'] },
];

function run(args: string[]): { code: number; stdout: string; stderr: string } {
  const proc = Bun.spawnSync(args, { cwd: ROOT, stdio: ['inherit', 'pipe', 'pipe'] });
  return {
    code: proc.exitCode ?? 1,
    stdout: proc.stdout.toString(),
    stderr: proc.stderr.toString(),
  };
}

function emit(checkpoint: string, outDir: string, extra: readonly string[]): void {
  const result = run([
    'bun',
    'run',
    'app',
    'compiler',
    'compile',
    `--checkpoint=${checkpoint}`,
    '--backend=cuda',
    '--layout=split',
    `--out=${outDir}`,
    ...extra,
  ]);
  if (result.code !== 0) {
    throw new Error(`emit ${extra.join(' ') || 'base'} failed: ${result.stderr}`);
  }
}

function syntaxCheck(srcDir: string): { ok: boolean; output: string } {
  const result = run([
    'clang++',
    '-x',
    'cuda',
    '--cuda-host-only',
    '-nocudainc',
    '-nocudalib',
    '-std=c++17',
    `-I${STUBS}`,
    `-I${srcDir}`,
    '-fsyntax-only',
    join(srcDir, 'engine_cuda.cu'),
  ]);
  return { ok: result.code === 0, output: (result.stdout + result.stderr).trim() };
}

function contract(src: string): Record<string, boolean> {
  return {
    prefill: src.includes('.prefill = cuda_be_prefill'),
    forwardTree: src.includes('.forward_tree = cuda_be_forward'),
    linearOnly: src.includes('only supports linear verify chains'),
    mtpNotSupported: src.includes('does not support MTP draft'),
    treeNotSupported: src.includes('does not support MTP/tree verify'),
    tokenizerNotSupported: src.includes('.tokenize = NULL'),
    prefixNotSupported: src.includes('.save_prefix = NULL'),
    serveNotSupported: src.includes('.serve_stdio = NULL'),
    flags:
      src.includes('.supports_mtp = 0') &&
      src.includes('.supports_tokenizer = 0') &&
      src.includes('.supports_prefix_cache = 0') &&
      src.includes('.supports_serve = 0') &&
      src.includes('.supports_sampling = 0'),
  };
}

async function main(): Promise<void> {
  const checkpoint = resolve('checkpoints/Qwen3.5-0.8B');
  const work = mkdtempSync(join(tmpdir(), 'llm-inner-cuda-static-'));
  const results: Record<string, unknown>[] = [];
  try {
    for (const variant of VARIANTS) {
      const outDir = join(work, variant.name);
      emit(checkpoint, outDir, variant.args);
      const srcDir = join(outDir, 'src');
      const src = readFileSync(join(srcDir, 'engine_cuda.cu'), 'utf8');
      const check = syntaxCheck(srcDir);
      results.push({ variant: variant.name, syntax: check, contract: contract(src) });
      if (!check.ok) {
        process.stderr.write(`${variant.name}: ${check.output}\n`);
      }
    }
    mkdirSync(OUT, { recursive: true });
    const report = {
      schemaVersion: 1,
      generatedAt: new Date().toISOString(),
      method: 'clang++ -x cuda --cuda-host-only -nocudainc -nocudalib (stubs)',
      variants: results,
    };
    writeFileSync(join(OUT, 'static-check.json'), `${JSON.stringify(report, null, 2)}\n`);
    const rows = results.map((r) => {
      const c = r.contract as Record<string, boolean>;
      const s = r.syntax as { ok: boolean };
      return `| ${r.variant} | ${s.ok ? 'PASS' : 'FAIL'} | ${Object.values(c).every(Boolean) ? 'PASS' : 'FAIL'} |`;
    });
    writeFileSync(
      join(OUT, 'README.md'),
      '# F7-T04 CUDA static parity\n\n' +
        'No GPU/nvcc on this machine: this is a syntax + contract check only.\n\n' +
        '| variant | clang syntax | BackendOps contract |\n| --- | --- | --- |\n' +
        `${rows.join('\n')}\n\nReal run: Linux + NVIDIA, \`--backend=cuda --build\`.\n`,
    );
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    if (!results.every((r) => (r.syntax as { ok: boolean }).ok)) {
      process.exit(1);
    }
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
