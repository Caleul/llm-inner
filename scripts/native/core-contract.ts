/**
 * Portable-core contract test (F2-T06).
 *
 * Emits the split Metal artifact (sources only), compiles engine.c + the stub
 * backend with a plain C11 compiler (no Metal/Foundation/CUDA), runs the CLI,
 * and executes the deterministic sampler/prefix/generation contract driver.
 *
 * Usage: bun run scripts/native/core-contract.ts [--checkpoint=<dir>] [--keep]
 */
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { exit } from 'node:process';

interface Options {
  readonly checkpoint: string;
  readonly keep: boolean;
}

export function parseOptions(argv: readonly string[]): Options {
  const checkpoint = argv.find((a) => a.startsWith('--checkpoint='))?.split('=')[1];
  return {
    checkpoint: resolve(checkpoint ?? 'checkpoints/Qwen3.8-27B-original'),
    keep: argv.includes('--keep'),
  };
}

async function run(label: string, args: readonly string[], expect = 0): Promise<string> {
  const proc = Bun.spawn([...args], { stdout: 'pipe', stderr: 'pipe' });
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  const output = `${stdout}${stderr}`;
  process.stdout.write(`--- ${label} (exit ${code}) ---\n${output.trimEnd()}\n`);
  if (code !== expect) {
    throw new Error(`${label}: expected exit ${expect}, got ${code}`);
  }
  return output;
}

function assertPortableCore(srcDir: string): void {
  const header = readFileSync(join(srcDir, 'engine.h'), 'utf8');
  const core = readFileSync(join(srcDir, 'engine.c'), 'utf8');
  const forbidden = /#\s*(?:include|import)\s*[<"](?:Metal\/|Foundation\/|cuda|cublas)/;
  if (forbidden.test(header) || forbidden.test(core)) {
    throw new Error('portable core references Metal/Foundation/CUDA headers');
  }
  process.stdout.write('--- portable headers (no Metal/Foundation/CUDA) ---\nPASS\n');
}

async function main(): Promise<void> {
  const options = parseOptions(process.argv.slice(2));
  const work = mkdtempSync(join(tmpdir(), 'llm-inner-core-contract-'));
  try {
    const artifact = join(work, 'artifact');
    await run('emit split artifact', [
      'bun',
      'run',
      'app',
      'compiler',
      'compile',
      `--checkpoint=${options.checkpoint}`,
      `--out=${artifact}`,
      '--backend=metal',
      '--layout=split',
    ]);
    const src = join(artifact, 'src');
    if (!existsSync(join(src, 'engine.c')) || !existsSync(join(src, 'engine.h'))) {
      throw new Error(`missing generated sources in ${src}`);
    }
    assertPortableCore(src);
    const stub = resolve('test/native/stub_backend.c');
    const driver = resolve('test/native/stub_contract.c');
    const cliBin = join(work, 'engine-stub');
    const testBin = join(work, 'core-contract');
    await run('cc core+stub', [
      'cc',
      '-std=c11',
      '-O2',
      `-I${src}`,
      join(src, 'engine.c'),
      stub,
      '-lm',
      '-o',
      cliBin,
    ]);
    await run('cc contract driver', [
      'cc',
      '-std=c11',
      '-O2',
      '-DCOMPILE_DRAFT_LIB=1',
      `-I${src}`,
      join(src, 'engine.c'),
      stub,
      driver,
      '-lm',
      '-o',
      testBin,
    ]);
    await run('cli --help', [cliBin, '--help']);
    await run('cli base generation', [
      cliBin,
      '--prompt-ids=1,2,3,4',
      '--gen=4',
      '--temp=0',
      '--max-ctx=512',
      '--mode=base',
    ]);
    await run('cli mtp3 generation', [
      cliBin,
      '--prompt-ids=1,2,3,4',
      '--gen=4',
      '--temp=0',
      '--max-ctx=512',
      '--mode=mtp3',
    ]);
    const contract = await run('contract driver', [testBin]);
    if (!contract.includes('core-contract: 0 failure(s)')) {
      throw new Error('contract driver reported failures');
    }
    process.stdout.write('\ncore contract: OK\n');
  } finally {
    if (options.keep) {
      process.stdout.write(`kept: ${work}\n`);
    } else {
      rmSync(work, { recursive: true, force: true });
    }
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
