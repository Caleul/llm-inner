/**
 * F4 — reproducible sb512 prefill GEMM microbenchmark.
 *
 * Concatenates the real shader parts (common math + sb512 core + F4 experiments),
 * compiles scripts/metal/prefill_bench.m against Metal/Foundation, and runs the
 * requested kernels over synthetic superblock weights (default 5120x5120, nSB=10).
 * Emits JSON + Markdown with medians, min/max and spread.
 *
 * Usage:
 *   bun run scripts/metal/prefill-bench.ts [options]
 *
 * Options:
 *   --B=64,256             batch sizes (default 64,256)
 *   --kernels=a,b          kernel list (default: baseline + all experiments)
 *   --threads=a=512,b=128  thread count per kernel (default 128 baseline, 512 exp)
 *   --runs=1               whole-binary repetitions
 *   --iters=15 --reps=5    command buffers / dispatches per sample
 *   --rows=5120 --cols=5120 --nSB=10
 *   --out=<dir>            default .agents/evidences-2/bench/f4/gemm
 *   --skip-build           reuse a previously built driver in the temp dir
 */

import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { exit } from 'node:process';

interface KernelResult {
  readonly name: string;
  readonly threads: number;
  readonly tile: number;
  readonly gpuMs: number;
  readonly gpuMin: number;
  readonly gpuMax: number;
  readonly wallMs: number;
  readonly wallMin: number;
  readonly wallMax: number;
  readonly spread: number;
  readonly tflops: number;
  readonly exact: boolean;
  readonly diffBits: number;
  readonly compared: number;
  readonly maxAbsDiff: number;
  readonly maxThreads: number;
  readonly execWidth: number;
}

interface RunResult {
  readonly device: string;
  readonly rows: number;
  readonly cols: number;
  readonly nSB: number;
  readonly B: number;
  readonly stride: number;
  readonly iters: number;
  readonly reps: number;
  readonly reference: string;
  readonly kernels: KernelResult[];
}

const DEFAULT_KERNELS = [
  'sb512_mma_b64_64r',
  'sb512_exp_t512_c',
  'sb512_exp_t512_c_dec256',
  'sb512_exp_t512_c_dec128',
  'sb512_exp_t256_c',
  'sb512_exp_t512n128_c',
  'sb512_exp_t512n128_epi',
  'sb512_exp_t512_128x128_epi',
  'sb512_exp_t512_tgcb',
  'sb512_exp_t256_tgcb',
  'sb512_exp_t128_tgcb',
  'sb512_exp_t512_shuf',
  'sb512_exp_t256_shuf',
  'sb512_exp_t128_shuf',
  'sb512_exp_t128_hacc',
  'sb512_exp_t512_epi',
  'sb512_exp_t256_epi',
  'sb512_exp_t128_epi',
  'sb512_exp_t512_pad8',
  'sb512_exp_t256_pad8',
  'sb512_exp_t128_pad8',
  'sb512_exp_t256_epi_pad8',
];

const DEFAULT_THREADS: Record<string, number> = {
  sb512_mma_b64_64r: 128,
  sb512_exp_t128_tgcb: 128,
  sb512_exp_t128_shuf: 128,
  sb512_exp_t128_hacc: 128,
  sb512_exp_t128_epi: 128,
  sb512_exp_t128_reorder: 128,
  sb512_exp_t128_k32: 128,
  sb512_exp_t256n128_k32: 256,
  sb512_exp_t256n128_k16: 256,
  sb512_exp_t256n128_k64: 256,
  sb512_exp_t128_pad8: 128,
  sb512_exp_t256_c: 256,
  sb512_exp_t256_tgcb: 256,
  sb512_exp_t256_shuf: 256,
  sb512_exp_t256_epi: 256,
  sb512_exp_t256_pad8: 256,
  sb512_exp_t256_epi_pad8: 256,
};

const DEFAULT_TILES: Record<string, number> = {
  sb512_exp_t512n128_c: 128,
  sb512_exp_t512n128_epi: 128,
  sb512_exp_t512_128x128_epi: 128,
  sb512_exp_t256n128_k32: 128,
  sb512_exp_t256n128_k16: 128,
  sb512_exp_t256n128_k64: 128,
  sb512_exp_t512n256_k32: 256,
  sb512_exp_t512n256_k32_dec256: 512,
  sb512_exp_t512n256_k16: 256,
};

const DEFAULT_RTILES: Record<string, number> = {
  sb512_exp_t512_128x128_epi: 128,
  sb512_exp_t256n128_k32: 128,
  sb512_exp_t256n128_k16: 128,
  sb512_exp_t256n128_k64: 128,
  sb512_exp_t512n256_k32: 256,
  sb512_exp_t512n256_k32_dec256: 512,
  sb512_exp_t512n256_k16: 256,
};

function readOption(argv: readonly string[], name: string): string | undefined {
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

function numberList(value: string | undefined, fallback: readonly number[]): number[] {
  if (!value) {
    return [...fallback];
  }
  return value.split(',').map((part) => Number(part.trim()));
}

async function runStep(label: string, args: readonly string[]): Promise<string> {
  const proc = Bun.spawn([...args], { stdout: 'pipe', stderr: 'pipe' });
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  if (code !== 0) {
    process.stderr.write(`--- ${label} failed (exit ${code}) ---\n${stdout}${stderr}\n`);
    throw new Error(`${label} failed with exit ${code}`);
  }
  return stdout;
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const kernelList = (readOption(argv, 'kernels') ?? DEFAULT_KERNELS.join(','))
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
  const threadMap: Record<string, number> = { ...DEFAULT_THREADS };
  for (const pair of (readOption(argv, 'threads') ?? '').split(',')) {
    const [name, value] = pair.split('=');
    if (name && value) {
      threadMap[name.trim()] = Number(value);
    }
  }
  const threadsArg = kernelList.map((name) => `${name}=${threadMap[name] ?? 512}`).join(',');
  const tileMap: Record<string, number> = { ...DEFAULT_TILES };
  for (const pair of (readOption(argv, 'tiles') ?? '').split(',')) {
    const [name, value] = pair.split('=');
    if (name && value) {
      tileMap[name.trim()] = Number(value);
    }
  }
  const tilesArg = kernelList.map((name) => `${name}=${tileMap[name] ?? 64}`).join(',');
  const rtileMap: Record<string, number> = { ...DEFAULT_RTILES };
  for (const pair of (readOption(argv, 'rtiles') ?? '').split(',')) {
    const [name, value] = pair.split('=');
    if (name && value) {
      rtileMap[name.trim()] = Number(value);
    }
  }
  const rtilesArg = kernelList.map((name) => `${name}=${rtileMap[name] ?? 64}`).join(',');
  const bs = numberList(readOption(argv, 'B'), [64, 256]);
  const runs = Number(readOption(argv, 'runs') ?? '1');
  const iters = readOption(argv, 'iters') ?? '15';
  const reps = readOption(argv, 'reps') ?? '5';
  const rows = readOption(argv, 'rows') ?? '5120';
  const cols = readOption(argv, 'cols') ?? '5120';
  const nSB = readOption(argv, 'nSB') ?? '10';
  const outDir = resolve(readOption(argv, 'out') ?? '.agents/evidences-2/bench/f4/gemm');

  const shaderDir = resolve('src/compiler/codegen/templates/shaders');
  const shaderParts = [
    '01_common_math.metal',
    '02a_quant_sb512_core.metal',
    '02a2_quant_sb512_experiments.metal',
  ].map((name) => readFileSync(join(shaderDir, name), 'utf8'));
  const workDir = mkdtempSync(join(tmpdir(), 'llm-inner-f4-gemm-'));
  const shaderPath = join(workDir, 'prefill.metal');
  const benchPreamble = '#define M_HIDDEN 5120\n#define M_RMS_EPS 1e-6f\n';
  writeFileSync(shaderPath, [benchPreamble, ...shaderParts].join('\n'));

  const driverSrc = resolve('scripts/metal/prefill_bench.m');
  const driverBin = join(workDir, 'prefill-bench');
  if (!argv.includes('--skip-build')) {
    await runStep('compile driver', [
      'clang',
      '-O2',
      '-fobjc-arc',
      driverSrc,
      '-framework',
      'Metal',
      '-framework',
      'Foundation',
      '-o',
      driverBin,
    ]);
  }

  const allRuns: Array<{ B: number; run: number; result: RunResult }> = [];
  for (const B of bs) {
    for (let run = 0; run < runs; run += 1) {
      const jsonPath = join(workDir, `gemm-B${B}-r${run}.json`);
      await runStep(`gemm B=${B} run=${run}`, [
        driverBin,
        `--shader=${shaderPath}`,
        `--rows=${rows}`,
        `--cols=${cols}`,
        `--nSB=${nSB}`,
        `--B=${B}`,
        `--iters=${iters}`,
        `--reps=${reps}`,
        `--kernels=${kernelList.join(',')}`,
        `--threads=${threadsArg}`,
        `--tiles=${tilesArg}`,
        `--rtiles=${rtilesArg}`,
        '--define=LLM_SB512_EXP=1',
        `--json=${jsonPath}`,
      ]);
      const parsed = JSON.parse(readFileSync(jsonPath, 'utf8')) as RunResult;
      allRuns.push({ B, run, result: parsed });
    }
  }

  mkdirSync(outDir, { recursive: true });
  const summaryPath = join(outDir, 'gemm.json');
  writeFileSync(summaryPath, `${JSON.stringify({ rows, cols, nSB, runs: allRuns }, null, 2)}\n`);

  const lines: string[] = [
    '# F4 prefill GEMM microbenchmark',
    '',
    `- device: ${allRuns[0]?.result.device ?? 'unknown'}`,
    `- shape: rows=${rows} cols=${cols} nSB=${nSB}`,
    `- iters=${iters} reps=${reps} runs=${runs}`,
    '',
  ];
  for (const B of bs) {
    lines.push(`## B=${B}`, '');
    lines.push(
      '| kernel | threads | GPU ms (median) | min | max | spread | TFLOPS | exact | maxAbs |',
    );
    lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |');
    for (const name of kernelList) {
      const samples = allRuns
        .filter((entry) => entry.B === B)
        .map((entry) => entry.result.kernels.find((kernel) => kernel.name === name))
        .filter((kernel): kernel is KernelResult => kernel !== undefined);
      if (samples.length === 0) {
        continue;
      }
      const medians = samples.map((sample) => sample.gpuMs).sort((a, b) => a - b);
      const median = medians[Math.floor(medians.length / 2)] ?? 0;
      const first = samples[0] as KernelResult;
      const spread = (first.gpuMax - first.gpuMin) / (first.gpuMs || 1);
      lines.push(
        `| ${name} | ${first.threads} | ${median.toFixed(3)} | ${first.gpuMin.toFixed(3)} | ` +
          `${first.gpuMax.toFixed(3)} | ${(spread * 100).toFixed(1)}% | ` +
          `${first.tflops.toFixed(2)} | ${first.exact ? 'yes' : 'NO'} | ` +
          `${first.maxAbsDiff.toExponential(2)} |`,
      );
    }
    lines.push('');
  }
  writeFileSync(join(outDir, 'gemm.md'), lines.join('\n'));
  process.stdout.write(`${lines.join('\n')}\n`);
  process.stdout.write(`json: ${summaryPath}\n`);
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
