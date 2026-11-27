import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { CompileFlags, MetalLayout } from './metal-build-support';

const FRAMEWORKS = ['-framework', 'Metal', '-framework', 'Foundation'];

async function runCompiler(args: readonly string[], label: string): Promise<void> {
  const code = await Bun.spawn([...args], { stdio: ['inherit', 'inherit', 'inherit'] }).exited;
  if (code !== 0) {
    throw new Error(`Native build failed for ${label} (clang exit ${code})`);
  }
}

/* Split builds compile engine.c as C11 and engine_metal.m as ObjC/ARC, then
 * link with LTO. Single-file builds keep the historical one-shot invocation. */
export async function compileMetal(
  layout: MetalLayout,
  out: string,
  flags: CompileFlags,
  label: string,
): Promise<void> {
  const defines = flags.defines ?? [];
  const linkFlags = flags.linkFlags ?? [];
  if (layout.layout === 'single') {
    await runCompiler(
      [
        'clang',
        '-O3',
        '-mcpu=native',
        ...defines,
        ...linkFlags,
        layout.sources[0] ?? '',
        '-fobjc-arc',
        ...FRAMEWORKS,
        '-lm',
        '-o',
        out,
      ],
      label,
    );
    return;
  }
  const objDir = mkdtempSync(join(tmpdir(), 'llm-inner-metal-'));
  try {
    const coreObj = join(objDir, 'engine.o');
    const backendObj = join(objDir, 'engine_metal.o');
    await runCompiler(
      [
        'clang',
        '-O3',
        '-mcpu=native',
        '-flto',
        '-std=c11',
        ...defines,
        '-c',
        layout.sources[1] ?? '',
        '-o',
        coreObj,
      ],
      `${label} (engine.c)`,
    );
    await runCompiler(
      [
        'clang',
        '-O3',
        '-mcpu=native',
        '-flto',
        '-fobjc-arc',
        ...defines,
        '-c',
        layout.sources[2] ?? '',
        '-o',
        backendObj,
      ],
      `${label} (engine_metal.m)`,
    );
    await runCompiler(
      [
        'clang',
        '-O3',
        '-mcpu=native',
        '-flto',
        ...linkFlags,
        coreObj,
        backendObj,
        ...FRAMEWORKS,
        '-lm',
        '-o',
        out,
      ],
      `${label} (link)`,
    );
  } finally {
    rmSync(objDir, { recursive: true, force: true });
  }
}
