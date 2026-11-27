import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { ArtifactAmalgamator } from '../codegen/artifact-amalgamator';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export interface RepackToolInput {
  readonly spec: ModelSpec;
  readonly plan?: LoweringPlan;
}

/**
 * F1-T03: the LMW1 bundler is a compiler tool, not an artifact runtime file.
 * Build it on demand in a temp directory so `compiler weights` works without
 * bin/repack (and without shipping repack.c).
 */
export class RepackToolBuilder {
  private static readonly TEMPLATES_DIR = resolve(import.meta.dir, '../codegen/templates');

  static async build(input: RepackToolInput): Promise<string> {
    const dir = mkdtempSync(join(tmpdir(), 'llm-inner-repack-'));
    const sourcePath = join(dir, 'repack.c');
    const binaryPath = join(dir, 'repack');
    writeFileSync(
      sourcePath,
      ArtifactAmalgamator.buildRepackSource(
        RepackToolBuilder.TEMPLATES_DIR,
        input.spec,
        input.plan,
      ),
    );
    const compiler = process.env.CC ?? (process.platform === 'darwin' ? 'clang' : 'cc');
    const args = [
      compiler,
      '-O3',
      ...(process.platform === 'darwin' ? ['-mcpu=native'] : []),
      sourcePath,
      '-lm',
      '-o',
      binaryPath,
    ];
    const code = await Bun.spawn(args, { stdio: ['inherit', 'inherit', 'inherit'] }).exited;
    if (code !== 0) {
      throw new Error(`Failed to build repack tool (${compiler} exit ${code})`);
    }
    return binaryPath;
  }
}
