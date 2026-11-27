/**
 * F7-T03/F7-T05: BackendEmitter registry + supported-op/experiment matrix.
 *
 * Usage: bun run scripts/compiler/validate-backend-registry.ts
 */
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { exit } from 'node:process';
import { BackendEmitter } from '../../src/compiler/backends/backend-emitter.contract';
import { BackendEmitterRegistry } from '../../src/compiler/backends/backend-emitter.registry';
import { validateBackendSupport } from '../../src/compiler/backends/backend-support';
import { CudaBackend } from '../../src/compiler/backends/cuda.backend';
import { MetalBackend } from '../../src/compiler/backends/metal.backend';
import { emitEngineSources } from '../../src/compiler/codegen/artifact-source-writer';
import { BackendDescriptor } from '../../src/compiler/ir/backend.dto';
import { CompilerExperimentsSpec } from '../../src/compiler/ir/experiments.dto';
import { LoweringPlanSchema } from '../../src/compiler/ir/lowering-plan.dto';
import { ModelSpec } from '../../src/compiler/ir/model-spec.dto';
import { ArtifactManifestLoader } from '../../src/runtime/worker/artifact-manifest.loader';

const ROOT = resolve(import.meta.dir, '../..');
const OUT = join(ROOT, '.agents/evidences-2/quality/f7-t03-t05-backends');
const TEMPLATES = join(ROOT, 'src/compiler/codegen/templates');

class FakeEmitter implements BackendEmitter {
  readonly id = 'fake';
  readonly platformFile = 'engine_fake.cu';
  readonly compilerArgs = ['-std=c++17'] as const;
  readonly sourceParts = ['fake'] as const;
  readonly supportedOps = ['rmsnorm'] as const;
  readonly supportedExperiments = [] as const;
  buildEngineSource(): string {
    return '/* fake engine source */\n';
  }
  buildEngineHeader(): string {
    return '#define FAKE 1\n';
  }
  buildEngineCore(): string {
    return '/* fake core */\n';
  }
  buildBackend(): string {
    return '/* fake backend */\n';
  }
}

interface ExperimentCase {
  readonly name: string;
  readonly experiments?: CompilerExperimentsSpec;
}

function wide(batch: number, fusion: boolean): CompilerExperimentsSpec {
  return {
    wideTreeSupermatrix: {
      enabled: true,
      maxVerifyBatch: batch,
      treeWidth: 4,
      treeDepth: 4,
      horizontalFusion: fusion,
      exactArithmetic: true,
    },
  };
}

const CASES: readonly ExperimentCase[] = [
  { name: 'base' },
  {
    name: 'collapse',
    experiments: {
      crossLayerCollapse: {
        enabled: true,
        strategy: 'ridge_ls',
        layerPairs: [],
        startLayerRatio: 0.5,
        maxCollapsedPairs: 4,
        regularization: 1e-3,
        maxErrorThreshold: 0.15,
      },
    },
  },
  {
    name: 'megablock',
    experiments: {
      verticalSramMegablock: {
        enabled: true,
        blockDepth: 2,
        activationMode: 'pwl_3seg',
        sramBudgetKb: 96,
        useTensorCores: true,
      },
    },
  },
  { name: 'wide-b4', experiments: wide(4, true) },
  { name: 'wide-b6', experiments: wide(6, true) },
  { name: 'wide-b16', experiments: wide(16, true) },
];

function specWith(base: ModelSpec, experiments?: CompilerExperimentsSpec): ModelSpec {
  if (!experiments) {
    return base;
  }
  return { ...base, tuning: { ...base.tuning, experiments } };
}

function matrix(spec: ModelSpec): Record<string, unknown>[] {
  const backends: BackendDescriptor[] = [
    new MetalBackend().descriptor,
    new CudaBackend().descriptor,
  ];
  return backends.flatMap((backend) =>
    CASES.map((entry) => {
      try {
        const result = validateBackendSupport(specWith(spec, entry.experiments), backend);
        return { backend: backend.id, case: entry.name, ok: true, warnings: result.warnings };
      } catch (error) {
        return {
          backend: backend.id,
          case: entry.name,
          ok: false,
          error: error instanceof Error ? error.message : String(error),
        };
      }
    }),
  );
}

function registryTest(base: ModelSpec): Record<string, unknown> {
  const work = mkdtempSync(join(tmpdir(), 'llm-inner-emitter-'));
  try {
    const registry = BackendEmitterRegistry.withDefaults().register(new FakeEmitter());
    const fakeBackend: BackendDescriptor = {
      id: 'fake',
      target: 'test',
      capabilities: { dtypes: [], flashAttention: false, deltanet: false, mtp: false },
      kernelPlan: [],
      supportedOps: ['rmsnorm'],
      supportedExperiments: [],
      limits: {},
    };
    const plan = LoweringPlanSchema.parse({ backendId: 'fake', modelSlug: base.slug });
    const emitted = emitEngineSources(
      TEMPLATES,
      work,
      { spec: base, checkpoint: null as never },
      fakeBackend,
      plan,
      'split',
      registry,
    );
    const files = emitted.engineSources.map((file) => readFileSync(file, 'utf8'));
    let unsupportedError = '';
    try {
      validateBackendSupport(base, { ...fakeBackend, supportedOps: [] });
    } catch (error) {
      unsupportedError = error instanceof Error ? error.message : String(error);
    }
    return {
      ids: registry.listIds(),
      emitted: emitted.engineSources.map((file) => file.slice(work.length + 1)),
      fakeHeader: readFileSync(emitted.engineHeader ?? '', 'utf8').trim(),
      fakeSources: files.map((body) => body.trim()),
      unsupportedError,
      ok:
        registry.listIds().includes('fake') &&
        files.every((body) => body.includes('fake')) &&
        unsupportedError.includes('does not implement required op'),
    };
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

async function main(): Promise<void> {
  const manifest = ArtifactManifestLoader.load(join(ROOT, 'artifacts/qwen3.8-27b'));
  const base = manifest.spec;
  const rows = matrix(base);
  const registry = registryTest(base);
  const report = { schemaVersion: 1, matrix: rows, registry };
  mkdirSync(OUT, { recursive: true });
  writeFileSync(join(OUT, 'matrix.json'), `${JSON.stringify(report, null, 2)}\n`);
  const table = rows
    .map((row) => `| ${row.backend} | ${row.case} | ${row.ok ? 'PASS' : `FAIL: ${row.error}`} |`)
    .join('\n');
  writeFileSync(
    join(OUT, 'README.md'),
    '# F7-T03/T05 backend matrix\n\n' +
      '| backend | experiment | result |\n| --- | --- | --- |\n' +
      `${table}\n\nFake emitter registry: ${registry.ok ? 'PASS' : 'FAIL'}\n`,
  );
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  if (!registry.ok) {
    process.exit(1);
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
