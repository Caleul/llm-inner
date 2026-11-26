import {
  COLLAPSE_STRATEGIES,
  CompilerExperimentsSpec,
  CompilerExperimentsSpecSchema,
  LayerPair,
  PWL_ACTIVATION_MODES,
} from '@compiler/ir/experiments.dto';

export function readCliOption(argv: readonly string[], name: string): string | undefined {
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

function readNum(argv: readonly string[], name: string, isFloat = false): number | undefined {
  const raw = readCliOption(argv, name);
  if (raw === undefined) {
    return undefined;
  }
  const parsed = isFloat ? Number.parseFloat(raw) : Number.parseInt(raw, 10);
  if (!Number.isFinite(parsed)) {
    throw new Error(`Invalid number for --${name}: "${raw}"`);
  }
  return parsed;
}

function parseLayerPairs(raw: string | undefined): LayerPair[] {
  return (raw ? raw.split(',') : []).map((chunk) => {
    const [a, b] = chunk.split(/[:-]/).map((n) => Number.parseInt(n.trim(), 10));
    if (a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) {
      throw new Error(`Invalid layer pair "${chunk}" in --collapse-pairs (expected a:b,c:d)`);
    }
    return [a, b];
  });
}

function parseEnum<T extends string>(raw: string | undefined, allowed: readonly T[], flag: string) {
  if (raw === undefined) {
    return undefined;
  }
  if ((allowed as readonly string[]).includes(raw)) {
    return raw as T;
  }
  throw new Error(`Invalid value "${raw}" for --${flag}. Allowed: ${allowed.join(', ')}`);
}

export function parseCompileExperiments(
  argv: readonly string[],
): CompilerExperimentsSpec | undefined {
  const opt = (k: string) => readCliOption(argv, k);
  const col = argv.includes('--collapse') || opt('collapse-pairs') !== undefined;
  const meg = argv.includes('--megablock') || opt('megablock-depth') !== undefined;
  const wid = argv.includes('--wide-tree') || opt('max-verify-b') !== undefined;
  if (!col && !meg && !wid) {
    return undefined;
  }
  const strat = parseEnum(opt('collapse-strategy'), COLLAPSE_STRATEGIES, 'collapse-strategy');
  const pwl = parseEnum(opt('pwl-act'), PWL_ACTIVATION_MODES, 'pwl-act');
  const hFuse = opt('horizontal-fusion');
  return CompilerExperimentsSpecSchema.parse({
    ...(col && {
      crossLayerCollapse: {
        enabled: true,
        ...(strat && { strategy: strat }),
        layerPairs: parseLayerPairs(opt('collapse-pairs')),
        maxCollapsedPairs: readNum(argv, 'collapse-max-pairs'),
        startLayerRatio: readNum(argv, 'collapse-start-ratio', true),
      },
    }),
    ...(meg && {
      verticalSramMegablock: {
        enabled: true,
        blockDepth: readNum(argv, 'megablock-depth'),
        ...(pwl && { activationMode: pwl }),
        sramBudgetKb: readNum(argv, 'sram-kb'),
      },
    }),
    ...(wid && {
      wideTreeSupermatrix: {
        enabled: true,
        maxVerifyBatch: readNum(argv, 'max-verify-b'),
        treeWidth: readNum(argv, 'tree-width'),
        treeDepth: readNum(argv, 'tree-depth'),
        ...(hFuse !== undefined && { horizontalFusion: hFuse !== 'false' }),
      },
    }),
  });
}
