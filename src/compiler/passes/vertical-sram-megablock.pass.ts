import { Injectable } from '@nestjs/common';
import { BackendDescriptor } from '../ir/backend.dto';
import { VerticalSramMegablockConfig } from '../ir/experiments.dto';
import { LoweringPlan, VerticalMegablockPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { CompilerPassContract } from './compiler-pass.contract';
import {
  estimateMegablockSram,
  measurePwlMaxError,
  PWL_MODE_CODES,
  resolveEffectiveSramKb,
} from './vertical-sram-megablock.planner';

const OFF = {
  ENABLE_VERTICAL_SRAM_MEGABLOCK: 0,
  MEGABLOCK_DEPTH: 1,
  MEGABLOCK_COUNT: 0,
  MEGABLOCK_SRAM_KB: 0,
  MEGABLOCK_MAX_SRAM_B: 0,
  MEGABLOCK_USE_TC: 0,
  PWL_ACT_MODE: 0,
} as const;

function partitionBlocks(
  spec: ModelSpec,
  be: BackendDescriptor,
  cfg: VerticalSramMegablockConfig,
  B: number,
): VerticalMegablockPlan[] {
  const blocks: VerticalMegablockPlan[] = [];
  for (let start = 0; start < spec.layerTypes.length; ) {
    let end = start;
    const kind = spec.layerTypes[start];
    while (spec.layerTypes[end + 1] === kind && end - start + 1 < cfg.blockDepth) {
      end += 1;
    }
    const depth = end - start + 1;
    const est = estimateMegablockSram(spec, be, cfg, B, depth);
    blocks.push({
      startLayer: start,
      endLayer: end,
      depth,
      activationMode: cfg.activationMode,
      estimatedSramBytes: est.totalBytes,
      fitsInSram: est.fitsInSram,
    });
    start = end + 1;
  }
  return blocks;
}

@Injectable()
export class VerticalSramMegablockPass extends CompilerPassContract {
  readonly name = 'vertical_sram_megablock';

  apply(spec: ModelSpec, be: BackendDescriptor, plan: LoweringPlan): LoweringPlan {
    const cfg = spec.tuning.experiments?.verticalSramMegablock;
    if (!cfg?.enabled) {
      return { ...plan, defines: { ...plan.defines, ...OFF } };
    }
    const [B, effKb] = [plan.maxVerifyBatch, resolveEffectiveSramKb(be, cfg.sramBudgetKb)];
    const megablocks = partitionBlocks(spec, be, cfg, B);
    const maxDepth = megablocks.reduce((a, b) => Math.max(a, b.depth), 1);
    const est = estimateMegablockSram(spec, be, cfg, B, maxDepth);
    const fit = megablocks.filter((b) => b.fitsInSram).length;
    const err = measurePwlMaxError(cfg.activationMode).maxAbsError.toFixed(4);
    const extra = [
      ...(cfg.sramBudgetKb > effKb
        ? [`[vertical_sram_megablock] clamped sramBudgetKb ${cfg.sramBudgetKb}KB -> ${effKb}KB`]
        : []),
      ...(fit < megablocks.length
        ? [
            `[vertical_sram_megablock] fallback: ${est.totalBytes}B > ${effKb}KB at B=${B} (maxSramB=${est.maxFitBatchB})`,
          ]
        : []),
    ];
    return {
      ...plan,
      megablocks,
      diagnostics: [
        ...plan.diagnostics,
        `[vertical_sram_megablock] ${megablocks.length} blocks (depth<=${cfg.blockDepth}, ${fit}/${megablocks.length} fit in ${effKb}KB ${be.id} SRAM; maxSramB=${est.maxFitBatchB}; tile=${est.totalBytes}B at B=${B}, act=${cfg.activationMode} maxErr=${err})`,
        `[vertical_sram_megablock] physical SRAM limit: sH (${est.sHBytes}B) stays SRAM-resident, ~${est.weightMbPerLayer.toFixed(1)}MB/layer Q4 weights stream from HBM`,
        `[vertical_sram_megablock] cross-SM sync: INTER=${spec.intermediateSize} W_down reduction needs cooperative_groups::grid_group`,
        ...extra,
      ],
      defines: {
        ...plan.defines,
        ENABLE_VERTICAL_SRAM_MEGABLOCK: 1,
        MEGABLOCK_DEPTH: cfg.blockDepth,
        MEGABLOCK_COUNT: megablocks.length,
        MEGABLOCK_SRAM_KB: effKb,
        MEGABLOCK_MAX_SRAM_B: est.maxFitBatchB,
        MEGABLOCK_USE_TC: cfg.useTensorCores ? 1 : 0,
        PWL_ACT_MODE: PWL_MODE_CODES[cfg.activationMode],
      },
    };
  }
}
