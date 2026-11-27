import { Injectable } from '@nestjs/common';
import { validateBackendSupport } from '../backends/backend-support';
import { BackendDescriptor } from '../ir/backend.dto';
import { LoweringPlan, LoweringPlanSchema } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { CompilerPassContract } from './compiler-pass.contract';
import { CrossLayerCollapsePass } from './cross-layer-collapse.pass';
import { VerticalSramMegablockPass } from './vertical-sram-megablock.pass';
import { WideTreeSupermatrixPass } from './wide-tree-supermatrix.pass';

@Injectable()
export class PassPipelineService {
  private readonly passes: readonly CompilerPassContract[];

  constructor(
    collapse: CrossLayerCollapsePass,
    megablock: VerticalSramMegablockPass,
    wideTree: WideTreeSupermatrixPass,
  ) {
    /* wideTree runs first so megablock sees the final resolved maxVerifyBatch. */
    this.passes = [wideTree, collapse, megablock];
  }

  run(spec: ModelSpec, backend: BackendDescriptor): LoweringPlan {
    const support = validateBackendSupport(spec, backend);
    let plan: LoweringPlan = LoweringPlanSchema.parse({
      backendId: backend.id,
      modelSlug: spec.slug,
      diagnostics: support.warnings,
      defines: {
        TARGET_BACKEND_METAL: backend.id === 'metal' ? 1 : 0,
        TARGET_BACKEND_CUDA: backend.id === 'cuda' ? 1 : 0,
      },
    });
    for (const pass of this.passes) {
      plan = pass.apply(spec, backend, plan);
    }
    return LoweringPlanSchema.parse(plan);
  }
}
