import { BackendDescriptor } from '../ir/backend.dto';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export abstract class CompilerPassContract {
  abstract readonly name: string;

  abstract apply(spec: ModelSpec, backend: BackendDescriptor, plan: LoweringPlan): LoweringPlan;
}
