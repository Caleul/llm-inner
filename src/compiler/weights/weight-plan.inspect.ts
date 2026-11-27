import { TensorIndex } from '../ir/tensor-index.dto';
import { WeightPlan, WeightTensorPlan } from '../ir/weight-plan.dto';
import { planTensorEntries } from './weight-plan.builder';

export interface PlanIssue {
  readonly role: string;
  readonly tensorName: string;
  readonly message: string;
}

export interface PlanInspection {
  readonly missing: PlanIssue[];
  readonly shape: PlanIssue[];
  readonly roles: number;
}

export function inspectPlan(plan: WeightPlan, index: TensorIndex): PlanInspection {
  const byName = new Map(index.tensors.map((tensor) => [tensor.name, tensor]));
  const missing: PlanIssue[] = [];
  const shape: PlanIssue[] = [];
  const duplicateChecks: WeightTensorPlan[][] = [
    [plan.embed, plan.finalNorm, plan.lmHead],
    ...plan.layers.map((layer) => [...layer.fixed, ...layer.matrices]),
  ];
  for (const entries of duplicateChecks) {
    const seen = new Set<string>();
    for (const entry of entries) {
      if (seen.has(entry.role)) {
        missing.push({
          role: entry.role,
          tensorName: entry.tensorName,
          message: `duplicate role "${entry.role}" in one layer plan`,
        });
      }
      seen.add(entry.role);
    }
  }
  let roles = 0;
  for (const entry of planTensorEntries(plan)) {
    roles += 1;
    if (entry.synthetic) {
      continue;
    }
    const tensor = byName.get(entry.tensorName);
    if (!tensor) {
      missing.push({
        role: entry.role,
        tensorName: entry.tensorName,
        message: `missing tensor for role "${entry.role}" (expected "${entry.tensorName}")`,
      });
      continue;
    }
    if (tensor.shape.join(',') !== entry.shape.join(',')) {
      shape.push({
        role: entry.role,
        tensorName: entry.tensorName,
        message:
          `shape mismatch for role "${entry.role}" ("${entry.tensorName}"): ` +
          `index [${tensor.shape.join(', ')}] plan [${entry.shape.join(', ')}]`,
      });
    }
  }
  return { missing, shape, roles };
}

export function assertPlanComplete(plan: WeightPlan, index: TensorIndex): void {
  const { missing, shape } = inspectPlan(plan, index);
  const first = missing[0] ?? shape[0];
  if (first) {
    throw new Error(`WeightPlan: ${first.message}`);
  }
}
