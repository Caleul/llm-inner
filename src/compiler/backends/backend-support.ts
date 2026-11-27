import { BackendDescriptor } from '../ir/backend.dto';
import { CompilerExperimentsSpec } from '../ir/experiments.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { EXPERIMENT_IDS } from './backend-matrix';

export interface BackendValidation {
  readonly warnings: readonly string[];
  readonly experiments: readonly string[];
}

function enabledExperiments(cfg?: CompilerExperimentsSpec): string[] {
  const out: string[] = [];
  if (cfg?.crossLayerCollapse?.enabled) {
    out.push(EXPERIMENT_IDS.collapse);
  }
  if (cfg?.verticalSramMegablock?.enabled) {
    out.push(EXPERIMENT_IDS.megablock);
  }
  if (cfg?.wideTreeSupermatrix?.enabled) {
    out.push(EXPERIMENT_IDS.wideTree);
    if (cfg.wideTreeSupermatrix.horizontalFusion) {
      out.push(EXPERIMENT_IDS.horizontalFusion);
    }
  }
  return out;
}

function requiredOps(spec: ModelSpec): string[] {
  const ops = ['rmsnorm', 'sb512_gemv', 'swiglu'];
  if (spec.layerTypes.includes('full_attention')) {
    ops.push('rope', 'flash_attention');
  }
  if (spec.layerTypes.includes('gated_deltanet')) {
    ops.push('deltanet');
  }
  ops.push(spec.quantization.lmHeadFormat === 'exact_i8' ? 'exact_i8_lmhead' : 'qpack_lmhead');
  return ops;
}

export function validateBackendSupport(
  spec: ModelSpec,
  backend: BackendDescriptor,
): BackendValidation {
  const warnings: string[] = [];
  const required = requiredOps(spec);
  const missing = required.filter((op) => !backend.supportedOps.includes(op));
  if (missing.length > 0) {
    throw new Error(
      `Backend "${backend.id}" does not implement required op(s): ${missing.join(', ')}. ` +
        `Supported: ${backend.supportedOps.join(', ') || '(none)'}`,
    );
  }
  if (spec.deltaNet && !backend.capabilities.deltanet) {
    throw new Error(`Backend "${backend.id}" cannot run Gated DeltaNet layers`);
  }
  if (spec.mtp.numLayers > 0 && !backend.capabilities.mtp) {
    warnings.push(
      `[${backend.id}] MTP head is compiled but this backend reports mtp=false; ` +
        'MTP/tree modes will return NOT_SUPPORTED (use --mode=base)',
    );
  }
  const requested = enabledExperiments(spec.tuning.experiments);
  const unsupported = requested.filter((id) => !backend.supportedExperiments.includes(id));
  if (unsupported.length > 0) {
    throw new Error(
      `Experiment(s) not supported by backend "${backend.id}": ${unsupported.join(', ')}. ` +
        `Supported: ${backend.supportedExperiments.join(', ') || '(none)'}`,
    );
  }
  const wide = spec.tuning.experiments?.wideTreeSupermatrix;
  const limit = backend.limits.wideTreeMaxVerifyBatch;
  if (wide?.enabled && limit && wide.maxVerifyBatch > limit) {
    throw new Error(
      `wide-tree maxVerifyBatch=${wide.maxVerifyBatch} exceeds ${backend.id} limit ${limit} ` +
        '(Metal is NO-GO at B>=6; use --max-verify-b=4 or a CUDA backend)',
    );
  }
  return { warnings, experiments: requested };
}
