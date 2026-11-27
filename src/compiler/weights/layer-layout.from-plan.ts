import { WeightPlan, WeightRole } from '../ir/weight-plan.dto';
import { Cursor, emptyMatrix, floats, matrix } from './layer-layout.cursor';
import { LAYER_HEADER_BYTES, LayerLayoutSpec, MatrixLayout } from './layer-layout.types';

const elements = (shape: readonly number[]): number =>
  shape.reduce((total, value) => total * value, 1);

export function buildLayerLayoutFromPlan(plan: WeightPlan, layer: number): LayerLayoutSpec {
  const layerPlan = plan.layers[layer];
  if (!layerPlan) {
    throw new Error(`Layer ${layer} is outside the weight plan`);
  }
  const cursor: Cursor = { off: LAYER_HEADER_BYTES };
  const fixed = new Map<WeightRole, number>();
  for (const entry of layerPlan.fixed) {
    fixed.set(entry.role, floats(cursor, elements(entry.shape)));
  }
  const matrices = new Map<WeightRole, MatrixLayout>();
  for (const entry of layerPlan.matrices) {
    const [rows = 0, cols = 0] = entry.shape;
    matrices.set(entry.role, matrix(cursor, rows, cols));
  }
  const mat = (role: WeightRole): MatrixLayout => matrices.get(role) ?? emptyMatrix();
  const off = (role: WeightRole): number => fixed.get(role) ?? 0;
  return {
    layer,
    kind: layerPlan.kind === 'attention' ? 1 : 0,
    bytes: cursor.off,
    inNormOff: off('inputNorm'),
    postNormOff: off('postNorm'),
    convWOff: off('delta.conv'),
    aLogOff: off('delta.aLog'),
    dtBiasOff: off('delta.dtBias'),
    headNormOff: off('delta.norm'),
    wAOff: off('delta.inA'),
    wBOff: off('delta.inB'),
    qNormOff: off('attn.qNorm'),
    kNormOff: off('attn.kNorm'),
    wQkv: mat('delta.qkv'),
    wZ: mat('delta.z'),
    wQ: mat('attn.q'),
    wK: mat('attn.k'),
    wV: mat('attn.v'),
    wO: layerPlan.kind === 'deltanet' ? mat('delta.out') : mat('attn.o'),
    wGate: mat('mlp.gate'),
    wUp: mat('mlp.up'),
    wDown: mat('mlp.down'),
  };
}
