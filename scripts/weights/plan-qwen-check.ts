import { INestApplicationContext } from '@nestjs/common';
import { CheckpointInspectorService } from '../../src/compiler/frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from '../../src/compiler/frontend/safetensors-index.service';
import { ProfileRegistry } from '../../src/compiler/profiles/profile.registry';
import { buildLayerLayout } from '../../src/compiler/weights/layer-layout.builder';
import { readLmwEntry } from '../../src/compiler/weights/lmw-reader';
import { readLmwToc } from '../../src/compiler/weights/lmw-toc';
import { QwenLayerBinder } from '../../src/compiler/weights/qwen-layer.binder';
import { fixedFloatTensors, matrixNames } from '../../src/compiler/weights/qwen-layer.layout';
import { SB512_MAGIC } from '../../src/compiler/weights/sb512-codec';
import { buildWeightPlan, planMatrixNames } from '../../src/compiler/weights/weight-plan.builder';
import { inspectPlan } from '../../src/compiler/weights/weight-plan.inspect';

export function checkQwen(app: INestApplicationContext): Record<string, unknown> {
  const checkpoint = app.get(CheckpointInspectorService).inspect('checkpoints/Qwen3.5-0.8B');
  const spec = app.get(ProfileRegistry).resolve(checkpoint).buildSpec(checkpoint);
  const index = app.get(SafetensorsIndexService).inspect('checkpoints/Qwen3.5-0.8B');
  const plan = buildWeightPlan(spec, index);
  const inspection = inspectPlan(plan, index);
  const sizes = new Map(
    readLmwToc('artifacts/qwen3.5-0.8b/model.weights').map((entry) => [entry.name, entry.size]),
  );
  const layers = plan.layers.map((layer) => {
    const binding = QwenLayerBinder.bind(index, spec, layer.layer);
    const boundFixed = fixedFloatTensors(binding).map((entry) => entry.name);
    const boundMatrices = matrixNames(binding);
    const layout = buildLayerLayout(spec, layer.layer);
    const name = `layer_${String(layer.layer).padStart(2, '0')}.bin`;
    const file = readLmwEntry('artifacts/qwen3.5-0.8b/model.weights', name);
    const matrices = [
      layout.wQkv,
      layout.wZ,
      layout.wQ,
      layout.wK,
      layout.wV,
      layout.wO,
      layout.wGate,
      layout.wUp,
      layout.wDown,
    ].filter((m) => m.bytes > 0);
    const offsetsValid = matrices.every(
      (m) =>
        file.readUInt32LE(m.offset + 12) === SB512_MAGIC &&
        file.readUInt32LE(m.offset) === m.rows &&
        file.readUInt32LE(m.offset + 4) === m.cols,
    );
    return {
      layer: layer.layer,
      kind: layer.kind,
      fixedNamesMatch: boundFixed.join('|') === layer.fixed.map((e) => e.tensorName).join('|'),
      matrixNamesMatch: boundMatrices.join('|') === planMatrixNames(layer).join('|'),
      layoutBytes: layout.bytes,
      artifactBytes: sizes.get(name) ?? null,
      matrixOffsetsValid: offsetsValid,
    };
  });
  const namesMatch = layers.every((c) => c.fixedNamesMatch && c.matrixNamesMatch);
  const layoutMatch = layers.every(
    (c) => c.layoutBytes === c.artifactBytes && c.matrixOffsetsValid,
  );
  return {
    family: spec.family,
    roles: inspection.roles,
    missing: inspection.missing,
    shape: inspection.shape,
    layers: layers.length,
    allLayersMatch: namesMatch,
    layoutMatchesArtifact: layoutMatch,
    ok:
      inspection.missing.length === 0 && inspection.shape.length === 0 && namesMatch && layoutMatch,
  };
}
