import { ModelSpec } from '../ir/model-spec.dto';
import { buildLayerLayout } from '../weights/layer-layout.builder';
import {
  LAYER_LAYOUT_MAGIC,
  LayerLayoutSpec,
  MatrixLayout,
  MtpLayoutSpec,
} from '../weights/layer-layout.types';
import { buildMtpLayout } from '../weights/mtp-layout.builder';

function matrix(m: MatrixLayout): string {
  return `{ ${m.rows}u, ${m.cols}u, ${m.nSB}u, ${m.offset}u, ${m.cbOff}u, ${m.sbOff}u }`;
}

function layer(entry: LayerLayoutSpec): string {
  const fields = [
    `${LAYER_LAYOUT_MAGIC}u`,
    `${entry.bytes}u`,
    `${entry.kind}u`,
    `${entry.layer}u`,
    `${entry.inNormOff}u`,
    `${entry.postNormOff}u`,
    `${entry.convWOff}u`,
    `${entry.aLogOff}u`,
    `${entry.dtBiasOff}u`,
    `${entry.headNormOff}u`,
    `${entry.wAOff}u`,
    `${entry.wBOff}u`,
    `${entry.qNormOff}u`,
    `${entry.kNormOff}u`,
    matrix(entry.wQkv),
    matrix(entry.wZ),
    matrix(entry.wQ),
    matrix(entry.wK),
    matrix(entry.wV),
    matrix(entry.wO),
    matrix(entry.wGate),
    matrix(entry.wUp),
    matrix(entry.wDown),
  ];
  return `    { ${fields.join(', ')} }`;
}

function mtp(entry: MtpLayoutSpec): string {
  const fields = [
    `${LAYER_LAYOUT_MAGIC}u`,
    `${entry.bytes}u`,
    `${entry.preNormEmbOff}u`,
    `${entry.preNormHidOff}u`,
    `${entry.inNormOff}u`,
    `${entry.postNormOff}u`,
    `${entry.qNormOff}u`,
    `${entry.kNormOff}u`,
    `${entry.outNormOff}u`,
    matrix(entry.fc),
    matrix(entry.wQ),
    matrix(entry.wK),
    matrix(entry.wV),
    matrix(entry.wO),
    matrix(entry.wGate),
    matrix(entry.wUp),
    matrix(entry.wDown),
  ];
  return `    { ${fields.join(', ')} }`;
}

export class LayerLayoutEmitter {
  static emit(spec: ModelSpec): string[] {
    const layers = Array.from({ length: spec.numLayers }, (_, index) =>
      layer(buildLayerLayout(spec, index)),
    );
    return [
      '/* Generated layer_XX.bin offsets (LayerLayout). */',
      '#define MODEL_LAYER_LAYOUT_INIT \\',
      `${layers.join(', \\\n')}`,
      '#define MODEL_MTP_LAYOUT_INIT \\',
      mtp(buildMtpLayout(spec)),
    ];
  }
}
