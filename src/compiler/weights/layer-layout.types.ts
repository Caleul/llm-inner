export const SB512_WEIGHTS = 512;
export const SB512_BYTES = 272;
export const SB512_MATRIX_HEADER = 48;
export const LAYER_HEADER_BYTES = 16;
export const LAYER_LAYOUT_MAGIC = 0x594c5241;

export interface MatrixLayout {
  readonly rows: number;
  readonly cols: number;
  readonly nSB: number;
  readonly offset: number;
  readonly cbOff: number;
  readonly sbOff: number;
  readonly bytes: number;
}

export interface LayerLayoutSpec {
  readonly layer: number;
  readonly kind: 0 | 1;
  readonly bytes: number;
  readonly inNormOff: number;
  readonly postNormOff: number;
  readonly convWOff: number;
  readonly aLogOff: number;
  readonly dtBiasOff: number;
  readonly headNormOff: number;
  readonly wAOff: number;
  readonly wBOff: number;
  readonly qNormOff: number;
  readonly kNormOff: number;
  readonly wQkv: MatrixLayout;
  readonly wZ: MatrixLayout;
  readonly wQ: MatrixLayout;
  readonly wK: MatrixLayout;
  readonly wV: MatrixLayout;
  readonly wO: MatrixLayout;
  readonly wGate: MatrixLayout;
  readonly wUp: MatrixLayout;
  readonly wDown: MatrixLayout;
}

export interface MtpLayoutSpec {
  readonly bytes: number;
  readonly preNormEmbOff: number;
  readonly preNormHidOff: number;
  readonly inNormOff: number;
  readonly postNormOff: number;
  readonly qNormOff: number;
  readonly kNormOff: number;
  readonly outNormOff: number;
  readonly fc: MatrixLayout;
  readonly wQ: MatrixLayout;
  readonly wK: MatrixLayout;
  readonly wV: MatrixLayout;
  readonly wO: MatrixLayout;
  readonly wGate: MatrixLayout;
  readonly wUp: MatrixLayout;
  readonly wDown: MatrixLayout;
}
