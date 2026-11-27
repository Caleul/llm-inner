import { ModelSpec } from '../ir/model-spec.dto';
import { Cursor, floats, matrix } from './layer-layout.cursor';
import { LAYER_HEADER_BYTES, MtpLayoutSpec } from './layer-layout.types';

export function buildMtpLayout(spec: ModelSpec): MtpLayoutSpec {
  const h = spec.hiddenSize;
  const inter = spec.intermediateSize;
  const a = spec.attention;
  const os = a.numQueryHeads * a.headDim;
  const qpack = a.outputGate ? os * 2 : os;
  const kvs = a.numKvHeads * a.headDim;
  const cursor: Cursor = { off: LAYER_HEADER_BYTES };
  const preNormEmbOff = floats(cursor, h);
  const preNormHidOff = floats(cursor, h);
  const inNormOff = floats(cursor, h);
  const postNormOff = floats(cursor, h);
  const qNormOff = floats(cursor, a.headDim);
  const kNormOff = floats(cursor, a.headDim);
  const outNormOff = floats(cursor, h);
  const fc = matrix(cursor, h, h * 2);
  const wQ = matrix(cursor, qpack, h);
  const wK = matrix(cursor, kvs, h);
  const wV = matrix(cursor, kvs, h);
  const wO = matrix(cursor, h, os);
  const wGate = matrix(cursor, inter, h);
  const wUp = matrix(cursor, inter, h);
  const wDown = matrix(cursor, h, inter);
  return {
    bytes: cursor.off,
    preNormEmbOff,
    preNormHidOff,
    inNormOff,
    postNormOff,
    qNormOff,
    kNormOff,
    outNormOff,
    fc,
    wQ,
    wK,
    wV,
    wO,
    wGate,
    wUp,
    wDown,
  };
}
