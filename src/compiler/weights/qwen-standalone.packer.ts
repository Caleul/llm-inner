import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { LmHeadExactI8Packer } from './lmhead-exact-i8.packer';
import { SafetensorsTensorReader } from './safetensors-tensor.reader';
import { fitSb512Codebook } from './sb512-codebook';
import { encodeSb512Matrix } from './sb512-codec';
import { writeSb512Matrix } from './sb512-io';

const MTP_NORMS = [
  'mtp.pre_fc_norm_embedding.weight',
  'mtp.pre_fc_norm_hidden.weight',
  'mtp.layers.0.input_layernorm.weight',
  'mtp.layers.0.post_attention_layernorm.weight',
  'mtp.layers.0.self_attn.q_norm.weight',
  'mtp.layers.0.self_attn.k_norm.weight',
  'mtp.norm.weight',
] as const;

const MTP_MATRICES = [
  'mtp.fc.weight',
  'mtp.layers.0.self_attn.q_proj.weight',
  'mtp.layers.0.self_attn.k_proj.weight',
  'mtp.layers.0.self_attn.v_proj.weight',
  'mtp.layers.0.self_attn.o_proj.weight',
  'mtp.layers.0.mlp.gate_proj.weight',
  'mtp.layers.0.mlp.up_proj.weight',
  'mtp.layers.0.mlp.down_proj.weight',
] as const;

function readNormF32(reader: SafetensorsTensorReader, name: string, addOne: boolean): Buffer {
  const values = reader.readFloat32(name).values;
  if (addOne) {
    for (let i = 0; i < values.length; i += 1) {
      values[i] = (values[i] ?? 0) + 1;
    }
  }
  return Buffer.from(values.buffer, values.byteOffset, values.byteLength);
}

export function packFinalNorm(
  reader: SafetensorsTensorReader,
  index: TensorIndex,
  spec: ModelSpec,
  outPath: string,
): number {
  const candidates = ['model.language_model.norm.weight', 'model.norm.weight'];
  const name = candidates.find((c) => index.tensors.some((t) => t.name === c));
  if (!name) {
    throw new Error(`Missing final norm tensor (${candidates.join(', ')})`);
  }
  const buf = readNormF32(reader, name, spec.family === 'qwen3_5_hybrid');
  writeFileSync(outPath, buf);
  return buf.length;
}

export function packMtpLayer(
  reader: SafetensorsTensorReader,
  index: TensorIndex,
  spec: ModelSpec,
  outPath: string,
): number {
  if (spec.mtp.numLayers <= 0 || !index.tensors.some((t) => t.name === 'mtp.fc.weight')) {
    return 0;
  }
  const header = Buffer.alloc(16);
  header.writeUInt32LE(64, 0);
  const chunks: Buffer[] = [header];
  const addOne = spec.family === 'qwen3_5_hybrid';
  for (const name of MTP_NORMS) {
    chunks.push(readNormF32(reader, name, addOne));
  }
  for (const name of MTP_MATRICES) {
    const tensor = reader.readFloat32(name);
    const [rows = 0, cols = 0] = tensor.info.shape;
    const codebook = fitSb512Codebook(rows, cols, tensor.values);
    chunks.push(writeSb512Matrix(encodeSb512Matrix(rows, cols, tensor.values, codebook)));
  }
  const payload = Buffer.concat(chunks);
  writeFileSync(outPath, payload);
  return payload.length;
}

export function packStandaloneAux(
  reader: SafetensorsTensorReader,
  index: TensorIndex,
  spec: ModelSpec,
  outDir: string,
): void {
  packFinalNorm(reader, index, spec, join(outDir, 'final_norm.f32'));
  packMtpLayer(reader, index, spec, join(outDir, 'mtp_layer.bin'));
  LmHeadExactI8Packer.pack(index, spec, join(outDir, 'lm_head_exact_i8.bin'));
}
