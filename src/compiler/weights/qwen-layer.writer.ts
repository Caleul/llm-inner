import { QwenLayerBinding } from './qwen-layer.binder';
import { fixedFloatTensors, matrixNames } from './qwen-layer.layout';
import { SafetensorsTensorReader } from './safetensors-tensor.reader';
import { encodeSb512Matrix } from './sb512-codec';
import { readSb512Codebook, sb512MatrixSize, writeSb512Matrix } from './sb512-io';

function tensorElements(shape: readonly number[]): number {
  return shape.reduce((total, value) => total * value, 1);
}

export class QwenLayerWriter {
  constructor(private readonly reader: SafetensorsTensorReader) {}

  encode(binding: QwenLayerBinding, codebooks: readonly Float32Array[]): Buffer {
    const header = Buffer.alloc(16);
    header.writeUInt32LE(binding.kind === 'deltanet' ? 0 : 1, 0);
    header.writeUInt32LE(binding.layer, 4);
    header.writeUInt32LE(64, 8);
    const chunks: Buffer[] = [header];
    for (const tensor of fixedFloatTensors(binding)) {
      const payload = this.reader.readFloat32(tensor.name);
      if (payload.values.length !== tensorElements(payload.info.shape)) {
        throw new Error(`Unexpected element count for ${tensor.name}`);
      }
      if (tensor.addOne) {
        for (let i = 0; i < payload.values.length; i += 1) {
          payload.values[i] = (payload.values[i] ?? 0) + 1;
        }
      }
      chunks.push(
        Buffer.from(payload.values.buffer, payload.values.byteOffset, payload.values.byteLength),
      );
    }
    const matrices = matrixNames(binding);
    for (let index = 0; index < matrices.length; index += 1) {
      const name = matrices[index];
      const codebook = codebooks[index];
      if (!name || !codebook) {
        throw new Error(`Missing codebook for matrix ${index}`);
      }
      const tensor = this.reader.readFloat32(name);
      if (tensor.info.shape.length !== 2) {
        throw new Error(`Expected 2D tensor for ${name}`);
      }
      const rows = tensor.info.shape[0] ?? 0;
      const cols = tensor.info.shape[1] ?? 0;
      const encoded = encodeSb512Matrix(rows, cols, tensor.values, codebook);
      chunks.push(writeSb512Matrix(encoded));
    }
    return Buffer.concat(chunks);
  }

  readCodebooks(binding: QwenLayerBinding, layerBuffer: Buffer): Float32Array[] {
    let offset = 16;
    for (const tensor of fixedFloatTensors(binding)) {
      offset += tensorElements(this.reader.tensor(tensor.name).shape) * 4;
    }
    const codebooks: Float32Array[] = [];
    for (const name of matrixNames(binding)) {
      const shape = this.reader.tensor(name).shape;
      codebooks.push(readSb512Codebook(layerBuffer, offset));
      offset += sb512MatrixSize(shape[0] ?? 0, shape[1] ?? 0);
    }
    return codebooks;
  }
}
