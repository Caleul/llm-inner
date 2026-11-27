import { LayerPlan } from '../ir/weight-plan.dto';
import { SafetensorsTensorReader } from './safetensors-tensor.reader';
import { encodeSb512Matrix } from './sb512-codec';
import { readSb512Codebook, sb512MatrixSize, writeSb512Matrix } from './sb512-io';

const tensorElements = (shape: readonly number[]): number =>
  shape.reduce((total, value) => total * value, 1);

export class QwenLayerWriter {
  constructor(private readonly reader: SafetensorsTensorReader) {}

  encode(layer: LayerPlan, codebooks: readonly Float32Array[]): Buffer {
    const header = Buffer.alloc(16);
    header.writeUInt32LE(layer.kind === 'deltanet' ? 0 : 1, 0);
    header.writeUInt32LE(layer.layer, 4);
    header.writeUInt32LE(64, 8);
    const chunks: Buffer[] = [header];
    for (const tensor of layer.fixed) {
      const count = tensorElements(tensor.shape);
      const values = tensor.synthetic
        ? new Float32Array(count).fill(1)
        : this.reader.readFloat32(tensor.tensorName).values;
      if (values.length !== count) {
        throw new Error(`Unexpected element count for ${tensor.tensorName}`);
      }
      if (tensor.addOne) {
        for (let i = 0; i < values.length; i += 1) {
          values[i] = (values[i] ?? 0) + 1;
        }
      }
      chunks.push(Buffer.from(values.buffer, values.byteOffset, values.byteLength));
    }
    for (let index = 0; index < layer.matrices.length; index += 1) {
      const entry = layer.matrices[index];
      const codebook = codebooks[index];
      if (!entry || !codebook) {
        throw new Error(`Missing codebook for matrix ${index}`);
      }
      const tensor = this.reader.readFloat32(entry.tensorName);
      if (tensor.info.shape.length !== 2) {
        throw new Error(`Expected 2D tensor for ${entry.tensorName}`);
      }
      const rows = tensor.info.shape[0] ?? 0;
      const cols = tensor.info.shape[1] ?? 0;
      const encoded = encodeSb512Matrix(rows, cols, tensor.values, codebook);
      chunks.push(writeSb512Matrix(encoded));
    }
    return Buffer.concat(chunks);
  }

  readCodebooks(layer: LayerPlan, layerBuffer: Buffer): Float32Array[] {
    let offset = 16;
    for (const tensor of layer.fixed) {
      offset += tensorElements(tensor.shape) * 4;
    }
    return layer.matrices.map((entry) => {
      const codebook = readSb512Codebook(layerBuffer, offset);
      offset += sb512MatrixSize(entry.shape[0] ?? 0, entry.shape[1] ?? 0);
      return codebook;
    });
  }
}
