import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { WeightPlan } from '../ir/weight-plan.dto';
import { assertLayerBytes } from './layer-layout.builder';
import { copyLmwEntries } from './lmw-entries';
import { readLmwEntry } from './lmw-reader';
import { packLmHead } from './quant/lmhead-packer';
import { QwenLayerWriter } from './qwen-layer.writer';
import { packStandaloneAux } from './qwen-standalone.packer';
import { COPIED_ENTRIES } from './qwen-weight.constants';
import { SafetensorsTensorReader } from './safetensors-tensor.reader';
import { fitSb512Codebook } from './sb512-codebook';
import { packEmbedding, packTokenizerAssets } from './weight-bundle.assets';
import { buildWeightPlan } from './weight-plan.builder';

export class WeightBundlePacker {
  private readonly writer: QwenLayerWriter;
  private readonly plan: WeightPlan;

  constructor(
    private readonly reader: SafetensorsTensorReader,
    private readonly index: TensorIndex,
    private readonly spec: ModelSpec,
    private readonly sourceBundle: string,
    private readonly repackBinary: string,
    private readonly tokenizerPath: string,
  ) {
    this.writer = new QwenLayerWriter(reader);
    this.plan = buildWeightPlan(spec, index);
  }

  private hasSource = (): boolean => Boolean(this.sourceBundle) && existsSync(this.sourceBundle);
  packLayer(layer: number, outDir: string): number {
    const binding = this.plan.layers[layer];
    if (!binding) {
      throw new Error(`Layer ${layer} is outside the weight plan`);
    }
    const name = `layer_${String(layer).padStart(2, '0')}.bin`;
    const codebooks = this.hasSource()
      ? this.writer.readCodebooks(binding, readLmwEntry(this.sourceBundle, name))
      : binding.matrices.map((entry) => {
          const { info, values } = this.reader.readFloat32(entry.tensorName);
          return fitSb512Codebook(info.shape[0] ?? 0, info.shape[1] ?? 0, values);
        });
    const encoded = this.writer.encode(binding, codebooks);
    assertLayerBytes(this.spec, layer, encoded.length);
    writeFileSync(join(outDir, name), encoded);
    return encoded.length;
  }

  async packAll(outDir: string, bundleOut: string): Promise<void> {
    mkdirSync(outDir, { recursive: true });
    packTokenizerAssets(this.spec, this.tokenizerPath, outDir);
    process.stdout.write(
      `embedding: ${packEmbedding(this.index, this.spec, outDir, this.sourceBundle)} bytes\n`,
    );
    for (let layer = 0; layer < this.spec.numLayers; layer += 1) {
      process.stdout.write(`layer ${layer}: ${this.packLayer(layer, outDir)} bytes\n`);
    }
    if (this.hasSource()) {
      const entries = COPIED_ENTRIES.filter(
        (name) =>
          name !== 'lm_head_exact_i8.bin' || this.spec.quantization.lmHeadFormat === 'exact_i8',
      );
      copyLmwEntries(this.sourceBundle, outDir, entries);
      if (this.spec.quantization.lmHeadFormat !== 'exact_i8') {
        packLmHead(this.index, this.spec, (name) => join(outDir, name));
      }
    } else {
      packStandaloneAux(this.reader, this.index, this.spec, outDir);
    }
    const args = [this.repackBinary, 'bundle', `--in-dir=${outDir}`, `--out=${bundleOut}`];
    if ((await Bun.spawn(args, { stdio: ['inherit', 'inherit', 'inherit'] }).exited) !== 0) {
      throw new Error('Bundle failed');
    }
  }
}
