import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { BpeBinarySerializer } from '../codegen/bpe-binary.serializer';
import { ChatPrefixBuilder } from '../codegen/chat-prefix.builder';
import { VocabDecodeSerializer } from '../codegen/vocab-decode.serializer';
import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { EmbeddingB8Packer } from './embedding-b8.packer';
import { copyLmwEntry } from './lmw-copy';
import { readLmwEntry } from './lmw-reader';
import { QwenLayerBinder } from './qwen-layer.binder';
import { matrixNames } from './qwen-layer.layout';
import { QwenLayerWriter } from './qwen-layer.writer';
import { packStandaloneAux } from './qwen-standalone.packer';
import { COPIED_ENTRIES } from './qwen-weight.constants';
import { SafetensorsTensorReader } from './safetensors-tensor.reader';
import { fitSb512Codebook } from './sb512-codebook';

export interface TokenizerAssetSizes {
  readonly bpeBytes: number;
  readonly vocabBytes: number;
  readonly chatPrefixBytes: number;
}

export class QwenWeightPacker {
  private readonly writer: QwenLayerWriter;

  constructor(
    private readonly reader: SafetensorsTensorReader,
    private readonly index: TensorIndex,
    private readonly spec: ModelSpec,
    private readonly sourceBundle: string,
    private readonly repackBinary: string,
    private readonly tokenizerPath: string,
  ) {
    this.writer = new QwenLayerWriter(reader);
  }

  private hasSource = (): boolean => Boolean(this.sourceBundle) && existsSync(this.sourceBundle);

  packTokenizerAssets(outDir: string): TokenizerAssetSizes {
    const t = this.tokenizerPath;
    const { chatTemplate: tpl, vocabSize: v } = this.spec;
    return {
      bpeBytes: BpeBinarySerializer.serializeFile(t, tpl, join(outDir, 'bpe_encoder.bin')),
      vocabBytes: VocabDecodeSerializer.serializeFile(t, v, join(outDir, 'vocab_decode.bin')),
      chatPrefixBytes: ChatPrefixBuilder.serialize(this.spec, t, join(outDir, 'chat_prefixes.bin')),
    };
  }

  packEmbedding(outDir: string): number {
    if (this.spec.quantization.embedFormat !== 'b8') {
      return copyLmwEntry(this.sourceBundle, 'embed_fp16.bin', join(outDir, 'embed_fp16.bin'));
    }
    const names = ['model.language_model.embed_tokens.weight', 'model.embed_tokens.weight'];
    const name = names.find((c) => this.index.tensors.some((t) => t.name === c));
    if (!name) {
      throw new Error(`Missing embedding tensor (${names.join(', ')})`);
    }
    return EmbeddingB8Packer.pack(this.index, name, join(outDir, 'embed_i8.bin')).bytes;
  }

  packLayer(layer: number, outDir: string): number {
    const binding = QwenLayerBinder.bind(this.index, this.spec, layer);
    const name = `layer_${String(layer).padStart(2, '0')}.bin`;
    const codebooks = this.hasSource()
      ? this.writer.readCodebooks(binding, readLmwEntry(this.sourceBundle, name))
      : matrixNames(binding).map((t) => {
          const { info, values } = this.reader.readFloat32(t);
          return fitSb512Codebook(info.shape[0] ?? 0, info.shape[1] ?? 0, values);
        });
    const encoded = this.writer.encode(binding, codebooks);
    writeFileSync(join(outDir, name), encoded);
    return encoded.length;
  }

  async packAll(outDir: string, bundleOut: string): Promise<void> {
    mkdirSync(outDir, { recursive: true });
    this.packTokenizerAssets(outDir);
    process.stdout.write(`embedding: ${this.packEmbedding(outDir)} bytes\n`);
    for (let layer = 0; layer < this.spec.numLayers; layer += 1) {
      process.stdout.write(`layer ${layer}: ${this.packLayer(layer, outDir)} bytes\n`);
    }
    if (this.hasSource()) {
      for (const n of COPIED_ENTRIES) {
        copyLmwEntry(this.sourceBundle, n, join(outDir, n));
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
