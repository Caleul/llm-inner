/**
 * F7-T01: deterministic tiny Llama fixture (config + tokenizer + safetensors).
 *
 * The model is a byte-level BPE Llama with two full-attention layers. All layer
 * matrices are zero and the norms are one, so the residual stream is the input
 * token embedding; a one-hot tied lm_head makes the fixture echo the last prompt
 * token. Run: bun run scripts/llama/build-fixture.ts
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { BpeByteMap } from '../../src/runtime/tokenizer/bpe-byte-map';

const ROOT = resolve(import.meta.dir, '../..');
const OUT = join(ROOT, 'test/fixtures/llama3-tiny');
const H = 512;
const INTER = 512;
const LAYERS = 2;
const QH = 2;
const KVH = 1;
const HD = 256;
const ROPE_THETA = 10_000;

interface Tensor {
  readonly name: string;
  readonly shape: readonly number[];
  readonly data: Buffer;
}

function bf16(value: number): Buffer {
  const buf = Buffer.alloc(2);
  const f = new Float32Array([value]);
  const bits = new Uint32Array(f.buffer)[0] ?? 0;
  buf.writeUInt16LE((bits >>> 16) & 0xffff, 0);
  return buf;
}

function zeros(count: number): Buffer {
  return Buffer.alloc(count * 2);
}

function ones(count: number): Buffer {
  const out = Buffer.alloc(count * 2);
  for (let i = 0; i < count; i += 1) {
    bf16(1).copy(out, i * 2);
  }
  return out;
}

function oneHot(rows: number, cols: number): Buffer {
  const out = Buffer.alloc(rows * cols * 2);
  for (let r = 0; r < rows; r += 1) {
    if (r < cols) {
      bf16(1).copy(out, (r * cols + r) * 2);
    }
  }
  return out;
}

function buildTokenizer(): { doc: Record<string, unknown>; vocabSize: number; eos: number } {
  const vocab: Record<string, number> = {};
  for (let b = 0; b < 256; b += 1) {
    vocab[BpeByteMap.BYTE_TO_CHAR[b] ?? ''] = b;
  }
  const merges: string[] = [];
  let next = 256;
  const merge = (a: string, b: string): void => {
    if (vocab[a] === undefined || vocab[b] === undefined || vocab[a + b] !== undefined) {
      return;
    }
    vocab[a + b] = next;
    next += 1;
    merges.push(`${a} ${b}`);
  };
  const seq = (word: string): void => {
    let pieces = Array.from(word);
    while (pieces.length > 1) {
      const first = pieces[0] ?? '';
      const second = pieces[1] ?? '';
      const pair = first + second;
      if (vocab[pair] === undefined) {
        merge(first, second);
      }
      pieces = [pair, ...pieces.slice(2)];
    }
  };
  ['hello', 'world', 'the', 'and', 'is', 'of'].forEach(seq);
  [' hello', ' world', ' the', ' and', ' is', ' of'].forEach(seq);
  const specials = [
    '<|begin_of_text|>',
    '<|end_of_text|>',
    '<|start_header_id|>',
    '<|end_header_id|>',
    '<|eot_id|>',
  ];
  const added = specials.map((content, i) => ({ id: next + i, content, special: true }));
  const vocabSize = next + specials.length;
  const doc = {
    version: '1.0',
    model: { type: 'BPE', vocab, merges },
    added_tokens: added,
  };
  return { doc, vocabSize, eos: added[1]?.id ?? vocabSize - 1 };
}

function layerTensors(layer: number): Tensor[] {
  const p = `model.layers.${layer}`;
  const os = QH * HD;
  const kv = KVH * HD;
  return [
    { name: `${p}.input_layernorm.weight`, shape: [H], data: ones(H) },
    { name: `${p}.post_attention_layernorm.weight`, shape: [H], data: ones(H) },
    { name: `${p}.self_attn.q_proj.weight`, shape: [os, H], data: zeros(os * H) },
    { name: `${p}.self_attn.k_proj.weight`, shape: [kv, H], data: zeros(kv * H) },
    { name: `${p}.self_attn.v_proj.weight`, shape: [kv, H], data: zeros(kv * H) },
    { name: `${p}.self_attn.o_proj.weight`, shape: [H, os], data: zeros(H * os) },
    { name: `${p}.mlp.gate_proj.weight`, shape: [INTER, H], data: zeros(INTER * H) },
    { name: `${p}.mlp.up_proj.weight`, shape: [INTER, H], data: zeros(INTER * H) },
    { name: `${p}.mlp.down_proj.weight`, shape: [H, INTER], data: zeros(H * INTER) },
  ];
}

function safetensors(tensors: readonly Tensor[]): Buffer {
  const header: Record<string, unknown> = {};
  let offset = 0;
  for (const tensor of tensors) {
    header[tensor.name] = {
      dtype: 'BF16',
      shape: tensor.shape,
      data_offsets: [offset, offset + tensor.data.length],
    };
    offset += tensor.data.length;
  }
  let json = JSON.stringify(header);
  while ((json.length + 8) % 8 !== 0) {
    json += ' ';
  }
  const head = Buffer.from(json, 'utf8');
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(head.length));
  return Buffer.concat([prefix, head, ...tensors.map((t) => t.data)]);
}

function main(): void {
  mkdirSync(OUT, { recursive: true });
  const { doc, vocabSize, eos } = buildTokenizer();
  const config = {
    architectures: ['LlamaForCausalLM'],
    model_type: 'llama',
    hidden_size: H,
    intermediate_size: INTER,
    num_hidden_layers: LAYERS,
    num_attention_heads: QH,
    num_key_value_heads: KVH,
    head_dim: HD,
    rms_norm_eps: 1e-5,
    max_position_embeddings: 2048,
    vocab_size: vocabSize,
    tie_word_embeddings: false,
    attn_output_gate: false,
    rope_theta: ROPE_THETA,
    eos_token_id: eos,
  };
  const tensors: Tensor[] = [
    { name: 'model.embed_tokens.weight', shape: [vocabSize, H], data: oneHot(vocabSize, H) },
    ...Array.from({ length: LAYERS }, (_, layer) => layerTensors(layer)).flat(),
    { name: 'model.norm.weight', shape: [H], data: ones(H) },
    { name: 'lm_head.weight', shape: [vocabSize, H], data: oneHot(vocabSize, H) },
  ];
  writeFileSync(join(OUT, 'config.json'), `${JSON.stringify(config, null, 2)}\n`);
  writeFileSync(join(OUT, 'tokenizer.json'), `${JSON.stringify(doc, null, 2)}\n`);
  writeFileSync(join(OUT, 'model.safetensors'), safetensors(tensors));
  writeFileSync(
    join(OUT, 'README.md'),
    '# llama3-tiny fixture (F7-T01)\n\n' +
      'Synthetic Llama layout: 2 full-attention layers, GQA 2:1, SwiGLU, RMSNorm,\n' +
      `head_dim ${HD}, rope_theta ${ROPE_THETA}. All layer matrices are zero and the\n` +
      'norms are one; a one-hot tied lm_head makes the model echo the last token.\n\n' +
      'Generated by `bun run scripts/llama/build-fixture.ts`.\n',
  );
  process.stdout.write(
    `${JSON.stringify({ out: OUT, vocabSize, eos, tensors: tensors.length })}\n`,
  );
}

main();
