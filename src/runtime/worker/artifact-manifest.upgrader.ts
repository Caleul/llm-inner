import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { ArtifactManifestV1 } from '../../compiler/ir/artifact-manifest-v1.dto';
import { TuningSpecSchema } from '../../compiler/ir/tuning.dto';
import { QWEN2_PRE_TOKENIZER } from '../../shared/tokenizer-patterns';

const QWEN_TUNING = TuningSpecSchema.parse({
  mode: 'mtp3',
  lmhead: 'exact_i8',
  maxCtx: 8192,
  prefillB: 256,
  prefixCache: 2,
  prewarmEffort: 'lazy',
});

export function upgradeManifestV1(raw: ArtifactManifestV1): ArtifactManifest {
  const qwen = raw.spec.family === 'qwen3_5_hybrid';
  return {
    schemaVersion: 2,
    generatedAt: raw.generatedAt,
    profileId: raw.profileId,
    checkpointDir: raw.checkpointDir,
    model: {
      name: raw.spec.modelName,
      slug: raw.spec.slug,
      family: raw.spec.family,
    },
    paths: raw.paths,
    spec: raw.spec,
    backend: {
      id: 'metal',
      target: `${process.platform}-${process.arch}`,
      capabilities: {
        dtypes: ['f16', 'q4_sb512', 'b8_embed', 'q8_lmhead'],
        flashAttention: true,
        deltanet: qwen,
        mtp: qwen,
      },
      kernelPlan: [],
      supportedOps: [],
      supportedExperiments: [],
      limits: {},
    },
    tokenizer: {
      path: raw.tokenizerPath,
      kind: 'hf-bpe',
      byteFallback: true,
      normalizer: qwen ? 'NFC' : 'none',
      ...(qwen
        ? { preTokenizerId: 'qwen2' as const, preTokenizerPattern: QWEN2_PRE_TOKENIZER }
        : {}),
    },
    chat: {
      format: raw.spec.chatTemplate,
      toolProtocol: qwen ? 'qwen_xml' : 'none',
    },
    tuning: qwen ? QWEN_TUNING : TuningSpecSchema.parse({}),
    ...(qwen ? { certification: { suite: 'qwen3_5_hybrid-metal-v1', exact: true } } : {}),
  };
}
