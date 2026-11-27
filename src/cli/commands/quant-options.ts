import { ModelSpec, ModelSpecSchema } from '../../compiler/ir/model-spec.dto';
import { readCliOption } from './compile-options.parser';

export interface QuantOverrides {
  readonly weightCodec?: string;
  readonly lmHeadCodec?: string;
  readonly embedCodec?: string;
}

export function readQuantOverrides(argv: readonly string[]): QuantOverrides {
  return {
    weightCodec: readCliOption(argv, 'weight-codec'),
    lmHeadCodec: readCliOption(argv, 'lmhead-codec'),
    embedCodec: readCliOption(argv, 'embed-codec'),
  };
}

export function applyQuantOverrides(spec: ModelSpec, argv: readonly string[]): ModelSpec {
  const overrides = readQuantOverrides(argv);
  if (!overrides.weightCodec && !overrides.lmHeadCodec && !overrides.embedCodec) {
    return spec;
  }
  return ModelSpecSchema.parse({
    ...spec,
    quantization: {
      ...spec.quantization,
      ...(overrides.weightCodec ? { weightFormat: overrides.weightCodec } : {}),
      ...(overrides.lmHeadCodec ? { lmHeadFormat: overrides.lmHeadCodec } : {}),
      ...(overrides.embedCodec ? { embedFormat: overrides.embedCodec } : {}),
    },
  });
}
