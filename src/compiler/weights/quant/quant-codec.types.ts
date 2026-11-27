import { QuantCodecId } from '../../ir/quant-codec.dto';

export type QuantCodecRole = 'layer' | 'lmhead' | 'embed';
export type QuantSnippetLang = 'c' | 'metal' | 'cuda' | 'ts';

export interface QuantEncodeInput {
  readonly rows: number;
  readonly cols: number;
  readonly values: Float32Array;
  readonly codebook?: Float32Array;
  readonly groupSize?: number;
}

export interface QuantDecodedMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly values: Float32Array;
}

export interface QuantEncoded {
  readonly buffer: Buffer;
  readonly bytes: number;
  readonly bitsPerWeight: number;
  readonly codebook?: Float32Array;
}

export interface QuantCodec {
  readonly id: QuantCodecId;
  readonly label: string;
  readonly bytesPerWeight: number;
  readonly requiresCodebook: boolean;
  readonly roles: readonly QuantCodecRole[];
  readonly meta: Readonly<Record<string, unknown>>;
  encode(input: QuantEncodeInput): QuantEncoded;
  decode(buffer: Buffer): QuantDecodedMatrix;
  decodeSnippet(lang: QuantSnippetLang): string;
}
