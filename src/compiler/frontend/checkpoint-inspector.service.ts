import { existsSync, readFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import {
  InspectedCheckpoint,
  RawRootConfigSchema,
  RawTextConfig,
  RawTextConfigSchema,
} from './checkpoint-config.dto';

interface TensorIndexSummary {
  readonly tensorCount: number;
  readonly shardCount: number;
}

interface AddedTokenEntry {
  readonly id: number;
  readonly content: string;
}

@Injectable()
export class CheckpointInspectorService {
  private static normalizeEosIds(
    rootEos: number | readonly number[] | undefined,
    textEos: number | readonly number[] | undefined,
  ): number[] {
    const raw = textEos ?? rootEos;
    if (typeof raw === 'number') {
      return [raw];
    }
    if (Array.isArray(raw) && raw.length > 0) {
      return [...new Set(raw)];
    }
    return [2];
  }

  private static readTokenizerExtraEos(tokenizerPath: string, baseIds: number[]): number[] {
    if (!existsSync(tokenizerPath)) {
      return baseIds;
    }
    const doc = JSON.parse(readFileSync(tokenizerPath, 'utf8')) as {
      added_tokens?: readonly AddedTokenEntry[];
    };
    const ids = new Set(baseIds);
    for (const entry of doc.added_tokens ?? []) {
      if (entry.content === '<|im_end|>' || entry.content === '<|eot_id|>') {
        ids.add(entry.id);
      }
    }
    return [...ids];
  }

  private static inspectTensorIndex(checkpointDir: string): TensorIndexSummary {
    const indexPath = join(checkpointDir, 'model.safetensors.index.json');
    if (existsSync(indexPath)) {
      const index = JSON.parse(readFileSync(indexPath, 'utf8')) as {
        weight_map?: Record<string, string>;
      };
      const weightMap = index.weight_map ?? {};
      const shards = new Set(Object.values(weightMap));
      return { tensorCount: Object.keys(weightMap).length, shardCount: shards.size };
    }
    if (existsSync(join(checkpointDir, 'model.safetensors'))) {
      return { tensorCount: 1, shardCount: 1 };
    }
    return { tensorCount: 0, shardCount: 0 };
  }

  inspect(checkpointInputDir: string): InspectedCheckpoint {
    const checkpointDir = resolve(checkpointInputDir);
    const configPath = join(checkpointDir, 'config.json');
    if (!existsSync(configPath)) {
      throw new Error(`Missing config.json in checkpoint directory: ${checkpointDir}`);
    }
    const rawJson: unknown = JSON.parse(readFileSync(configPath, 'utf8'));
    const root = RawRootConfigSchema.parse(rawJson);
    const textConfig: RawTextConfig = root.text_config ?? RawTextConfigSchema.parse(rawJson);
    const tokenizerPath = join(checkpointDir, 'tokenizer.json');
    const baseEos = CheckpointInspectorService.normalizeEosIds(
      root.eos_token_id,
      textConfig.eos_token_id,
    );
    const eosTokenIds = CheckpointInspectorService.readTokenizerExtraEos(tokenizerPath, baseEos);
    const { tensorCount, shardCount } =
      CheckpointInspectorService.inspectTensorIndex(checkpointDir);
    return {
      checkpointDir,
      directoryName: basename(checkpointDir),
      tokenizerPath,
      architectures: root.architectures,
      rootModelType: root.model_type,
      textConfig,
      eosTokenIds,
      tensorCount,
      shardCount,
    };
  }
}
