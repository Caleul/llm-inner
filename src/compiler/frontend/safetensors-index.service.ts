import { existsSync, readFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import { TensorIndex, TensorIndexSchema, TensorIndexSummary } from '../ir/tensor-index.dto';
import { SafetensorsIndexFileSchema } from './safetensors.dto';
import { readSafetensorsHeader } from './safetensors-header.reader';

@Injectable()
export class SafetensorsIndexService {
  inspect(checkpointInputDir: string): TensorIndex {
    const checkpointDir = resolve(checkpointInputDir);
    const indexPath = join(checkpointDir, 'model.safetensors.index.json');
    const singlePath = join(checkpointDir, 'model.safetensors');
    const tensors: TensorIndex['tensors'][number][] = [];
    const tensorNames = new Set<string>();
    const shards = new Set<string>();

    const appendShard = (shard: string, names?: readonly string[]) => {
      shards.add(shard);
      const header = readSafetensorsHeader(join(checkpointDir, shard));
      const selected = names ?? Object.keys(header);
      for (const name of selected) {
        const entry = header[name];
        if (!entry) {
          throw new Error(`Tensor "${name}" is missing from shard ${shard}`);
        }
        if (tensorNames.has(name)) {
          throw new Error(`Duplicate tensor "${name}"`);
        }
        tensorNames.add(name);
        tensors.push({
          name,
          shard,
          dtype: entry.dtype,
          shape: entry.shape,
          dataOffsets: entry.data_offsets,
        });
      }
    };

    if (existsSync(indexPath)) {
      const index = SafetensorsIndexFileSchema.parse(JSON.parse(readFileSync(indexPath, 'utf8')));
      const byShard = new Map<string, string[]>();
      for (const [name, shard] of Object.entries(index.weight_map)) {
        const list = byShard.get(shard) ?? [];
        list.push(name);
        byShard.set(shard, list);
      }
      for (const [shard, names] of byShard) {
        appendShard(shard, names);
      }
    } else if (existsSync(singlePath)) {
      appendShard(basename(singlePath));
    } else {
      throw new Error(`No safetensors files in ${checkpointDir}`);
    }

    tensors.sort((a, b) => a.name.localeCompare(b.name));
    return TensorIndexSchema.parse({
      checkpointDir,
      tensorCount: tensors.length,
      shardCount: shards.size,
      tensors,
    });
  }

  summarize(checkpointInputDir: string): TensorIndexSummary {
    const index = this.inspect(checkpointInputDir);
    const dtypes: Record<string, number> = {};
    for (const tensor of index.tensors) {
      dtypes[tensor.dtype] = (dtypes[tensor.dtype] ?? 0) + 1;
    }
    return {
      tensorCount: index.tensorCount,
      shardCount: index.shardCount,
      dtypes,
    };
  }
}
