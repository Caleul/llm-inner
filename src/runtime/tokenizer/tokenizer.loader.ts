import { existsSync, readFileSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { readLmwEntry } from '../../compiler/weights/lmw-reader';
import { readLmwToc } from '../../compiler/weights/lmw-toc';
import { BpeTokenizer } from './bpe.tokenizer';
import { BpeBinaryLoader } from './bpe-binary.loader';
import { BpeTokenizerOptions, HfTokenizerJson } from './tokenizer.types';

const BPE_MAGIC = 0x42504531;

function loadJson(path: string, options: BpeTokenizerOptions): BpeTokenizer {
  const raw = readFileSync(resolve(path), 'utf8');
  return new BpeTokenizer(JSON.parse(raw) as HfTokenizerJson, options);
}

function loadAuto(path: string, options: BpeTokenizerOptions): BpeTokenizer {
  const head = readFileSync(resolve(path)).subarray(0, 4);
  if (head.length === 4 && head.readUInt32LE(0) === BPE_MAGIC) {
    return BpeBinaryLoader.loadFromFile(path);
  }
  return loadJson(path, options);
}

export class TokenizerLoader {
  static loadFromFile(path: string, options: BpeTokenizerOptions = {}): BpeTokenizer {
    return loadAuto(path, options);
  }

  static loadFromArtifact(manifest: ArtifactManifest): BpeTokenizer {
    const t = manifest.tokenizer;
    const options: BpeTokenizerOptions = {
      preTokenizerId: t.preTokenizerId,
      preTokenizerPattern: t.preTokenizerPattern,
      normalizer: t.normalizer,
    };
    const bundle = manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
    if (
      t.entry &&
      bundle &&
      existsSync(bundle) &&
      statSync(bundle).isFile() &&
      readLmwToc(bundle).some((entry) => entry.name === t.entry)
    ) {
      return BpeBinaryLoader.loadFromBuffer(readLmwEntry(bundle, t.entry));
    }
    if (t.fallbackPath && existsSync(t.fallbackPath)) {
      return loadJson(t.fallbackPath, options);
    }
    if (t.path && existsSync(t.path)) {
      return loadAuto(t.path, options);
    }
    throw new Error(
      `Tokenizer unknown: no "${t.entry ?? 'tokenizer asset'}" in ${bundle ?? 'weights'} ` +
        'and no fallbackPath (re-run compiler weights with the tokenizer plan)',
    );
  }
}
