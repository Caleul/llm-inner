import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { ArtifactManifest } from '../../compiler/ir/artifact-manifest.dto';
import { BpeTokenizer } from './bpe.tokenizer';
import { BpeTokenizerOptions, HfTokenizerJson } from './tokenizer.types';

export class TokenizerLoader {
  static loadFromFile(path: string, options: BpeTokenizerOptions = {}): BpeTokenizer {
    const raw = readFileSync(resolve(path), 'utf8');
    return new BpeTokenizer(JSON.parse(raw) as HfTokenizerJson, options);
  }

  static loadFromArtifact(manifest: ArtifactManifest): BpeTokenizer {
    return TokenizerLoader.loadFromFile(manifest.tokenizer.path, {
      preTokenizerPattern: manifest.tokenizer.preTokenizerPattern,
    });
  }
}
