import { resolve } from 'node:path';
import { ArtifactManifest } from '../ir/artifact-manifest.dto';
import { RunConfig } from './run-config.dto';

export class NativeArgsMapper {
  static toEngineArgs(config: RunConfig, manifest: ArtifactManifest): string[] {
    const weightsPath = manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
    const args = [
      `--weights-dir=${resolve(weightsPath)}`,
      ...(manifest.paths.shadersDir ? [`--shaders-dir=${resolve(manifest.paths.shadersDir)}`] : []),
      `--mode=${config.mode}`,
      `--lmhead=${config.lmhead}`,
      `--delta-mode=${config.deltaMode}`,
      `--epilogue=${config.epilogue ? 1 : 0}`,
      `--mips-k=${config.mipsK}`,
      `--ngram=${config.ngram ? 1 : 0}`,
      `--mitchell=${config.mitchell ? 1 : 0}`,
      `--conf=${config.conf}`,
      `--adapt-max=${config.adaptMax}`,
      `--prefill-b=${config.prefillB}`,
      `--gen=${config.genTokens}`,
    ];
    if (config.mlock) {
      args.push('--mlock');
    }
    if (config.promptIndex !== undefined) {
      args.push(`--prompt-index=${config.promptIndex}`);
    }
    if (config.profile) {
      args.push('--profile');
    }
    if (config.outPath) {
      args.push(`--out=${config.outPath}`);
    }
    for (const [key, value] of Object.entries(config.options)) {
      args.push(`--${key}=${String(value)}`);
    }
    return args;
  }
}
