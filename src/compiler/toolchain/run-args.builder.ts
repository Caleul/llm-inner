import { addSetOption } from '../../shared/option-set.parser';
import { RunConfig, RunConfigSchema } from './run-config.dto';

interface OptionSpec {
  target: string;
  parse: (value: string, flag: string) => unknown;
}

export class RunArgsBuilder {
  private static readonly BOOLEAN_FLAGS = new Set(['profile', 'rebuild', 'mlock']);

  private static parseBool(value: string, flag: string): boolean {
    if (value === '1' || value === 'true') {
      return true;
    }
    if (value === '0' || value === 'false') {
      return false;
    }
    throw new Error(`Invalid boolean value for --${flag}: ${value}`);
  }

  private static parseNum(value: string, flag: string): number {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) {
      throw new Error(`Invalid numeric value for --${flag}: ${value}`);
    }
    return parsed;
  }

  private static readonly SPECS: Record<string, OptionSpec> = {
    artifact: { target: 'artifactDir', parse: (v) => v },
    mode: { target: 'mode', parse: (v) => v },
    lmhead: { target: 'lmhead', parse: (v) => v },
    'delta-mode': { target: 'deltaMode', parse: (v) => v },
    epilogue: { target: 'epilogue', parse: RunArgsBuilder.parseBool },
    'mips-k': { target: 'mipsK', parse: RunArgsBuilder.parseNum },
    ngram: { target: 'ngram', parse: RunArgsBuilder.parseBool },
    mitchell: { target: 'mitchell', parse: RunArgsBuilder.parseBool },
    mlock: { target: 'mlock', parse: RunArgsBuilder.parseBool },
    conf: { target: 'conf', parse: RunArgsBuilder.parseNum },
    'adapt-max': { target: 'adaptMax', parse: RunArgsBuilder.parseNum },
    'prefill-b': { target: 'prefillB', parse: RunArgsBuilder.parseNum },
    gen: { target: 'genTokens', parse: RunArgsBuilder.parseNum },
    prompt: { target: 'promptIndex', parse: RunArgsBuilder.parseNum },
    out: { target: 'outPath', parse: (v) => v },
    'verify-baseline': { target: 'verifyBaselinePath', parse: (v) => v },
  };

  private static applySpec(raw: Record<string, unknown>, key: string, value: string): void {
    const spec = RunArgsBuilder.SPECS[key];
    if (!spec) {
      throw new Error(`Unknown option --${key}`);
    }
    raw[spec.target] = spec.parse(value, key);
  }

  static parsePartial(argv: readonly string[]): Partial<RunConfig> {
    const raw: Record<string, unknown> = { profile: false, rebuild: false, mlock: false };
    for (let index = 0; index < argv.length; index += 1) {
      const token = argv[index] ?? '';
      if (!token.startsWith('--')) {
        throw new Error(`Unexpected positional argument: ${token}`);
      }
      const eqIndex = token.indexOf('=');
      if (eqIndex > 2) {
        const key = token.slice(2, eqIndex);
        const value = token.slice(eqIndex + 1);
        if (key === 'set') {
          addSetOption(raw, value);
        } else {
          RunArgsBuilder.applySpec(raw, key, value);
        }
        continue;
      }
      const key = token.slice(2);
      if (RunArgsBuilder.BOOLEAN_FLAGS.has(key)) {
        raw[key] = true;
        continue;
      }
      const next = argv[index + 1];
      if (!next || (key !== 'set' && next.startsWith('--'))) {
        throw new Error(`Missing value for option --${key}`);
      }
      if (key === 'set') {
        addSetOption(raw, next);
      } else {
        RunArgsBuilder.applySpec(raw, key, next);
      }
      index += 1;
    }
    return raw as Partial<RunConfig>;
  }

  static parse(argv: readonly string[]): RunConfig {
    return RunConfigSchema.parse(RunArgsBuilder.parsePartial(argv));
  }
}
