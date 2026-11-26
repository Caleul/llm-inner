import { addSetOption } from '../../shared/option-set.parser';
import { ServeConfig, ServeConfigSchema } from '../dtos/serve-config.dto';

interface OptionSpec {
  target: string;
  parse: (value: string, flag: string) => unknown;
}

export class ServeArgsParser {
  private static readonly BOOLEAN_TARGETS: Record<string, string> = {
    rebuild: 'rebuild',
    thinking: 'enableThinking',
    mlock: 'mlock',
    'mlock-kv': 'mlockKv',
  };

  private static parseNum(value: string, flag: string): number {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) {
      throw new Error(`Invalid numeric value for --${flag}: ${value}`);
    }
    return parsed;
  }

  private static readonly SPECS: Record<string, OptionSpec> = {
    artifact: { target: 'artifactDir', parse: (v) => v },
    host: { target: 'host', parse: (v) => v },
    port: { target: 'port', parse: ServeArgsParser.parseNum },
    mode: { target: 'mode', parse: (v) => v },
    lmhead: { target: 'lmhead', parse: (v) => v },
    'max-ctx': { target: 'maxCtx', parse: ServeArgsParser.parseNum },
    'prefill-b': { target: 'prefillB', parse: ServeArgsParser.parseNum },
    'prefix-cache': { target: 'prefixCache', parse: ServeArgsParser.parseNum },
    'prewarm-effort': { target: 'prewarmEffort', parse: (v) => v },
    model: { target: 'modelNameOverride', parse: (v) => v },
  };

  static parsePartial(argv: readonly string[]): Partial<ServeConfig> {
    const raw: Record<string, unknown> = {};
    for (let index = 0; index < argv.length; index += 1) {
      const token = argv[index] ?? '';
      if (!token.startsWith('--')) {
        throw new Error(`Unexpected positional argument: ${token}`);
      }
      const eqIndex = token.indexOf('=');
      if (eqIndex > 2) {
        const key = token.slice(2, eqIndex);
        if (key === 'set') {
          addSetOption(raw, token.slice(eqIndex + 1));
          continue;
        }
        const spec = ServeArgsParser.SPECS[key];
        if (!spec) {
          throw new Error(`Unknown option --${key}`);
        }
        raw[spec.target] = spec.parse(token.slice(eqIndex + 1), key);
        continue;
      }
      const key = token.slice(2);
      if (key === 'set') {
        const next = argv[index + 1];
        if (!next) {
          throw new Error('Missing value for option --set');
        }
        addSetOption(raw, next);
        index += 1;
        continue;
      }
      const boolTarget = ServeArgsParser.BOOLEAN_TARGETS[key];
      if (boolTarget) {
        raw[boolTarget] = true;
        continue;
      }
      const spec = ServeArgsParser.SPECS[key];
      const next = argv[index + 1];
      if (!spec) {
        throw new Error(`Unknown option --${key}`);
      }
      if (!next || next.startsWith('--')) {
        throw new Error(`Missing value for option --${key}`);
      }
      raw[spec.target] = spec.parse(next, key);
      index += 1;
    }
    return raw as Partial<ServeConfig>;
  }

  static parse(argv: readonly string[]): ServeConfig {
    return ServeConfigSchema.parse(ServeArgsParser.parsePartial(argv));
  }
}
