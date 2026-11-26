import 'reflect-metadata';
import { resolve } from 'node:path';
import { exit } from 'node:process';
import { ToolProtocolRegistry } from '@runtime/protocols/tool-protocol.registry';
import { ChatTemplateRegistry } from '@runtime/templates/chat-template.registry';
import { TokenizerLoader } from '@runtime/tokenizer/tokenizer.loader';
import { ArtifactManifestLoader } from '@runtime/worker/artifact-manifest.loader';

interface PromptCliArgs {
  artifactDir: string;
  prompt: string;
  maxTokens: number;
  temperature: number;
  mlock: boolean;
  thinking: boolean;
}

function parsePromptArgs(argv: readonly string[]): PromptCliArgs {
  let artifactDir = '';
  let maxTokens = 256;
  let temperature = 0;
  let mlock = false;
  let thinking = false;
  const positional: string[] = [];

  for (let i = 0; i < argv.length; i += 1) {
    const tok = argv[i] ?? '';
    if (tok === '--mlock') {
      mlock = true;
    } else if (tok === '--thinking') {
      thinking = true;
    } else if (tok.startsWith('--artifact=')) {
      artifactDir = tok.slice(11);
    } else if (tok === '--artifact' && argv[i + 1]) {
      artifactDir = argv[++i] ?? artifactDir;
    } else if (tok.startsWith('--gen=')) {
      maxTokens = Number(tok.slice(6));
    } else if (tok.startsWith('--max-tokens=')) {
      maxTokens = Number(tok.slice(13));
    } else if (tok.startsWith('--temp=')) {
      temperature = Number(tok.slice(7));
    } else if (!tok.startsWith('--')) {
      positional.push(tok);
    } else {
      throw new Error(`Unknown option: ${tok}`);
    }
  }
  const prompt = positional.join(' ').trim();
  if (!artifactDir || !prompt) {
    throw new Error(
      'Usage: bun run app compiler prompt --artifact <dir> [--mlock] [--gen=256] [--temp=0] "<prompt>"',
    );
  }
  return { artifactDir, prompt, maxTokens, temperature, mlock, thinking };
}

async function main(): Promise<void> {
  const args = parsePromptArgs(process.argv.slice(2));
  const manifest = ArtifactManifestLoader.load(args.artifactDir);
  const tokenizer = TokenizerLoader.loadFromArtifact(manifest);
  const template = ChatTemplateRegistry.get(manifest.chat.format);
  const protocol = ToolProtocolRegistry.get(manifest.chat.toolProtocol);
  const parts = template.formatParts(
    [{ role: 'user', content: args.prompt }],
    args.thinking,
    undefined,
    protocol,
  );
  const tokenIds = tokenizer.encodeParts(parts);
  const weightsPath = manifest.paths.weightsBundle ?? manifest.paths.weightsDir;
  const engineArgs = [
    resolve(manifest.paths.engineBinary),
    `--weights=${resolve(weightsPath)}`,
    `--prompt-ids=${tokenIds.join(',')}`,
    `--stop-ids=${manifest.spec.eosTokenIds.join(',')}`,
    `--gen=${args.maxTokens}`,
    `--temp=${args.temperature}`,
    ...(args.mlock ? ['--mlock'] : []),
  ];
  const code = await Bun.spawn(engineArgs, { stdio: ['inherit', 'inherit', 'inherit'] }).exited;
  exit(code);
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  exit(1);
});
