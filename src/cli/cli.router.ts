import { exit } from 'node:process';

export class CliRouter {
  private static readonly REGISTRY: Record<string, Record<string, string[]>> = {
    compiler: {
      inspect: ['bun', 'run', 'src/cli/commands/inspect.main.ts'],
      compile: ['bun', 'run', 'src/cli/commands/compile.main.ts'],
      build: ['bun', 'run', 'src/cli/commands/build.main.ts'],
      run: ['bun', 'run', 'src/cli/commands/run.main.ts'],
      prompt: ['bun', 'run', 'src/cli/commands/prompt.main.ts'],
      serve: ['bun', 'run', 'src/cli/commands/serve.main.ts'],
      weights: ['bun', 'run', 'src/cli/commands/weights.main.ts'],
    },
  };

  static async run([app, command, ...args]: string[]): Promise<number> {
    const base = app && command ? CliRouter.REGISTRY[app]?.[command] : undefined;
    if (!base) {
      const known = Object.entries(CliRouter.REGISTRY).flatMap(([name, commands]) =>
        Object.keys(commands).map((item) => `${name} ${item}`),
      );
      process.stderr.write(
        `Usage: bun run app <app> <command> [args]\nKnown: ${known.join(', ')}\n`,
      );
      return 1;
    }
    return Bun.spawn([...base, ...args], { stdio: ['inherit', 'inherit', 'inherit'] }).exited;
  }
}

exit(await CliRouter.run(process.argv.slice(2)));
