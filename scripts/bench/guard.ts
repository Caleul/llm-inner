/**
 * Concurrency guard for GPU benchmarks.
 *
 * Any `bin/engine` or `engine-tests` process other than the one this harness
 * spawns makes decode timings useless (contention on the unified memory / GPU).
 * Every engine invocation goes through `assertNoConcurrentEngines`.
 */

const ENGINE_PATTERN = 'bin/engine|engine-tests';
const ENGINE_COMMAND = /^(?:\S*\/)?bin\/engine(?:-tests)?(?:\s|$)/;

export interface ConcurrentEngine {
  readonly pid: number;
  readonly command: string;
}

function pgrep(): ConcurrentEngine[] {
  const result = Bun.spawnSync(['pgrep', '-fl', ENGINE_PATTERN], {
    stdout: 'pipe',
    stderr: 'ignore',
  });
  if (result.exitCode !== 0) {
    return [];
  }
  const text = result.stdout.toString().trim();
  if (!text) {
    return [];
  }
  return text
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const space = line.indexOf(' ');
      const pid = Number.parseInt(space < 0 ? line : line.slice(0, space), 10);
      return { pid, command: space < 0 ? '' : line.slice(space + 1) };
    })
    .filter((entry) => Number.isFinite(entry.pid))
    .filter((entry) => ENGINE_COMMAND.test(entry.command));
}

/**
 * Returns the list of engine processes that are not this harness or its
 * ancestors. `pgrep -f` can match a shell whose command line mentions the
 * pattern, so the caller's own pid chain is excluded.
 */
export function findConcurrentEngines(extraPids: readonly number[] = []): ConcurrentEngine[] {
  const ignored = new Set<number>([process.pid, process.ppid, ...extraPids]);
  return pgrep().filter((entry) => !ignored.has(entry.pid));
}

export function assertNoConcurrentEngines(
  context: string,
  extraPids: readonly number[] = [],
): void {
  for (let attempt = 0; attempt < 5; attempt++) {
    const found = findConcurrentEngines(extraPids);
    if (found.length === 0) {
      return;
    }
    if (attempt < 4) {
      Bun.sleepSync(100);
    }
  }
  const found = findConcurrentEngines(extraPids);
  const details = found.map((entry) => `  pid ${entry.pid}: ${entry.command}`).join('\n');
  throw new Error(
    `Concurrent engine detected before ${context}. Benchmarks require exclusive GPU use.\n${details}\n` +
      'Stop the other engine/engine-tests process and rerun.',
  );
}

export function formatGuardResult(): { pattern: string; active: ConcurrentEngine[]; ok: boolean } {
  const active = findConcurrentEngines();
  return { pattern: ENGINE_PATTERN, active, ok: active.length === 0 };
}
