import os from 'node:os';

export interface PowerState {
  readonly source: string;
  readonly ac: boolean;
  readonly batteryPercent: number | null;
  readonly raw: string;
}

export interface MachineInfo {
  readonly model: string;
  readonly chip: string;
  readonly cores: number;
  readonly memoryBytes: number;
  readonly platform: string;
  readonly release: string;
  readonly arch: string;
  readonly osVersion: string;
  readonly loadAverage: readonly number[];
  readonly power: PowerState;
  readonly thermal: string;
  readonly timestamp: string;
}

function capture(command: readonly string[]): string {
  const result = Bun.spawnSync([...command], { stdout: 'pipe', stderr: 'ignore' });
  return result.exitCode === 0 ? result.stdout.toString().trim() : '';
}

function sysctl(name: string): string {
  return capture(['sysctl', '-n', name]);
}

export function collectMachineInfo(): MachineInfo {
  const rawPower = capture(['pmset', '-g', 'batt']);
  const batteryMatch = /(\d+)%/.exec(rawPower);
  const model = sysctl('hw.model') || 'unknown';
  const chip = sysctl('machdep.cpu.brand_string') || os.cpus()[0]?.model || 'unknown';
  return {
    model,
    chip,
    cores: os.cpus().length,
    memoryBytes: os.totalmem(),
    platform: os.platform(),
    release: os.release(),
    arch: os.arch(),
    osVersion: capture(['sw_vers', '-productVersion']) || os.version(),
    loadAverage: os.loadavg(),
    power: {
      source: /AC Power/.test(rawPower) ? 'AC' : 'battery',
      ac: /AC Power/.test(rawPower),
      batteryPercent: batteryMatch ? Number.parseInt(batteryMatch[1] ?? '', 10) : null,
      raw: rawPower,
    },
    thermal: capture(['pmset', '-g', 'therm']),
    timestamp: new Date().toISOString(),
  };
}

export interface GitInfo {
  readonly commit: string;
  readonly commitShort: string;
  readonly dirty: boolean;
  readonly status: string;
}

export function collectGitInfo(root: string): GitInfo {
  const run = (args: readonly string[]): string => {
    const result = Bun.spawnSync(['git', ...args], {
      cwd: root,
      stdout: 'pipe',
      stderr: 'ignore',
    });
    return result.exitCode === 0 ? result.stdout.toString().trim() : '';
  };
  const commit = run(['rev-parse', 'HEAD']) || 'unknown';
  const status = run(['status', '--porcelain']);
  return {
    commit,
    commitShort: commit.slice(0, 9),
    dirty: status.length > 0,
    status,
  };
}
