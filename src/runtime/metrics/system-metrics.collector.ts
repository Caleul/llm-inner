import { cpus, loadavg, totalmem } from 'node:os';
import { WorkerDoneEvent, WorkerReadyEvent } from '../dtos/worker-protocol.dto';
import {
  GpuMetricsDto,
  LiveMetricsSnapshot,
  ProcessStatsDto,
  SystemMetricsDto,
} from './metrics.dto';

function readCmd(cmd: string[]): string {
  const res = Bun.spawnSync(cmd, { stdout: 'pipe', stderr: 'ignore' });
  return res.exitCode === 0 ? res.stdout.toString('utf8') : '';
}

function matchNum(text: string, re: RegExp, fallback = 0): number {
  const v = Number(text.match(re)?.[1] ?? Number.NaN);
  return Number.isFinite(v) ? v : fallback;
}

export class SystemMetricsCollector {
  private static readProcessStats(pid: number | null): ProcessStatsDto {
    if (!pid) {
      return { rssGB: 0, cpuPct: 0 };
    }
    const [rssRaw = '0', cpuRaw = '0'] = readCmd(['ps', '-o', 'rss=,pcpu=', '-p', String(pid)])
      .trim()
      .split(/\s+/);
    const rssKb = Number(rssRaw);
    const cpuPct = Number(cpuRaw);
    return {
      rssGB: Number.isFinite(rssKb) ? rssKb / 1048576 : 0,
      cpuPct: Number.isFinite(cpuPct) ? cpuPct : 0,
    };
  }

  private static readGpuStats(): GpuMetricsDto {
    const out = readCmd(['ioreg', '-r', '-d', '1', '-c', 'IOAccelerator']);
    const model = out.match(/"model"\s*=\s*"([^"]+)"/)?.[1] ?? 'Apple Silicon GPU';
    const perf = out.split('\n').find((l) => l.includes('PerformanceStatistics')) ?? '';
    return {
      model,
      utilizationPct: matchNum(perf, /"Device Utilization %"=(\d+)/),
      rendererPct: matchNum(perf, /"Renderer Utilization %"=(\d+)/),
      tilerPct: matchNum(perf, /"Tiler Utilization %"=(\d+)/),
      allocMemGB: matchNum(perf, /"Alloc system memory"=(\d+)/) / 1073741824,
      inUseMemGB: matchNum(perf, /"In use system memory"=(\d+)/) / 1073741824,
    };
  }

  private static readSystemStats(): SystemMetricsDto {
    const vm = readCmd(['vm_stat']);
    const pageSz = matchNum(vm, /page size of (\d+) bytes/, 16384);
    const active = matchNum(vm, /Pages active:\s+(\d+)/) * pageSz;
    const wired = matchNum(vm, /Pages wired down:\s+(\d+)/) * pageSz;
    const comp = matchNum(vm, /Pages occupied by compressor:\s+(\d+)/) * pageSz;
    const swap = readCmd(['sysctl', '-n', 'vm.swapusage']);
    const totalGB = totalmem() / 1073741824;
    return {
      totalGB,
      usedGB: Math.min(totalGB, (active + wired + comp) / 1073741824),
      wiredGB: wired / 1073741824,
      compressorGB: comp / 1073741824,
      swapUsedGB: matchNum(swap, /used\s*=\s*([\d.]+)M/) / 1024,
      swapTotalGB: matchNum(swap, /total\s*=\s*([\d.]+)M/) / 1024,
      loadAvg1m: loadavg()[0] ?? 0,
      cpuCores: cpus().length,
    };
  }

  static collect(
    modelName: string,
    pid: number | null,
    ready: WorkerReadyEvent | null,
    lastDone: WorkerDoneEvent | null,
  ): LiveMetricsSnapshot {
    const proc = SystemMetricsCollector.readProcessStats(pid);
    return {
      timestamp: Date.now(),
      engine: {
        pid,
        model: ready?.model ?? modelName,
        mode: ready?.mode ?? 'unknown',
        lmhead: ready?.lmhead ?? 'unknown',
        maxCtx: ready?.maxCtx ?? 0,
        prefillB: ready?.prefillB ?? 0,
        mlock: ready?.mlock ?? false,
        lockedGB: ready?.lockedGB ?? 0,
        residency: ready?.residency ?? 'standard',
        weights: ready?.weights ?? 'dir',
        rssGB: proc.rssGB > 0 ? proc.rssGB : (ready?.rssGB ?? 0),
        cpuPct: proc.cpuPct,
        loadSec: ready?.loadSec ?? 0,
      },
      gpu: SystemMetricsCollector.readGpuStats(),
      system: SystemMetricsCollector.readSystemStats(),
      lastGeneration: lastDone,
    };
  }
}
