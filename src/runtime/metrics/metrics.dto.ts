import { WorkerDoneEvent } from '../dtos/worker-protocol.dto';

export interface ProcessStatsDto {
  readonly rssGB: number;
  readonly cpuPct: number;
}

export interface EngineMetricsDto {
  readonly pid: number | null;
  readonly model: string;
  readonly mode: string;
  readonly lmhead: string;
  readonly maxCtx: number;
  readonly prefillB: number;
  readonly mlock: boolean;
  readonly lockedGB: number;
  readonly residency: string;
  readonly weights: string;
  readonly rssGB: number;
  readonly cpuPct: number;
  readonly loadSec: number;
}

export interface GpuMetricsDto {
  readonly model: string;
  readonly utilizationPct: number;
  readonly rendererPct: number;
  readonly tilerPct: number;
  readonly allocMemGB: number;
  readonly inUseMemGB: number;
}

export interface SystemMetricsDto {
  readonly totalGB: number;
  readonly usedGB: number;
  readonly wiredGB: number;
  readonly compressorGB: number;
  readonly swapUsedGB: number;
  readonly swapTotalGB: number;
  readonly loadAvg1m: number;
  readonly cpuCores: number;
}

export interface LiveMetricsSnapshot {
  readonly timestamp: number;
  readonly engine: EngineMetricsDto;
  readonly gpu: GpuMetricsDto;
  readonly system: SystemMetricsDto;
  readonly lastGeneration: WorkerDoneEvent | null;
}
