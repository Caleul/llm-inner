/** F3-T01: validate WeightPlan/LayerPlan against Qwen artifacts and a Llama fixture. */
import 'reflect-metadata';
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { NestFactory } from '@nestjs/core';
import { CompilerModule } from '../../src/compiler/compiler.module';
import {
  buildWeightPlan,
  planLayerTensorNames,
} from '../../src/compiler/weights/weight-plan.builder';
import { inspectPlan } from '../../src/compiler/weights/weight-plan.inspect';
import { fixtureIndex, llamaFixtureSpec } from './plan-fixtures';
import { checkQwen } from './plan-qwen-check';

const ROOT = resolve(import.meta.dir, '../..');

function checkLlama(): Record<string, unknown> {
  const spec = llamaFixtureSpec();
  const plan = buildWeightPlan(spec);
  const names = plan.layers.flatMap(planLayerTensorNames).filter(Boolean);
  const qwenOnly = names.filter((name) => name.includes('linear_attn'));
  const all = [...names, plan.embed.tensorName, plan.finalNorm.tensorName, plan.lmHead.tensorName];
  const index = fixtureIndex(all, 'model.layers.0.mlp.gate_proj.weight');
  const roleError = inspectPlan(plan, index).missing.find((issue) => issue.role === 'mlp.gate');
  return {
    layers: plan.layers.length,
    kinds: plan.layers.map((layer) => layer.kind),
    qwenOnlyTensors: qwenOnly,
    missingProbe: roleError ?? null,
    ok:
      plan.layers.every((layer) => layer.kind === 'attention') &&
      qwenOnly.length === 0 &&
      Boolean(roleError?.message.includes('mlp.gate_proj.weight')),
  };
}

async function main(): Promise<void> {
  const app = await NestFactory.createApplicationContext(CompilerModule, { logger: false });
  const report: Record<string, unknown> = { schemaVersion: 1 };
  try {
    report.qwen = checkQwen(app);
  } finally {
    await app.close();
  }
  report.llama = checkLlama();
  const outDir = resolve(ROOT, '.agents/evidences-2/quality/f3-t01-plan');
  mkdirSync(outDir, { recursive: true });
  writeFileSync(resolve(outDir, 'plan-validation.json'), `${JSON.stringify(report, null, 2)}\n`);
  const ok = (report.qwen as { ok: boolean }).ok && (report.llama as { ok: boolean }).ok;
  const body = `# F3-T01 WeightPlan validation\n\n${ok ? 'PASS' : 'FAIL'}\n\n\`\`\`json\n`;
  writeFileSync(
    resolve(outDir, 'plan-validation.md'),
    `${body}${JSON.stringify(report, null, 2)}\n\`\`\`\n`,
  );
  process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  if (!ok) {
    process.exit(1);
  }
}

main().catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
});
