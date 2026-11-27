import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import { BackendRegistry } from '../backends/backend.registry';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ArtifactLayout, ArtifactManifest } from '../ir/artifact-manifest.dto';
import { BackendDescriptor } from '../ir/backend.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { PassPipelineService } from '../passes/pass-pipeline.service';
import { buildQuantPlan, validateQuantPlan } from '../weights/quant/quant-plan';
import { writeAssets } from './artifact-assets';
import { removeObsoleteArtifactFiles } from './artifact-cleanup';
import { ArtifactManifestFactory } from './artifact-manifest.factory';
import { emitEngineSources } from './artifact-source-writer';

export interface EmitArtifactInput {
  readonly checkpoint: InspectedCheckpoint;
  readonly profileId: string;
  readonly certified: boolean;
  readonly spec: ModelSpec;
  readonly artifactDir: string;
  readonly backend?: BackendDescriptor;
  /** F1-T07: single = engine.m/engine.cu, split = engine.h + engine.c + backend TU. */
  readonly layout?: ArtifactLayout;
  /** F1-T02: ship bin/libllm_draft.dylib and declare it in the manifest. */
  readonly draftLibrary?: boolean;
  /** F7-T02: keep tokenizer/tokenizer.json as an explicit loader fallback. */
  readonly keepTokenizerJson?: boolean;
}

@Injectable()
export class ArtifactCodegenService {
  private static readonly TEMPLATES_DIR = resolve(import.meta.dir, 'templates');

  constructor(
    private readonly backends: BackendRegistry,
    private readonly passes: PassPipelineService,
  ) {}

  emit(input: EmitArtifactInput): ArtifactManifest {
    const backend = input.backend ?? this.backends.resolve().descriptor;
    const layout = input.layout ?? 'split';
    const draftEnabled = (input.draftLibrary ?? false) && backend.id === 'metal';
    if (input.draftLibrary && backend.id !== 'metal') {
      throw new Error(`--draft-lib is only supported by the metal backend (got ${backend.id})`);
    }
    validateQuantPlan(buildQuantPlan(input.spec), backend.id);
    const plan = this.passes.run(input.spec, backend);
    const rootDir = resolve(input.artifactDir);
    const srcDir = join(rootDir, 'src');
    const binDir = join(rootDir, 'bin');
    const weightsBundle = join(rootDir, 'model.weights');
    rmSync(srcDir, { recursive: true, force: true });
    mkdirSync(srcDir, { recursive: true });
    mkdirSync(binDir, { recursive: true });
    removeObsoleteArtifactFiles(rootDir, binDir, draftEnabled);
    const sources = emitEngineSources(
      ArtifactCodegenService.TEMPLATES_DIR,
      srcDir,
      input,
      backend,
      plan,
      layout,
    );
    const draftLibrary = draftEnabled ? join(binDir, 'libllm_draft.dylib') : null;
    const manifest = ArtifactManifestFactory.create({
      rootDir,
      profileId: input.profileId,
      checkpointDir: input.checkpoint.checkpointDir,
      srcDir,
      binDir,
      weightsDir: join(rootDir, 'weights'),
      weightsBundle: existsSync(weightsBundle) ? weightsBundle : null,
      tokenizer: writeAssets(rootDir, input.checkpoint, input.keepTokenizerJson ?? false),
      layout,
      ...sources,
      engineBinary: join(binDir, 'engine'),
      draftLibrary,
      spec: input.spec,
      backend,
      certified: input.certified,
    });
    writeFileSync(join(rootDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
    return manifest;
  }
}
