import { copyFileSync, existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { Injectable } from '@nestjs/common';
import { BackendRegistry } from '../backends/backend.registry';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ArtifactManifest } from '../ir/artifact-manifest.dto';
import { BackendDescriptor } from '../ir/backend.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { TokenizerSpec } from '../ir/tokenizer-spec.dto';
import { PassPipelineService } from '../passes/pass-pipeline.service';
import { ArtifactAmalgamator } from './artifact-amalgamator';
import { ArtifactManifestFactory } from './artifact-manifest.factory';

export interface EmitArtifactInput {
  readonly checkpoint: InspectedCheckpoint;
  readonly profileId: string;
  readonly certified: boolean;
  readonly spec: ModelSpec;
  readonly artifactDir: string;
  readonly backend?: BackendDescriptor;
}

@Injectable()
export class ArtifactCodegenService {
  private static readonly TEMPLATES_DIR = resolve(import.meta.dir, 'templates');

  constructor(
    private readonly backends: BackendRegistry,
    private readonly passes: PassPipelineService,
  ) {}

  private writeAssets(rootDir: string, input: EmitArtifactInput) {
    const tokenizerPath = join(rootDir, 'tokenizer', 'tokenizer.json');
    const tokenizerSpecPath = join(rootDir, 'tokenizer', 'spec.json');
    mkdirSync(join(rootDir, 'tokenizer'), { recursive: true });
    if (!existsSync(input.checkpoint.tokenizerPath)) {
      throw new Error(`Missing tokenizer.json: ${input.checkpoint.tokenizerPath}`);
    }
    copyFileSync(input.checkpoint.tokenizerPath, tokenizerPath);
    const tokenizerSpec: TokenizerSpec = input.spec.tokenizer;
    writeFileSync(tokenizerSpecPath, `${JSON.stringify(tokenizerSpec, null, 2)}\n`);
    const chatTemplatePath = join(rootDir, 'chat', 'template.json');
    mkdirSync(join(rootDir, 'chat'), { recursive: true });
    const chat = { format: input.spec.chatTemplate, toolProtocol: input.spec.toolProtocol };
    writeFileSync(chatTemplatePath, `${JSON.stringify(chat, null, 2)}\n`);
    const chatSrc = join(input.checkpoint.checkpointDir, 'chat_template.jinja');
    const chatSourcePath = existsSync(chatSrc) ? join(rootDir, 'chat', 'template.jinja') : null;
    if (chatSourcePath) {
      copyFileSync(chatSrc, chatSourcePath);
    }
    return { tokenizerPath, tokenizerSpecPath, chatTemplatePath, chatSourcePath };
  }

  emit(input: EmitArtifactInput): ArtifactManifest {
    const backend = input.backend ?? this.backends.resolve().descriptor;
    const plan = this.passes.run(input.spec, backend);
    const rootDir = resolve(input.artifactDir);
    const srcDir = join(rootDir, 'src');
    const binDir = join(rootDir, 'bin');
    const weightsBundle = join(rootDir, 'model.weights');
    const engineSource = join(srcDir, backend.id === 'cuda' ? 'engine.cu' : 'engine.m');
    const repackSource = join(srcDir, 'repack.c');
    rmSync(srcDir, { recursive: true, force: true });
    mkdirSync(srcDir, { recursive: true });
    mkdirSync(binDir, { recursive: true });
    const tpl = ArtifactCodegenService.TEMPLATES_DIR;
    const engineBody = ArtifactAmalgamator.buildEngineSource(tpl, input.spec, backend.id, plan);
    writeFileSync(engineSource, engineBody);
    writeFileSync(repackSource, ArtifactAmalgamator.buildRepackSource(tpl, input.spec, plan));
    writeFileSync(join(rootDir, 'plan.json'), `${JSON.stringify(plan, null, 2)}\n`);
    if (backend.id === 'metal') {
      copyFileSync(join(tpl, 'tests', 'engine_tests.m'), join(srcDir, 'engine_tests.m'));
    }
    const manifest = ArtifactManifestFactory.create({
      rootDir,
      profileId: input.profileId,
      checkpointDir: input.checkpoint.checkpointDir,
      srcDir,
      binDir,
      weightsDir: join(rootDir, 'weights'),
      weightsBundle: existsSync(weightsBundle) ? weightsBundle : null,
      ...this.writeAssets(rootDir, input),
      engineSource,
      repackSource,
      engineBinary: join(binDir, 'engine'),
      repackBinary: join(binDir, 'repack'),
      spec: input.spec,
      backend,
      certified: input.certified,
    });
    writeFileSync(join(rootDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
    return manifest;
  }
}
