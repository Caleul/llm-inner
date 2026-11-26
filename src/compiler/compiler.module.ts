import { Module } from '@nestjs/common';
import { BackendRegistry } from './backends/backend.registry';
import { CudaBackend } from './backends/cuda.backend';
import { MetalBackend } from './backends/metal.backend';
import { ArtifactCodegenService } from './codegen/artifact-codegen.service';
import { CheckpointInspectorService } from './frontend/checkpoint-inspector.service';
import { SafetensorsIndexService } from './frontend/safetensors-index.service';
import { BackendContract } from './ir/backend.contract';
import { CrossLayerCollapsePass } from './passes/cross-layer-collapse.pass';
import { PassPipelineService } from './passes/pass-pipeline.service';
import { VerticalSramMegablockPass } from './passes/vertical-sram-megablock.pass';
import { WideTreeSupermatrixPass } from './passes/wide-tree-supermatrix.pass';
import { ProfileRegistry } from './profiles/profile.registry';
import { Qwen35HybridProfile } from './profiles/qwen35-hybrid.profile';
import { StandardTransformerProfile } from './profiles/standard-transformer.profile';
import { ClangMetalAdapter } from './toolchain/clang-metal.adapter';
import { NvccCudaAdapter } from './toolchain/nvcc-cuda.adapter';
import { ToolchainContract } from './toolchain/toolchain.contract';
import { ToolchainRegistry } from './toolchain/toolchain.registry';

@Module({
  providers: [
    CheckpointInspectorService,
    SafetensorsIndexService,
    Qwen35HybridProfile,
    StandardTransformerProfile,
    ProfileRegistry,
    MetalBackend,
    CudaBackend,
    BackendRegistry,
    { provide: BackendContract, useExisting: MetalBackend },
    ClangMetalAdapter,
    NvccCudaAdapter,
    { provide: ToolchainContract, useExisting: ClangMetalAdapter },
    ToolchainRegistry,
    CrossLayerCollapsePass,
    VerticalSramMegablockPass,
    WideTreeSupermatrixPass,
    PassPipelineService,
    ArtifactCodegenService,
  ],
  exports: [
    CheckpointInspectorService,
    SafetensorsIndexService,
    ProfileRegistry,
    ArtifactCodegenService,
    BackendContract,
    BackendRegistry,
    PassPipelineService,
    ToolchainContract,
    ToolchainRegistry,
  ],
})
export class CompilerModule {}
