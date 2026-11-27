# ADR 005 — Backend registry, supported ops and experiments

**Status:** accepted (F7-T03/T05).

## Context

`ArtifactAmalgamator` chose Metal/CUDA with an `if`, and manifests could claim
experiments a backend did not actually implement (e.g. `--collapse` on Metal,
`wide-tree B≥6` on Metal).

## Decision

- `BackendEmitter` (`id`, `platformFile`, `compilerArgs`, `sourceParts`,
  `supportedOps`, `supportedExperiments`, emit methods) is resolved by
  `BackendEmitterRegistry`. Adding a backend means registering an emitter, not
  editing the amalgamator.
- `BackendDescriptor` declares `kernelPlan`, `supportedOps`,
  `supportedExperiments` and `limits`. Manifests serialize this descriptor, so
  they cannot advertise unsupported ops.
- `validateBackendSupport(spec, backend)` runs inside `PassPipelineService`:
  - missing required architecture op → compile error;
  - unsupported experiment → compile error;
  - `wide-tree` above `limits.wideTreeMaxVerifyBatch` → compile error
    (Metal limit is 4; B≥6 is NO-GO);
  - MTP compiled on a backend with `mtp=false` → warning (base mode still works).

## Matrix

| feature                                            | Metal    | CUDA                 |
| -------------------------------------------------- | -------- | -------------------- |
| rmsnorm/sb512/swiglu/rope/flash attention          | yes      | yes                  |
| Gated DeltaNet                                     | yes      | yes                  |
| MTP / tree / draft                                 | yes      | no (`NOT_SUPPORTED`) |
| prefix cache / serve / native tokenizer            | yes      | no (`NOT_SUPPORTED`) |
| `wide_tree_supermatrix`                            | B≤4 only | yes                  |
| `horizontal_fusion`                                | yes      | yes                  |
| `cross_layer_collapse` / `vertical_sram_megablock` | no       | yes                  |

## Consequences

`--collapse`, `--megablock` and `--wide-tree --max-verify-b>=6` fail early on
Metal with a clear message. CUDA keeps the experimental kernels and is validated
by static syntax/contract checks until a GPU run is available.
