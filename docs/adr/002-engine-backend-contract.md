# ADR 002 — `EngineState` / `BackendOps` contract

**Status:** accepted (F2).

## Context

The Metal engine owned tokenization, sampling, prefix cache and model state.
CUDA was a separate engine, so behavior and bugs diverged.

## Decision

`engine.h` defines a pure C ABI:

- `EngineState`: config, ops table, backend pointer, tokenizer/effort vectors,
  live token history, prefix cache and trace counters.
- `BackendOps`: `init`, `load_weights`, `alloc`, `tokenize`, `prefill`,
  `forward_tree`, `mtp_draft`, `commit_delta`, prefix save/restore, profile,
  serve and draft hooks, plus `supports_*` flags.
- `LayerLayout` is generated from the weight plan (ADR 003); no backend
  hardcodes `layer_XX.bin` offsets.

The core calls only these ops. A backend that cannot implement an op returns
`-1` with a message and leaves the corresponding `supports_*` flag at 0; the core
then fails early with an explicit error (`--prefix-cache`, `--serve-stdio`,
non-base modes). CUDA currently reports MTP/tree/prefix/serve/tokenizer as
unsupported.

## Consequences

- `test/native/stub_backend.c` runs the core without a GPU.
- `--mode` is normalized to `base` when `ops->supports_mtp == 0`.
- A new backend implements `BackendOps` + an emitter; no template edits.

## Alternatives rejected

- C++ virtual interfaces: the core must stay C11.
- Function pointers per kernel: too fine-grained and unstable across backends.
