# ADR 001 — Artifact layout: single vs split

**Status:** accepted (F1), extended by F7.

## Context

The first engine was one amalgamated Objective-C file. It was easy to ship but
hard to compile against non-Metal backends, hard to syntax-check as C11, and
made every backend edit touch one huge file.

## Decision

`compiler compile` defaults to `--layout=split`:

- `src/engine.h` — generated model config (`#define`), portable ABI and
  `LayerLayout` tables.
- `src/engine.c` — portable C11 core: CLI, sampler, prefix policy,
  `engine_generate`, asset loading.
- `src/engine_metal.m` — Metal/Objective-C backend and CLI glue.
- `src/engine_cuda.cu` — CUDA backend for `--backend=cuda`.

`--layout=single` keeps `engine.m` / `engine.cu` for debugging and preserves the
old amalgamation. Both layouts must produce the same token hash; F1/F6 validated
`0x4710351a` / `0xaf236237` on the 27B split artifact.

## Consequences

- The core compiles with `cc -std=c11` and no Metal/Foundation (`scripts/native/core-contract.ts`).
- Backends are replaceable through the `BackendEmitter` registry (ADR 005).
- The artifact has one binary (`bin/engine`); the optional draft library is the
  only extra binary, only with `--draft-lib`.

## Alternatives rejected

- Always single-file: blocks portable C checks and per-backend compilation.
- Many small files: the engine has no build system on the target; 3 TUs are the
  smallest useful split.
