# CUDA parity (F7-T04)

The CUDA backend implements the same `BackendOps` C ABI as Metal
(`src/compiler/codegen/templates/cuda/cuda_engine_backend.cu`). It is not a
separate engine.

## Implemented

- `init` / `load_weights` / `alloc` / `shutdown`
- `prefill`: linear chunks of `--prefill-b`, base decode
- `forward_tree`: linear verify chains only (`parent[b] == b-1`)
- `reset_state`, `profile`
- Attention (GQA/RoPE/Q-K RMSNorm, optional output gate), DeltaNet, SB512 GEMM,
  SwiGLU, exact INT8 lm_head

## Declared NOT_SUPPORTED

| op                        | behavior                                                    |
| ------------------------- | ----------------------------------------------------------- |
| `mtp_draft`               | `ERROR: CUDA backend does not support MTP draft yet`        |
| non-linear `forward_tree` | `ERROR: CUDA backend only supports linear verify chains`    |
| MTP/tree verify           | `ERROR: CUDA backend does not support MTP/tree verify yet`  |
| `tokenize`                | `NULL`; core: `--tokenize is not supported by this backend` |
| prefix save/restore       | `NULL`; core rejects `--prefix-cache>0`                     |
| `serve_stdio`             | `NULL`; core rejects `--serve-stdio`                        |
| sampling                  | `supports_sampling=0`; greedy only                          |

`EngineState` normalizes `mode` to `base` when `supports_mtp == 0`, so a Qwen
artifact compiled for CUDA still starts in base mode. Use the TypeScript
tokenizer/server frontend for chat on CUDA.

## Validation on this machine (no GPU/nvcc)

`bun run scripts/cuda/static-check.ts` emits base/collapse/megablock/wide-tree
sources and parses `engine_cuda.cu` with:

```bash
clang++ -x cuda --cuda-host-only -nocudainc -nocudalib \
  -std=c++17 -Itest/native/cuda-stubs -Isrc -fsyntax-only src/engine_cuda.cu
```

The stubs only make syntax/contract checking possible; they do not execute
kernels. Evidence: `.agents/evidences-2/history/f7-t04-cuda/static-check.json`.

## Real run (Linux + NVIDIA)

```bash
CUDA_ARCH=sm_80 bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=cuda --layout=split --build --force \
  --out=/tmp/qwen27-cuda

CUDA_VISIBLE_DEVICES=0 /tmp/qwen27-cuda/bin/engine \
  --weights=/tmp/qwen27-cuda/model.weights \
  --mode=base --lmhead=exact_i8 --gen=32
```

Expected: base prefill/decode tokens; `--mode=mtp3`, `--prefix-cache>0`,
`--serve-stdio` and `--tokenize` fail with the messages above. A GPU smoke must
also compare base tokens against the Metal/CUDA reference before certifying.

## Known gap

CUDA kernels are parameterized by `ATTN_HD`, so they can express Llama
`head_dim=128` in source, but no GPU run exists yet. The static check covers
source syntax and the ops contract only.
