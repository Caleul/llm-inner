# Measurements — Metal inference engine

Apple M3 Max, 30-core GPU, 36 GB unified memory, macOS. The engine is a decoder-only transformer runtime with a hybrid DeltaNet/full-attention stack, speculative decoding (MTP + prompt lookup), exact INT8 lm_head, prefix cache, and Metal kernels. Sources: `engine.h`, `engine.c`, `engine_metal.m`.

## Timings (clean-ish windows; machine load varied)

| Scenario | Result |
|---|---|
| Decode base B=1, short context | 16.2–16.5 tok/s |
| Decode hybrid (MTP+PLD), short context | 32.9 tok/s (28.7 EN / 31.2 PT / 40.9 Python) |
| Decode external draft, short context | 28.6 tok/s (42.9 Python) |
| Prefill 64 tokens | ~142 tok/s |
| Prefill 1024 tokens | ~120–158 tok/s |
| Profile B=256 / B=512 | 155–165 / 173 tok/s |
| RSS | 15.0–15.8 GB |
| Cold load | 4.1 s (shader cache) to 11–21 s (cold page-in) |

## Per-step component profile (hybrid, ms)

| Context | B | LUT4b | FlashAttn | DeltaNet | Norms/Swi | ExactLM8 | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k | 1 | 50.9 | 24.3 | 2.6 | 1.7 | 4.7 | 84.1 |
| 2k | 4 | 106.1 | 51.7 | 6.2 | 2.9 | 6.8 | 173.6 |
| 4k | 1 | 51.3 | 50.7 | 2.7 | 1.9 | 4.6 | 111.1 |
| 4k | 4 | 95.6 | 118.9 | 4.3 | 3.3 | 5.8 | 228.0 |
| 8k | 1 | 53.8 | 93.9 | 2.6 | 1.5 | 5.3 | 157.0 |
| 8k | 4 | 64.3 | 160.5 | 3.1 | 1.6 | 5.0 | 234.6 |
| 8k | 8 | 117.9 | 288.8 | 4.3 | 1.8 | 5.2 | 418.0 |
| 16k | 1 | 50.6 | 181.3 | 2.6 | 1.4 | 4.7 | 240.6 |
| 16k | 8 | 112.0 | 643.6 | 4.9 | 2.0 | 4.6 | 767.0 |

## Roofline / dispatch facts

- Weights read per decode step: ~14.3 GB.
- LUT4b at 2k/B=1: 50.9 ms → ~281 GB/s (~94% of ~300 GB/s theoretical).
- B=1 weight-read ceiling: ~47.7 ms/token → ~21 tok/s.
- Base decode is near that ceiling; 3-bit/2-bit paths were tested and failed quality gates.
- Trace: 419 dispatches/token (hybrid), GPU 97.8% of wall, CPU encode+host ~1.4%.
- Prefill SB512 GEMM: 7.45–8.11 TFLOPS at B=256/512. On this 30-core GPU the estimated FP32 peak is ~10.6 TFLOPS, so efficiency is ~70–76% (the ~14 TFLOPS figure is the 40-core part).
- A 64×128/256-thread tile measured +88% in a synthetic GEMM microbenchmark, but integration into the engine was 3.3% slower for 1024-token prefill.
- Context 8k: KV 604 MB; Delta state 373 MB; prefix snapshot 729 MB/slot. At 16k: snapshot 1.3 GB/slot.
- Attention split-K prototype: at 16k component profile, FlashAttn 181.3→47.0 ms (B=1) and 643.6→300.5 ms (B=8); e2e hybrid at 8k/B≈3.5 was slower, and e2e base B=1 at 8k was +33%.
- Shader cache reduces shader setup 0.24→0.01 s; total load still dominated by 15 GB page-in.
- Source sizes: `engine.h` ~60 KB, `engine.c` ~117 KB (3.1k lines), `engine_metal.m` ~620 KB (13.5k lines), 81 pipelines, 64 dispatch sites.

## Already tested and rejected (avoid repeating unless you have a new mechanism)

- 512-thread/16-SG MMA tile, codebook in threadgroup/shuffle, direct store/padding, double buffering/async copy, FP16 accumulation, fused epilogue for B>16.
- 3-bit MLP, GPTQ/AWQ q3, 2-bit, Hadamard, product quantization, low-rank.
- Live KV INT8 (top-1 98.96% < 99%); live DeltaNet FP16/INT8 (latency-bound); lm_head branch-and-bound; q6/q5 lm_head as default (q6 top-1 98.78% < 99.5%).
- Wide-tree B≥6 on this GPU, cross-layer collapse, vertical megablock, radix-tree prefix sharing.
- ICB/persistent kernels: CPU is <1% of wall.

## Constraints

- Default path must stay bit-exact/lossless; lossy variants may be proposed separately with a quality gate.
- No retraining, no external libraries, no change to model weights; packing/toolchain changes are allowed.
- Target is single-machine Metal; memory is 36 GB.
