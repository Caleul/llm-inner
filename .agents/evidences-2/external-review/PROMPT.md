You are a senior performance engineer for Apple Silicon and Metal, with deep experience in C/Objective-C inference engines, transformer kernels, quantization, and speculative decoding. I am giving you a generated inference engine as a black box: `engine.h`, `engine.c`, `engine_metal.m`, plus `MEASUREMENTS.md`. Do not assume any project history or access to weights. Analyze the code independently.

## What the code does

It is a decoder-only transformer inference engine for Metal on an Apple M3 Max (30-core GPU, 36 GB unified memory). It supports a hybrid DeltaNet/full-attention stack, prefill and decode, exact INT8 lm_head, speculative decoding with MTP and prompt lookup (PLD/NGram) in one verification tree, prefix cache snapshots, and a binary tokenizer. The default path is bit-exact; correctness matters.

## What is already known

Read `MEASUREMENTS.md` for the full numbers. The short version:

- Decode at short context is near the memory roofline: ~14.3 GB of weights per step, ~281 GB/s measured (~94% of peak), ~21 tok/s theoretical for B=1; base is 16.2–16.5 tok/s, hybrid 32.9 tok/s.
- Attention becomes dominant at long context: 60% of the step at 8k/B=1, 84% at 16k/B=8. LUT4b is the other big component.
- Prefill GEMM is ~70–76% of the estimated 30-core peak (~10.6 TFLOPS). A 64×128 tile was +88% in a microbenchmark but 3.3% slower after integration.
- CPU encode/host is ~1.4% of wall; dispatches are 419/token (hybrid), GPU is 97.8% busy. ICB is not the bottleneck.
- A split-K/GQA attention prototype cut the attention component by 2–4× at 16k in the profiler, but the end-to-end hybrid tree path was slower at 8k/B≈3.5; base B=1 at 8k was +33%.
- Prefix snapshots and q6 embedding are opt-in; compressed snapshots pass quality but are not default. Live KV INT8, 3-bit MLP, lm_head branch-and-bound, wide-tree B≥6, and several kernel variants were tested and failed quality or performance gates.

## Your job

Audit the code and find concrete opportunities to **improve performance, reduce bytes/memory, simplify the implementation, and remove unnecessary work**. Do not just repeat the known no-go list; if you revisit one, explain the new mechanism that would make it work.

Prioritize, but do not limit yourself to:

1. **Attention at long context** — kernel tiling/occupancy, GQA, split-K and reduction, tree masks, KV layout, fusing the merge with the next op, avoiding partial-buffer traffic, selecting strategies by B/context.
2. **Prefill GEMM** — why the 64×128 microbenchmark win did not survive integration, shared-memory layout, bank conflicts, occupancy, epilogue, weight dequant/MMA overlap, tile selection by shape.
3. **Short-context decode** — weight bytes and speculation: better acceptance, depth/PLD tuning, routing between hybrid/draft, reducing passes over weights, packing/quantization alternatives that preserve quality.
4. **Memory and data movement** — unnecessary copies, FP32 where FP16 suffices, buffer reuse, prefix snapshot cost, KV/Delta state layout, residency/prefetch.
5. **Startup and build** — shader/pipeline setup, page-in, dead experimental paths, unnecessary pipelines, code size, compilation.
6. **Correctness and simplification** — redundant state, dead flags, over-generalized kernels, fragile invariants, paths that can be removed without losing capability.

For each finding:

- Point to the exact file/function/line or code pattern.
- Explain the mechanism and why it costs time/bytes.
- Estimate impact (tok/s, ms, MB, or %), confidence, and effort.
- Give a concrete implementation sketch or patch direction.
- Specify the experiment and metric that would validate it, including a guard for bit-exactness/losslessness.
- Separate safe/bit-exact changes from lossy/quality-gated ones.

Challenge assumptions. Look for things the measurements do not show: redundant dispatches, unnecessary synchronization, per-token host work, cache-hostile layouts, oversized buffers, duplicated shader code, fallback paths that silently run the slow kernel, and benchmark artifacts.

## Output format

1. **Code map** — the real execution flow and where the time/bytes go, based only on the code and measurements.
2. **Top opportunities** — ranked table: opportunity, evidence, expected impact, confidence, effort, risk.
3. **Detailed proposals** — one section per opportunity, with code pointers, mechanism, patch sketch, and validation plan.
4. **Quick wins / simplifications** — low-risk changes that reduce code or memory.
5. **Experiments** — a prioritized list of measurements to confirm or reject the hypotheses.
6. **Risks / unknowns** — what you could not verify from the code alone.

Be specific and technical. Do not give generic optimization advice. Do not modify the files; return the analysis and patch sketches. If you need one missing measurement to decide, state the exact command/experiment instead of guessing.
