# ADR 004 — Quality/quantization policy

**Status:** accepted (F3–F8, certified 2026-11-27).

## Context

The project optimizes memory and speed, but generation must stay usable. Some
compression techniques are mathematically lossy or break bit-exactness.

## Decision

- **Default path is lossless vs the packed q4 reference.** `sb512_q4` layers,
  `exact_i8` lm_head, `b8` embedding, FP16 live KV, `fp32`/`fp16` prefix
  snapshots and the same accumulation order across batch sizes.
- **Gates:** exact comparisons require `KL=0`, top-1/top-5 100% and hash
  identity; tight lossy requires `KL mean/p95 ≤1e-5`, top-1 100%, top-5 ≥99.5%;
  generic lossy requires `KL mean ≤0.05`, `KL p95 ≤0.15`, top-1 ≥98%, top-5
  ≥99%, PPL +5%. q6 lm_head/embedding uses `KL<0.01`, top-1 ≥99.5%, PPL +2%.
  KV/state uses `KL<0.03`, top-1 ≥99%. See `scripts/quality/run-gates.ts`,
  `scripts/quality/quant-gates.ts` and `scripts/quality/compare-logits.ts`.
- **Certification requires** parity + KL + hash evidence, the artifact file set,
  and the F8 smoke/perf gates; speed alone is not evidence.
- **GO opt-in:** `qpack_q6/q5/q4` embeddings; Delta FP16 snapshots (KL 3.8e-7),
  KV INT8 snapshots (KL 3.8e-5, top-1 100%); `--flash-gqa2=1 --flash-split=4`
  (KL 3.6e-7, top-1 100%); `qpack_q6` lm_head remains experimental.
- **NO-GO as default:** `qpack_q6` lm_head (top-1 98.78% at 576 positions, below
  the 99.5% q6 gate), `qpack_q5/q4/q3` lm_head (top-1 97.9%/93.8%), 3-bit MLP
  (KL 0.044–0.122), live KV INT8 (top-1 98.96% < 99%), lm_head branch-and-bound
  (100% of lines read), DeltaNet live FP16/INT8 (latency-bound), `wide-tree B≥6`
  on Metal, `cross_layer_collapse`, `vertical_sram_megablock`, radix tree.

## Consequences

Experiments are opt-in and validated per backend (ADR 005). A NO-GO result is a
valid deliverable with measurements; it is not silently enabled “for speed”.
The official artifacts keep only the certified defaults; rebuilding them must
preserve `model.weights` and the documented hashes.
