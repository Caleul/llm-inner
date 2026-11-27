# ADR 003 — `WeightPlan` → `LayerPlan` → `LayerLayout` → `QuantCodec`

**Status:** accepted (F3), extended by F7 (Llama).

## Context

Packing used Qwen-specific names and hand-written offsets. A new architecture
would silently mis-bind tensors.

## Decision

1. `ModelProfile.buildWeightPlan(spec, index)` maps semantic roles
   (`attn.q`, `mlp.gate`, `inputNorm`, ...) to checkpoint tensor names and shapes.
2. A `LayerPlan` lists fixed float tensors, matrices, ops and the layer kind.
3. `LayerLayout` is derived from the plan (`layer-layout.from-plan.ts`) and
   emitted into `engine.h` as `MODEL_LAYER_LAYOUTS`; the writer validates the
   encoded byte count with `assertLayerBytes`.
4. Missing tensors that are mathematically neutral are allowed as
   `synthetic: 'ones'` (Llama has no Q/K RMSNorm; the Metal kernel always applies
   one, so the packer writes ones). Missing real tensors fail with role + expected
   name.
5. `QuantCodec` owns encode/decode. Layer matrices use `sb512_q4`; `lm_head`
   uses exact INT8 (`LM81`); embedding uses b8/f16/QPack. `validateQuantPlan`
   rejects codecs a backend cannot run before emission.

## Consequences

- Qwen layer bytes remain identical (`diffBytes=0`).
- Llama packs through the same plan/packer (`--qkNorm=false` synthesizes ones).
- `quant-codec.registry.ts` is the single place to add a codec; the runtime
  loader still validates the codec id in the generated header.

## Alternatives rejected

- Per-family packers: duplicated offsets and no fail-fast shape validation.
- Storing offsets only in C: impossible to validate from TypeScript.
