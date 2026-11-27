# Architecture Decision Records

Short records of decisions that shaped the compiler/runtime. They describe the
current contract; evidence and measurements live in `.agents/evidences-2/`.

| ADR                                           | Decision                                                  |
| --------------------------------------------- | --------------------------------------------------------- |
| [001](001-artifact-layout.md)                 | Artifact layout: single vs split (3 TUs)                  |
| [002](002-engine-backend-contract.md)         | `EngineState` / `BackendOps` C ABI                        |
| [003](003-weight-plan-layer-layout.md)        | `WeightPlan` → `LayerPlan` → `LayerLayout` → `QuantCodec` |
| [004](004-quality-and-quantization.md)        | Quality gates and quantization policy                     |
| [005](005-backend-support-and-experiments.md) | Backend registry, supported ops and experiments           |
