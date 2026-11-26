# llm-inner

Compilador agnóstico a modelo (TypeScript / NestJS) que inspeciona checkpoints Hugging Face (`config.json` + `tokenizer.json`), constrói uma IR de configuração (`ModelSpec`), aplica passes matriciais configuráveis e gera artefatos autocontidos em `artifacts/<modelo>/` com runtime nativo (**Metal** ou **CUDA**), biblioteca de draft especulativo (`libllm_draft.dylib`) e servidor HTTP compatível com a API **OpenAI**.

**Perfis suportados:**
- [`Qwen35HybridProfile`](src/compiler/profiles/qwen35-hybrid.profile.ts) — `qwen3_5`, `qwen3_5_text` (DeltaNet + Full Attention + MTP) — **Certificado (`100%` bit-exato)** com `Qwen3.8-27B` e `Qwen3.5-0.8B`.
- [`StandardTransformerProfile`](src/compiler/profiles/standard-transformer.profile.ts) — `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`.

---

## Performance — `Qwen3.8-27B` (`15,0 GB` packed, `100%` bit-exato)

### Medido em Apple M3 Max (`36 GB` / Metal, `300 GB/s`)

| Configuração | Encode / Prefill | Decode (Holdout `3×128`) | RAM (`RSS`) | Observação |
| --- | --- | --- | --- | --- |
| **Original BF16 (HF)** | `0 tok/s` *(OOM)* | `0 tok/s` *(OOM; teto físico `5,85 tok/s`)* | `> 51 GB` | Não cabe em `36 GB` |
| **Compilado — `base` (`B=1`)** | `~42 tok/s` *(pré-WY)* | `16,21 tok/s` (`17,2` `--profile`) | `15,03 GB` | Referência sem especulação |
| **Compilado — `adaptive` (Recomendado)** | **`142,6 tok/s`** (`64` tok) · **`119,7 tok/s`** (`~2K` tok) · **`173,3 tok/s`** (`B=512` `--profile`) | **`32,86 tok/s`** (`28,7` EN · `31,2` PT · `40,9` Python) | `15,03–15,73 GB` | `DeltaNet WY` + `hFusion` + `ExactLM8` + 1-CB `MTP3`/PLD (`2,03×` vs `B=1`) |
| **Compilado — `draft` (`Qwen3.5-0.8B`, `d=3`)** | *(mesmo prefill)* | **`28,59 tok/s`** agreg. · **`42,92 tok/s` Python** *(recorde)* | `15,67 GB` (`+0,64 GB`) | Lossless (`1,76×` vs `B=1`); ideal p/ modelos sem MTP ou pares da mesma geração |

### Projeção Especulativa — NVIDIA A100 / H100 (`80 GB SXM`)

> **Projeção teórica de Roofline** (ainda não medida em GPUs NVIDIA) baseada nos `14,33 GB/passo` e `~51,2 GFLOP/tok` do artefato SB512 + `ExactLM8`.

| Cenário (`Qwen3.8-27B`, `100%` lossless) | M3 Max `36 GB` *(Medido)* | A100 `80 GB SXM` *(Projeção)* | H100 `80 GB SXM` *(Projeção)* |
| --- | --- | --- | --- |
| **Decode `base` (`B=1`)** | `16,2 – 17,2 tok/s` | `~92 – 107 tok/s` | `~152 – 175 tok/s` |
| **Decode `adaptive` / `mtp3` (`B=4`)** | `32,86 tok/s` | `~185 – 220 tok/s` | `~300 – 360 tok/s` |
| **Decode `wide-tree` + Draft alinhado (`B=16..32`)** | *NO-GO* (`B>4` satura ALU) | `~260 – 380 tok/s` | `~450 – 650 tok/s` |
| **Encode / Prefill (`B=256..512`)** | `119,7 – 142,6 tok/s` (`173,3` profile) | `~2.500 – 3.500 tok/s` | `~7.000 – 10.500 tok/s` |
| **VRAM (`maxCtx=8192`)** | `15,7 / 36 GB` | `~16 / 80 GB` | `~16 / 80 GB` |

*Ressalvas para validação CUDA:* capturar `B=1..4` em **CUDA Graphs** (evitar *launch overhead* em passos de `~6 ms`), equilibrar dequant SB512 vs `mma.sync` no prefill e explorar `wide-tree` (`B=16..32`) abaixo do *ridge point* da A100 (`B≈41`) / H100 (`B≈78`).

---

## Notas Técnicas para Devs e Agentes

- **Layout de pesos (`LMW1`):** camadas em **Superblock512 (4-bit)**, `embed` em **INT8 b8 group-64**, `lm_head` em **INT8 exato (`LM81`)** (zero *cluster misses*, `0 ULP` vs FP16), contexto até `16.384` com FlashAttention tiled.
- **O que funciona no Metal (`36 GB`):** `hFusion=1` (`B<=4`), `DeltaNet Chunkwise WY`, prefill `B=64..512` (padrão `256`), `adaptive` 1-CB (`MTP3` + PLD) e `--mode=draft` via `libllm_draft.dylib`.
- **O que é NO-GO no Metal (não reabilitar como padrão):**
  - `wide-tree` com `B >= 6`: M3 Max atinge o *ridge point* em `B ≈ 4–5` (`8,55–9,03 TFLOPS`), degradando `tok/s` real em `-13%` a `-29%` (reservar para CUDA A100/H100).
  - `cross_layer_collapse` (linearização AOT) e `vertical_sram_megablock` (`SiLU` PWL): quebram paridade bit-exata; PWL colapsa em loop degenerativo no Metal (`32 KB` SRAM).
  - Quantização mista 3-bit MLP: economia pequena (`8–15%`) com perda real de lógica/qualidade (`KL 0,044–0,122`).

---

## Arquitetura do Repositório

```text
src/
├── cli/                  # Comandos: inspect, compile, build, weights, run, serve
├── compiler/
│   ├── backends/         # MetalBackend (darwin-arm64) e CudaBackend (A100/H100)
│   ├── frontend/         # Leitura de config.json, tokenizer.json e safetensors
│   ├── ir/               # ModelSpec, ArtifactManifest v2, Tuning, Experiments
│   ├── passes/           # PassPipeline (wide-tree, collapse, megablock)
│   ├── profiles/         # Perfis de arquitetura plugáveis
│   ├── codegen/          # Emissor model_config.h, amálgama Metal/CUDA, plan.json
│   ├── toolchain/        # Clang/Metal (engine + libllm_draft.dylib), NVCC
│   └── weights/          # Empacotadores SB512, Embedding b8, LM81 (standalone e repack)
├── runtime/              # Tokenizer BPE, templates de chat, worker JSONL e servidor OpenAI
└── shared/               # Utilitários compartilhados
artifacts/<modelo>/       # Artefatos gerados (manifest, plan, src, bin, model.weights)
test/unit/                # Testes unitários
```

---

## Uso Rápido (CLI)

### 1. Inspecionar e Compilar

```bash
# Inspecionar checkpoint Hugging Face
bun run app compiler inspect --checkpoint checkpoints/Qwen3.8-27B-original

# Compilar para Apple Silicon (Metal — configuração recomendada, gera bin/engine e bin/libllm_draft.dylib)
bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=metal --wide-tree --max-verify-b=4 --horizontal-fusion=true \
  --build --force

# Gerar fontes CUDA (A100/H100; adicione --build quando nvcc estiver disponível)
bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=cuda --cuda-arch=sm_80 --wide-tree --max-verify-b=16 --horizontal-fusion=true \
  --out-dir=/tmp/qwen3.8-27b-cuda --force
```

### 2. Empacotar Pesos (Standalone de Safetensors)

```bash
bun run app compiler weights \
  --checkpoint checkpoints/Qwen3.5-0.8B \
  --artifact artifacts/qwen3.5-0.8b \
  --all --out-dir=/tmp/qwen08-weights --bundle=artifacts/qwen3.5-0.8b/model.weights
```

### 3. Executar (CLI / Draft / Servidor OpenAI)

```bash
# Decode recomendado (MTP nativo + PLD)
./artifacts/qwen3.8-27b/bin/engine \
  --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=adaptive --lmhead=exact_i8 --prefill-b=256 --gen=128

# Decode lossless com modelo Draft nativo (libllm_draft.dylib)
./artifacts/qwen3.8-27b/bin/engine \
  --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=draft --draft-artifact=artifacts/qwen3.5-0.8b --draft-d=3 --gen=128

# Servidor OpenAI-compatible (GET /health, /v1/models; POST /v1/chat/completions, /v1/completions)
bun run app compiler serve \
  --artifact artifacts/qwen3.8-27b --host=127.0.0.1 --port=8080 --max-ctx=8192 --prefill-b=256
```

### 4. Validação do Repositório

```bash
bun run typecheck
bun run test
bun run src/cli/line-rules.check.ts
bunx biome check src test
```
