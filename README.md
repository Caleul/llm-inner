# llm-inner

Compilador agnóstico a modelo (TypeScript / NestJS) que inspeciona checkpoints Hugging Face (`config.json` + `tokenizer.json`), constrói uma IR de configuração (`ModelSpec`), aplica passes matriciais configuráveis e gera artefatos autocontidos em `artifacts/<modelo>/` com runtime nativo (**Metal** ou **CUDA**), biblioteca de draft especulativo (`libllm_draft.dylib`) e servidor HTTP compatível com a API **OpenAI**.

**Perfis suportados:**
- [`Qwen35HybridProfile`](src/compiler/profiles/qwen35-hybrid.profile.ts) — `qwen3_5`, `qwen3_5_text` (DeltaNet + Full Attention + MTP) — **Certificado (`100%` bit-exato)** com `Qwen3.8-27B` e `Qwen3.5-0.8B`.
- [`StandardTransformerProfile`](src/compiler/profiles/standard-transformer.profile.ts) — `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`. O caminho Llama (RoPE/GQA/SwiGLU/RMSNorm + tokenizer/chat Llama3) está validado com o fixture `test/fixtures/llama3-tiny`; o checkpoint real Llama 3.1 8B não está no repositório.

---

## Performance — `Qwen3.8-27B` (`15,0 GB` packed, `100%` bit-exato)

### Medido em Apple M3 Max (`36 GB` / Metal, `300 GB/s`)

| Configuração                                    | Encode / Prefill                                                                                       | Decode (Holdout `3×128`)                                        | RAM (`RSS`)             | Observação                                                                      |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------- |
| **Original BF16 (HF)**                          | `0 tok/s` _(OOM)_                                                                                      | `0 tok/s` _(OOM; teto físico `5,85 tok/s`)_                     | `> 51 GB`               | Não cabe em `36 GB`                                                             |
| **Compilado — `base` (`B=1`)**                  | `~42 tok/s` _(pré-WY)_                                                                                 | `16,21 tok/s` (`17,2` `--profile`)                              | `15,03 GB`              | Referência sem especulação                                                      |
| **Compilado — `adaptive` (Recomendado)**        | **`142,6 tok/s`** (`64` tok) · **`119,7 tok/s`** (`~2K` tok) · **`173,3 tok/s`** (`B=512` `--profile`) | **`32,86 tok/s`** (`28,7` EN · `31,2` PT · `40,9` Python)       | `15,03–15,73 GB`        | `DeltaNet WY` + `hFusion` + `ExactLM8` + 1-CB `MTP3`/PLD (`2,03×` vs `B=1`)     |
| **Compilado — `draft` (`Qwen3.5-0.8B`, `d=3`)** | _(mesmo prefill)_                                                                                      | **`28,59 tok/s`** agreg. · **`42,92 tok/s` Python** _(recorde)_ | `15,67 GB` (`+0,64 GB`) | Lossless (`1,76×` vs `B=1`); ideal p/ modelos sem MTP ou pares da mesma geração |

> Números históricos, medidos em janelas anteriores. A janela de certificação
> F8 (2026-11-27, máquina carregada) está em §8.5 e é mais conservadora: o A/B
> intercalado é a evidência, não os valores absolutos.

### Projeção Especulativa — NVIDIA A100 / H100 (`80 GB SXM`)

> **Projeção teórica de Roofline** (ainda não medida em GPUs NVIDIA) baseada nos `14,33 GB/passo` e `~51,2 GFLOP/tok` do artefato SB512 + `ExactLM8`.

| Cenário (`Qwen3.8-27B`, `100%` lossless)             | M3 Max `36 GB` _(Medido)_               | A100 `80 GB SXM` _(Projeção)_ | H100 `80 GB SXM` _(Projeção)_ |
| ---------------------------------------------------- | --------------------------------------- | ----------------------------- | ----------------------------- |
| **Decode `base` (`B=1`)**                            | `16,2 – 17,2 tok/s`                     | `~92 – 107 tok/s`             | `~152 – 175 tok/s`            |
| **Decode `adaptive` / `mtp3` (`B=4`)**               | `32,86 tok/s`                           | `~185 – 220 tok/s`            | `~300 – 360 tok/s`            |
| **Decode `wide-tree` + Draft alinhado (`B=16..32`)** | _NO-GO_ (`B>4` satura ALU)              | `~260 – 380 tok/s`            | `~450 – 650 tok/s`            |
| **Encode / Prefill (`B=256..512`)**                  | `119,7 – 142,6 tok/s` (`173,3` profile) | `~2.500 – 3.500 tok/s`        | `~7.000 – 10.500 tok/s`       |
| **VRAM (`maxCtx=8192`)**                             | `15,7 / 36 GB`                          | `~16 / 80 GB`                 | `~16 / 80 GB`                 |

_Ressalvas para validação CUDA:_ capturar `B=1..4` em **CUDA Graphs** (evitar _launch overhead_ em passos de `~6 ms`), equilibrar dequant SB512 vs `mma.sync` no prefill e explorar `wide-tree` (`B=16..32`) abaixo do _ridge point_ da A100 (`B≈41`) / H100 (`B≈78`).

---

## Notas Técnicas para Devs e Agentes

- **Layout de pesos (`LMW1`):** camadas em **Superblock512 (4-bit)**, `embed` em **INT8 b8 group-64**, `lm_head` em **INT8 exato (`LM81`)** (zero _cluster misses_, `0 ULP` vs FP16), contexto até `16.384` com FlashAttention tiled. `WeightPlan`/`LayerPlan` derivam o `LayerLayout` do perfil; `QuantCodec` registra `sb512_q4`, `q8`, `f16` e os QPack `q6/q5/q4/q3/q2`.
- **Codecs QPack (F3-T06):** `--embed-codec=qpack_q6|qpack_q5|qpack_q4` é GO no 27B (576 posições, KL ≤8,6e-5, top-1 99,8–100%). No lm_head, `qpack_q6` tem KL 4,9e-4 mas top-1 98,8% em 576 posições (<99,5%) e −0,28 GB (alvo −0,31 GB): fica opt-in, **não default**. `qpack_q5` (top-1 97,9%) e `qpack_q4` (93,8%) são NO-GO; `qpack_q3/q2` só para experimentos.
- **Build (F1):** layout `split` compila `engine.c` como C11 e `engine_metal.m` como ObjC/ARC em TUs separadas; o link usa `-flto` (clang) e mantém token hash idêntico ao single. O artefato base distribui só `bin/engine`; `libllm_draft.dylib` só entra com `--draft-lib`.
- **Runtime (F2):** `engine.h` é um ABI C puro com `EngineState`, `BackendOps` e `LayerLayout` gerado; `engine.c` contém CLI, sampler, prefix cache e `engine_generate`; Metal/CUDA implementam só o backend. O core compila e roda sem GPU com `test/native/stub_backend.c` (`bun run scripts/native/core-contract.ts`).
- **O que funciona no Metal (`36 GB`):** `hFusion=1` (`B<=4`), `DeltaNet Chunkwise WY`, prefill `B=64..512` (padrão `256`), `adaptive` 1-CB (`MTP3` + PLD) e `--mode=draft` via `libllm_draft.dylib`.
- **Extensibilidade (F7):** `BackendEmitterRegistry` substitui o `if` Metal/CUDA; `BackendDescriptor.supportedOps/supportedExperiments/limits` vai para o manifest e `validateBackendSupport` falha cedo. `WeightPlan` Llama usa `synthetic: 'ones'` para `q_norm`/`k_norm` ausentes; tokens Llama3 são gerados pelo scanner C e pelo TS a partir do mesmo `bpe_encoder.bin` (v3). ADRs em [`docs/adr/`](docs/adr/README.md).
- **O que é NO-GO no Metal (não reabilitar como padrão):**
  - `wide-tree` com `B >= 6`: M3 Max atinge o _ridge point_ em `B ≈ 4–5` (`8,55–9,03 TFLOPS`), degradando `tok/s` real em `-13%` a `-29%` (reservar para CUDA A100/H100).
  - `cross_layer_collapse` (linearização AOT) e `vertical_sram_megablock` (`SiLU` PWL): quebram paridade bit-exata; PWL colapsa em loop degenerativo no Metal (`32 KB` SRAM).
  - Quantização mista 3-bit MLP: economia pequena (`8–15%`) com perda real de lógica/qualidade (`KL 0,044–0,122`).
  - `qpack_q5`/`qpack_q4` no lm_head/embedding: KL dentro do alvo, mas top-1 abaixo do gate (97,9%/93,8% vs 99%/98%); `qpack_q6` no lm_head fica opt-in (top-1 98,8% em 576 posições) e só o embedding q6/q5/q4 é GO. GPTQ q3 no lm_head do 0.8B melhora o q3 ingênuo, mas fica em top-1 93,8% (NO-GO).
- **Decode longo (F5-T03, opt-in):** `--flash-gqa2=1 --flash-split=4` funde 2 query heads por TG e faz FlashDecoding split-K. Componente FlashAttn B=1: 8k `90,2→24,3 ms` (−73%), 16k `176,3→46,1 ms` (−74%), 4k `45,2→12,7 ms` (−72%). Decode 8k (16 tok): hybrid `1.382→960 ms` (**+44%** mediana) e base `+21,5%..+80,4%`; 16k: soma dos componentes `−55,2%` (B=1) / `−42,6%` (B=8). `split=1` é bit-exato; `split>1` tem KL `3,6e-7`/top-1 100%. Default `flashGqa2=0/flashSplit=1` intocado.
- **NO-GO F5-T04 / F6-T04 / F6-T05:** (1) lm_head exato por B&B exige ler 100% das linhas em 192/192 posições (raio de cluster 1,23 vs norma 0,98; bound 192 acima do top-1 contra margem 2,5) e o lm_head é só 3,1% do passo a 8k; (2) DeltaNet FP16 (estado 373 MB) tem teto de ~7–10% do componente porque o kernel é limitado por latência (107 GB/s efetivos), não por bytes; (3) KV vivo INT8 (`compiler compile --kv-live=int8`, protótipo) entrega −50% de payload, +81% no hybrid 8k e KL `6,8e-5`, mas top-1 `98,96%` (190/192) < 99% — default FP16 preservado.

---

## Arquitetura do Repositório

```text
src/
├── cli/                  # Comandos: inspect, compile, build, weights, run, serve
├── compiler/
│   ├── backends/         # BackendRegistry + BackendEmitterRegistry (Metal/CUDA) + validação
│   ├── frontend/         # Leitura de config.json, tokenizer.json e safetensors
│   ├── ir/               # ModelSpec, ArtifactManifest v2, Tuning, Experiments, Tokenizer
│   ├── passes/           # PassPipeline (wide-tree, collapse, megablock)
│   ├── profiles/         # Perfis de arquitetura plugáveis (Qwen3.5/Llama)
│   ├── codegen/          # Emissor model_config.h, layouts single/split Metal/CUDA, BPE binário
│   ├── toolchain/        # Clang/Metal (engine + libllm_draft.dylib), NVCC
│   └── weights/          # WeightPlan/LayerLayout, SB512, Embedding, LM81 e repack sob demanda
├── runtime/              # Tokenizer BPE (JSON/binário), templates de chat, worker JSONL e servidor OpenAI
└── shared/               # Utilitários compartilhados
artifacts/<modelo>/       # Artefatos gerados (manifest, src, bin, model.weights)
docs/adr/                 # ADRs de layout, ABI, WeightPlan, qualidade e backend
test/fixtures/            # Fixtures sintéticas (llama3-tiny)
test/native/              # Harness nativo (parity/KL), stubs CUDA, fora do artefato
scripts/                  # Bench, validação de artefato/tokenizer/backend/Llama/CUDA
```

**ADRs:** decisões de layout, ABI, `WeightPlan`/`LayerLayout`/`QuantCodec`,
política de qualidade e suporte por backend em [`docs/adr/`](docs/adr/README.md).

---

## Uso Rápido (CLI)

### 1. Inspecionar e Compilar

```bash
# Inspecionar checkpoint Hugging Face
bun run app compiler inspect --checkpoint checkpoints/Qwen3.8-27B-original

# Compilar para Apple Silicon (Metal — layout split por padrão, gera bin/engine)
bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=metal --layout=split \
  --build --force

# Wide-tree no Metal exige B<=4; B>=6, --collapse e --megablock falham cedo
bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=metal --layout=split \
  --wide-tree --max-verify-b=4 --horizontal-fusion=true \
  --build --force

# Variante single-file (engine.m) ou artefato draft-enabled (+ libllm_draft.dylib)
bun run app compiler compile --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=metal --layout=single --build --force
bun run app compiler compile --checkpoint checkpoints/Qwen3.5-0.8B \
  --backend=metal --layout=split --draft-lib --build --force

# Gerar fontes CUDA (A100/H100; adicione --build quando nvcc estiver disponível)
bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=cuda --cuda-arch=sm_80 --layout=split \
  --wide-tree --max-verify-b=16 --horizontal-fusion=true \
  --out=/tmp/qwen3.8-27b-cuda --force
```

**Layout do artefato (F1):** o default é `split`; `--layout=single` mantém o amálgama em um único `.m`/`.cu`. `--draft-lib` adiciona `bin/libllm_draft.dylib` e `paths.draftLibrary` ao manifest (default: off).

**Contrato portátil (F2):** `bun run scripts/native/core-contract.ts` emite o split, compila `engine.c` + stub com `cc -std=c11` (sem Metal/Foundation) e valida CLI, sampler, prefix cache e geração. O header é verificado como C11 e C++17.

```text
artifacts/<slug>/                    # base
├── manifest.json                    # schema v2 (layout, engineSources, backend, tokenizer)
├── model.weights                    # LMW1; contém o único bpe_encoder.bin (tokenizer C+TS)
├── src/
│   ├── engine.h                     # split: model config + ABI C (EngineState/BackendOps/LayerLayout)
│   ├── engine.c                     # split: CLI, sampler, prefix policy e engine_generate
│   ├── engine_metal.m               # split: backend Metal (BackendOps) + serve/tokenizer
│   └── (engine.m no layout single)
└── bin/engine                       # único binário do artefato base

artifacts/<slug>/bin/libllm_draft.dylib   # somente com --draft-lib
artifacts/<slug>/tokenizer/tokenizer.json # somente com --tokenizer-json (fallback)
```

**Tokenizer único (F7-T02):** o default remove `tokenizer.json`; TS e C leem
`bpe_encoder.bin` (v3: pretokenizer Qwen2/Llama3, normalizador e added tokens)
de dentro de `model.weights`. `--tokenizer-json` mantém o JSON apenas como
fallback de loader. O artefato oficial do 27B caiu 12,8 MB e um arquivo.

Não são mais emitidos: `plan.json`, `src/repack.c`, `src/engine_tests.m`, `chat/`, `tokenizer/spec.json`, `chat_prefixes.bin` na raiz, `bin/repack`, `bin/engine-tests` e `engine.compat`. O repack é compilado sob demanda pelo compilador; o harness nativo vive em `test/native/`.

### 2. Empacotar Pesos (Standalone de Safetensors)

```bash
bun run app compiler weights \
  --checkpoint checkpoints/Qwen3.5-0.8B \
  --artifact artifacts/qwen3.5-0.8b \
  --all --out-dir=/tmp/qwen08-weights --bundle=artifacts/qwen3.5-0.8b/model.weights

# Re-empacotar um diretório já extraído (o binário repack é compilado em temp,
# sem depender de bin/repack no artefato)
bun run app compiler weights bundle \
  --artifact artifacts/qwen3.5-0.8b \
  --in-dir=/tmp/qwen08-weights --out=/tmp/model.repacked.weights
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

### 4. Prefix Cache, Scratch e Startup (F6)

- `--prefix-cache=N` mantém até N snapshots (Delta + KV + KV MTP) em RAM. O default do servidor é **2**; o engine ainda limita N por um orçamento de **2 GB** de snapshots para o `--max-ctx` efetivo e loga `WARN` quando reduz. `--prefix-cache=0` desliga.
- `--prefix-snapshot=fp16` guarda o estado DeltaNet dos snapshots em FP16 (~50% do estado Delta); `--prefix-snapshot-kv=int8` guarda K/V com escala por head (~50% do KV). Os defaults são `fp32`/`fp16` até a certificação F8-T03.
- `--shader-cache=0|1` (default 1) grava um `MTLBinaryArchive` em `~/Library/Caches/llm-inner/shaders/` após o primeiro boot e o reutiliza; qualquer falha cai de volta para a compilação do source.
- O scratch de prefill é dimensionado por `--prefill-b` (cap 512): B=256 usa ~119 MB de scratch em vez de ~235 MB. O `Loaded in` mostra `Scratch`, `Shaders`, `GPU` e o custo estimado por slot.
- O warmup do KV MTP é feito chunk a chunk dentro do próprio prefill; não há mais staging `bWarmH` do tamanho do prompt (economia de 160 MB a 8k / 320 MB a 16k).
- Benchmark de política/hit/custo: `bun run scripts/bench/prefix-cache.ts --scenario=all --slots=0,1,2,5`.

### 5. Validação do Repositório

A validação deste ciclo é manual (sem suíte/CI como gate). O comando único de
smoke executa artefato, tokenizer, base/hybrid/draft, prefix cache, `--profile`
e servidor:

```bash
bun run smoke                       # scripts/smoke/run.ts (rápido, com /health)
bun run smoke -- --skip-server      # somente artefato/engine/gates locais
bun run smoke:chat -- --profile=full --max-ctx=16384   # 8k/16k + tools/SSE
bun run quality:gates               # hash/KL: self, gqa2-s1, gqa2-s4
bun run quality:quant               # defaults + gates q3/q4/q5/q6/KV/estado
bun run bench:f8                    # F0 vs final + FlashDecoding 8k
```

Validações formais do código:

```bash
bun run typecheck
bun run src/cli/line-rules.check.ts
bunx biome check src scripts

# F7: tokenizer C vs TS (PT/acentos/emoji/código + fuzz), artefato e fallback
bun run scripts/tokenizer/parity.ts
bun run scripts/tokenizer/artifact-check.ts

# F7: registry de backends + matriz de experimentos
bun run scripts/compiler/validate-backend-registry.ts

# F7: Llama fixture ponta a ponta e CUDA sem GPU (clang + stubs)
bun run scripts/llama/build-fixture.ts
bun run scripts/llama/validate-fixture.ts
bun run scripts/cuda/static-check.ts
```

### 5.1 Matriz de backends e experimentos

| Recurso                                            | Metal  | CUDA                            |
| -------------------------------------------------- | ------ | ------------------------------- |
| rmsnorm / SB512 / SwiGLU / RoPE / FlashAttention   | sim    | sim                             |
| Gated DeltaNet                                     | sim    | sim                             |
| MTP / tree / draft                                 | sim    | `NOT_SUPPORTED` (base funciona) |
| prefix cache / serve / tokenizer nativo            | sim    | `NOT_SUPPORTED`                 |
| `wide_tree_supermatrix`                            | `B<=4` | sim                             |
| `horizontal_fusion`                                | sim    | sim                             |
| `cross_layer_collapse` / `vertical_sram_megablock` | não    | sim                             |

O manifest carrega `backend.supportedOps`, `supportedExperiments` e `limits`;
`validateBackendSupport` falha no compile para experimento/op não suportado.
CUDA foi validado por sintaxe/contrato (`scripts/cuda/static-check.ts`), não por
execução — não há GPU/nvcc nesta máquina. Detalhes e comandos Linux+NVIDIA em
[`docs/cuda-parity.md`](docs/cuda-parity.md).

Validação de empacotamento e do harness nativo (F1):

```bash
# Emite os dois layouts em temp, compila e confere o conjunto exato de arquivos
bun run scripts/artifact/validate-layout.ts
bun run scripts/artifact/validate-layout.ts --check=artifacts/qwen3.8-27b
bun run scripts/artifact/validate-layout.ts --self-test   # falha se plan.json aparecer

# Compila test/native/engine_tests.m contra o engine gerado e roda parity + KL
bun run scripts/native/build-tests.ts --artifact=artifacts/qwen3.8-27b \
  --weights=artifacts/qwen3.8-27b/model.weights --gen=4
```

### 6. Benchmark Reproduzível e Qualidade (F0)

O protocolo de medição vive em `scripts/bench/run-baseline.ts`. Ele aborta se houver outro `bin/engine`/`engine-tests`, executa perfil, prefill, holdout e trace, e grava JSON + Markdown com metadados de máquina, commit, RSS e potência.

```bash
# Baseline completo (3 medições + 1 warmup descartado) em .agents/evidences-2/bench/<ts>
bun run scripts/bench/run-baseline.ts \
  --artifact=artifacts/qwen3.8-27b \
  --draft-artifact=artifacts/qwen3.5-0.8b \
  --gen=96 --repeats=3 --warmup=1

# Smoke rápido (1 modo/prompt, sem profile nem trace)
bun run scripts/bench/run-baseline.ts --quick --modes=base --prompts=0 --skip-trace

# Congelar arquivos, tamanhos e hashes junto do run
bun run scripts/bench/freeze-baseline.ts \
  --run-dir=.agents/evidences-2/bench/<ts> \
  --artifact=artifacts/qwen3.8-27b \
  --artifact=artifacts/qwen3.5-0.8b

# Comparar duas execuções (critério: decode <5%, prefill <3%)
bun run scripts/bench/run-baseline.ts --compare-to=.agents/evidences-2/bench/<anterior>/run.json
```

- `--warmup` no engine executa um passo de 1 token antes da medição (mesmo comportamento do `--serve-stdio`). Sem ele, o primeiro prefill de cada processo paga o page-in do bundle (~1,1 s a 64 tokens nesta máquina); use `--cold` para medir esse caminho.
- `--trace` (F0-T04) instala contadores de `setBuffer`/`setBytes`/`dispatchThreadgroups`, tempo de encode CPU, commit, wait e GPU (`GPUStartTime`/`GPUEndTime`). O `[metrics]` passa a trazer `trace pf ...` e `trace dec ...` com `enc/commit/wait/gpu/oth/cb/host`; a soma `enc+commit+gpu+oth+host` deve fechar com o tempo de parede dentro de 10%.

### 7. Gate de logits / qualidade

`scripts/quality/compare-logits.ts` gera continuações com `engine-tests gen`, exporta logits com `kl-dump` e calcula KL, top-1, top-5 e perplexidade por sequência. Comparações contra o q4 são **relativas**; a referência absoluta exige BF16 em máquina com >52 GB.

```bash
# Determinismo: q4 contra ele mesmo (KL 0, top-1 100%)
bun run scripts/quality/compare-logits.ts \
  --ref-artifact=artifacts/qwen3.8-27b --gate=exact

# Variante lossy (q3/q6/KV/estado) contra o q4
bun run scripts/quality/compare-logits.ts \
  --ref-artifact=artifacts/qwen3.8-27b \
  --cmp-artifact=artifacts/<variante> --gate=lossy

# Autoteste: logits perturbados precisam produzir KL > 0
bun run scripts/quality/compare-logits.ts --ref-artifact=artifacts/qwen3.8-27b --selftest
```

Thresholds iniciais: **exato** `KL mean/p95 ≤ 1e-6`, `top-1 = 100%`, `top-5 = 100%`, `max|Δlogit| = 0`; **lossy** `KL mean ≤ 0,05`, `KL p95 ≤ 0,15`, `top-1 ≥ 98%`, `top-5 ≥ 99%`. O gate **tight** usado pelo FlashDecoding aceita `KL mean/p95 ≤ 1e-5`, `top-1 = 100%`, `top-5 ≥ 99,5%`.

---

### 8. Certificação F8 (2026-11-27)

**Estado:** núcleo **certificado** para `Qwen3.8-27B` + `Qwen3.5-0.8B` draft no
Metal/M3 Max (36 GB). Ficaram **parciais** por restarts/concorrência: chat 8k/16k,
profile final B=512 e a janela limpa de long context 8k (ver 8.4/8.5). CUDA,
Llama 3.1 8B real e comparação BF16 absoluta continuam bloqueados por
hardware/checkpoint (ver Limitações).

#### 8.1 Artefatos oficiais

```text
artifacts/qwen3.8-27b/                  # 6 arquivos, 15,87 GB de pesos
├── manifest.json
├── model.weights                       # SHA-256 0b2c544d… (não regravado)
├── src/engine.h · engine.c · engine_metal.m
└── bin/engine
artifacts/qwen3.5-0.8b/                 # 7 arquivos, draft-enabled
├── manifest.json · model.weights       # SHA-256 2e58abca…
├── src/engine.h · engine.c · engine_metal.m
└── bin/engine · bin/libllm_draft.dylib
```

Não há `tokenizer.json`, `plan.json`, `chat/`, `src/engine_tests.m`,
`src/repack.c`, `chat_prefixes.bin` nem `bin/repack`. O tokenizer C+TS lê
`bpe_encoder.bin` v3 de dentro de `model.weights`.

#### 8.2 Hashes e paridade

| Caminho                         | gen=8        | gen=96       |
| ------------------------------- | ------------ | ------------ |
| 27B base                        | `0xaf236237` | —            |
| 27B hybrid (default)            | `0xaf236237` | `0x4710351a` |
| 27B draft (`Qwen3.5-0.8B`, d=3) | `0xaf236237` | `0x4710351a` |

Parity nativo: **104 PASS / 0 FAIL**; KL self `0`; tokenizer C/TS/JSON:
**208 casos, 0 divergências**.

#### 8.3 Gates de qualidade

| Gate                             | Resultado                                                | Veredito           |
| -------------------------------- | -------------------------------------------------------- | ------------------ |
| self (KL/hash)                   | KL `0`, top-1/5 `100%`, hash idêntico                    | PASS               |
| `--flash-gqa2=1 --flash-split=1` | KL `0`, top-1/5 `100%`, hash idêntico                    | PASS (bit-exato)   |
| `--flash-gqa2=1 --flash-split=4` | KL `4,2e-7`, top-1 `100%`, top-5 `99,90%`, hash idêntico | PASS (opt-in)      |
| `qpack_q6` lm_head (576 pos)     | KL `4,9e-4`, top-1 `98,78%`                              | NO-GO (gate 99,5%) |
| `qpack_q6/q5/q4` embedding (576) | KL `1,1e-5`/`3,4e-5`/`8,6e-5`, top-1 `100%`              | GO opt-in          |
| KV vivo INT8 (192 pos)           | KL `6,8e-5`, top-1 `98,96%`                              | NO-GO (gate 99%)   |
| Delta FP16 / KV INT8 snapshot    | KL `3,8e-7` / `3,8e-5`, top-1 `100%`                     | GO opt-in          |

#### 8.4 Smoke e servidor

- `bun run smoke`: componentes de artefato, tokenizer, base/hybrid/draft e
  prefix cache executados com PASS; `--profile` e `/health` também PASS. A
  execução consolidada final foi interrompida pelos restarts (parcial).
- `bun run smoke:chat -- --profile=quick`: `/v1/chat/completions`
  EN/PT/código, multi-turno, stop, SSE, tool calling Qwen XML ida-e-volta,
  `/v1/completions` e prefix cache — **14/14 PASS** (ver
  `.agents/evidences-2/history/smoke/`).
- **Parcial:** `--profile=full --max-ctx=16384` (8k/16k) não foi concluído
  nesta janela; as tentativas foram interrompidas por restarts e bench Metal
  concorrente.
- O servidor é derrubado ao final e o script falha se sobrar `bin/engine`.

#### 8.5 Performance e limites

Janela intercalada de 2026-11-27 (gen=48, prompt 0, 3 medidas após descartar a
primeira; load average 3–6). Números absolutos estão deprimidos pela carga; os
deltas A/B são a evidência.

| Variante       | Decode médio (tok/s) | Spread |      RSS | `Loaded in` |
| -------------- | -------------------: | -----: | -------: | ----------: |
| final `base`   |                10,62 |   8,0% | 15,17 GB |      4,07 s |
| final `hybrid` |                17,05 |  16,9% | 15,19 GB |      4,12 s |
| final `draft`  |                10,98 |  14,6% | 15,83 GB |      4,36 s |
| F0 `base`      |                 9,88 |  34,7% | 14,97 GB |      9,86 s |
| F0 `adaptive`  |                16,77 |  10,5% | 15,01 GB |     10,20 s |

- **A/B final vs F0 `base`:** decode **+7,5%**; prefill 64 tok **708 ms vs 1.202 ms**
  (−41%); prefill 1.024 tok **7.668 ms vs 7.669 ms** (empate); RSS **+1,3%**;
  startup **−58,7%** (4,07 s vs 9,86 s). Todos os gates de F8-T05 passam.
- **Prefill 64 tok:** 90,4 tok/s; **1.024 tok:** 133,5 tok/s (B=256).
- **Profile (`--profile`):** B=1 60,2 ms (16,6 tok/s), B=64 460 ms (139 tok/s),
  B=256 1.651 ms (155 tok/s). **Parcial:** a linha final B=512 não foi capturada
  (execução abortada pelos restarts); o F0 B=512 é 3.283 ms/155,9 tok/s.
- **Contexto 8k (parcial):** a seção rodou com outro bench Metal concorrente.
  `hybrid` default **13,19 tok/s** (spread 5,8%), `--flash-gqa2=1 --flash-split=1`
  **6,86 tok/s** (bit-exato, porém 48% mais lento), `--flash-gqa2=1 --flash-split=4`
  **13,65 tok/s** (spread 44,8%; dentro do ruído). Prefix cache restaurou 7.900
  tokens (`snapshot`, prefill quente ~1,27 s vs cold ~66 s); 16k não foi medido.
- **Decisão:** `split=1` com `gqa2=1` **não** entra no default (regressão clara a
  8k). `gqa2=1,split=4` continua opt-in; a evidência forte de ganho é o
  componente FlashAttn de F5 (−73%), não esta janela e2e.
- **Limitação:** a máquina estava carregada durante a janela; o spread chega a
  45% no 8k. Medições de decode curto têm ±17%; não declaramos ganho dentro do
  spread.

#### 8.6 Defaults finais

| Item                        | Default                           | Opt-in                                                |
| --------------------------- | --------------------------------- | ----------------------------------------------------- |
| Layout / backend            | `split`, Metal                    | `single`, CUDA (sem execução)                         |
| Pesos / lm_head / embedding | `sb512_q4` / `exact_i8` / `b8`    | `qpack_q6` lm_head; `qpack_q6/q5/q4` embed            |
| Decode                      | `hybrid` (MTP 1-CB + PLD)         | `base`, `draft`, `adaptive`                           |
| KV vivo                     | FP16                              | `--kv-live=int8` (NO-GO)                              |
| Prefix snapshots            | `fp32` / `fp16`                   | `--prefix-snapshot=fp16`, `--prefix-snapshot-kv=int8` |
| Flash decode                | `--flash-gqa2=0 --flash-split=1`  | `--flash-gqa2=1 --flash-split=4`                      |
| Prefill largo / RoPE table  | `--wide-prefill=0 --rope-table=0` | bitmasks / `--rope-table=1`                           |

**Decisão de default:** `--flash-gqa2=1 --flash-split=1` não entrou no default
porque o ganho medido ficou abaixo de 3% (ver 8.5); `split=4` continua opt-in.
`qpack_q6` lm_head e KV vivo INT8 não entram sem passar o gate.

#### 8.7 Limitações

- CUDA validado por sintaxe/contrato (`scripts/cuda/static-check.ts`), **sem
  execução**: esta máquina não tem GPU NVIDIA nem `nvcc`.
- Llama 3.1 8B real **sem checkpoint** no workspace e kernels Metal com
  `head_dim=128` ausentes; a semântica Llama é coberta pelo fixture tiny.
- Qualidade absoluta BF16 indisponível (precisa >52 GB); todos os gates são
  relativos ao artefato q4/exact-i8.
- Medições sob carga do desktop; spreads e janelas intercaladas estão em
  `.agents/evidences-2/history/f8-final/regression.md`.
