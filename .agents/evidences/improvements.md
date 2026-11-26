# Evidências e oportunidades — pipeline C e performance do artefato

**Data:** 2026-11-26
**Escopo:** compilador `llm-inner`, artefato Qwen3.8-27B, backend Metal; comparação com CUDA
**Status:** análise concluída; nenhuma alteração de implementação foi feita
**Objetivo:** reduzir a quantidade de arquivos do artefato, manter o máximo de código em C e identificar os gargalos com maior ganho potencial

---

## 0. Resumo executivo

1. **O artefato canônico já é quase monoarquivo.** `artifacts/qwen3.8-27b/src/` contém apenas `engine.m`, `engine_tests.m` e `repack.c`. A árvore com dezenas de `.c/.h/.m` é `src/compiler/codegen/templates/` ou layouts antigos em `.runtime/v3c`/`exp_matrix`.
2. **100% C não é possível para Metal/CUDA.** Metal é Objective-C; CUDA exige `.cu`/`nvcc`/C++. O máximo honesto é um núcleo C portátil + adaptador fino de plataforma, ou um único `.m`/`.cu` com o núcleo C dentro.
3. **Decode é limitado por banda de memória, não por FLOPs.** O motor lê ~14,3 GB/token e atinge ~262 GB/s no LUT4b (87% dos 300 GB/s nominais). A 16,7 tok/s de GPU, está perto do teto físico de ~21 tok/s. Ganho adicional exige **menos bytes/token** ou **mais tokens por leitura** (especulação).
4. **Prefill é limitado por compute/ocupação.** O LUT4b reporta ~8,56 TFLOPS (~30% do pico FP16) e 1024 tokens levam 7,38 s. O kernel usa 128 threads e 16 KB de shared, o que resulta em ~8 warps/core (25% de ocupação). É o maior gargalo de TTFT.
5. **4-bit já é lossy com ~9% de erro relativo.** A quantização SB512 atual tem erro Frobenius/output de ~9% nas matrizes medidas. 3-bit ingênuo sobe para ~18%; 2-bit para ~34%. Low-rank não se sustentou na matriz medida (rank 256 erra ~95%); Hadamard não melhora o erro de peso; escala ótima reduz só ~2%. **3-bit só é viável com GPTQ/AWQ/compensação de erro e avaliação de qualidade.**
6. **MTP3 é o modo especulativo mais eficiente entre os testados.** Aceitação medida ~36% por draft, ~2,07 tokens/passo (sob contenção). MTP4 tem aceitação marginal menor e passo mais caro. O ganho limpo do MTP3 é ~1,9x sobre base.
7. **RAM além dos pesos é relevante.** Estado Delta vivo ~373 MB; KV vivo ~576 MB a 8k; snapshot de prefix cache ~230 MB/slot a 1k e ~729 MB/slot a 8k; `bWarmH` 160 MB a 8k/320 MB a 16k; scratch de prefill 243 MB com `MAX_PREFILL_B=512` (125 MB se dimensionado para 256). Prefix cache de 5 slots pode chegar a 1,1–3,6 GB.
8. **A arquitetura ainda não é agnóstica a pesos.** O binder, o layout de `layer_XX.bin` e o tokenizador nativo são Qwen-específicos; Llama 3.1 8B não roda ponta a ponta. Falta um `WeightPlan`/`LayerPlan`/`BackendEmitter`/`QuantCodec`.
9. **Alvo de arquivos:** 3 arquivos de código (`engine.h` + `engine.c` + `engine_metal.m`/`engine_cuda.cu`) e 1 binário, com dados (`manifest.json`, `model.weights`, tokenizer). Se o requisito for o mínimo absoluto, 1 `.m`/`.cu` + 1 binário. Em ambos os casos, remover `engine_tests.m`, `repack.c`, `plan.json`, `tokenizer/spec.json` e `chat/template.*` do artefato.

---

## 1. Estado atual do artefato

### 1.1 Arquivos gerados

| Arquivo | Bytes | Observação |
|---|---:|---|
| `model.weights` | 15.872.103.951 | bundle LMW1 |
| `src/engine.m` | 458.957 | motor amalgamado (Metal) |
| `src/engine_tests.m` | 81.622 | harness de testes copiado para o artefato |
| `src/repack.c` | 36.427 | ferramenta de build, não é runtime |
| `plan.json` | ~4 KB | não referenciado por nenhum código |
| `manifest.json` | ~5 KB | metadados |
| `tokenizer/tokenizer.json` | ~11 MB | usado pelo servidor TS |
| `tokenizer/spec.json` | pequeno | não lido pelo runtime |
| `chat/template.json` | pequeno | não lido pelo runtime (templates são built-in) |
| `chat/template.jinja` | pequeno | cópia de referência, não usada |
| `bin/engine` | 1,2 MB | runtime |
| `bin/engine-tests` | 1,2 MB | testes |
| `bin/repack` | ~100 KB | build-time |

Além disso, há `chat_prefixes.bin` obsoleto na raiz do artefato e `logs/` de runtime.

### 1.2 Tamanho do bundle por categoria

| Categoria | Bytes | % do total |
|---|---:|---:|
| Camadas (64 × `layer_XX.bin`) | 13.028.652.800 | 82,08% |
| Embedding (`embed_i8.bin`) | 1.311.129.856 | 8,26% |
| `lm_head` (`lm_head_exact_i8.bin`) | 1.295.357.988 | 8,16% |
| MTP (`mtp_layer.bin`) | 225.712.528 | 1,42% |
| Tokenizer (`bpe_encoder.bin` + `vocab_decode.bin`) | 11.227.399 | 0,07% |
| `final_norm.f32` + `holdout_prompts.bin` + `chat_prefixes.bin` | 23.380 | 0,0001% |
| **Total entradas** | **15.872.103.951** | 100% |

O arquivo tem 15.872.655.360 bytes; a diferença (~551 KB) é TOC/padding de páginas de 16 KB.

### 1.3 Arquivos do compilador vs artefato

O usuário vê muitos `.c/.h/.m` em:

- `src/compiler/codegen/templates/` — fonte modular do compilador (engine, shaders, cuda, repack, tests).
- `.runtime/v3c/` — layout modular antigo, com `model_config.h` e dezenas de fontes.
- `exp_matrix/` — experimentos (baseline, exp1, exp2, exp3), também modular.

Nada disso é o artefato canônico atual. O `ArtifactAmalgamator` já concatena os templates e remove os `#include "..."`, gerando um único `engine.m`/`engine.cu`.

---

## 2. 100% C é possível?

| Backend | Linguagem obrigatória | Motivo |
|---|---|---|
| Metal | `.m` (Objective-C) | `MTLDevice`, `MTLCommandBuffer`, `MTLComputePipelineState` etc. são protocolos/classes Obj-C; não há C API pública |
| CUDA | `.cu` (C++ via `nvcc`) | kernels `__global__`, templates e runtime CUDA; host pode ser escrito em estilo C, mas é compilado como C++ |
| Shaders | MSL / CUDA | linguagens separadas; podem ser embutidos como string ou `metallib`, não como C |

**Conclusão:** o máximo realista é um núcleo C portátil (~80–95% do código) e um adaptador de plataforma. O adaptador pode ser um único `.m`/`.cu`; o núcleo pode ser `.c` com um `.h` compartilhado.

### 2.1 Duas opções de layout

**Opção A — 3 arquivos (recomendada para máximo C e extensibilidade):**

```text
src/engine.h          # config do modelo, layouts, EngineState, BackendOps
src/engine.c          # CLI, tokenizer, sampler, chat, política de prefix cache
src/engine_metal.m    # runtime Metal, forward, MTP, atenção (ou engine_cuda.cu)
bin/engine            # um binário
```

**Opção B — 1 arquivo por backend (mínimo absoluto):**

```text
src/engine.m          # núcleo C + adaptador Metal + shaders embutidos (ou engine.cu)
bin/engine
```

A opção A é a única que entrega um `.c` puro e um `.h`; a opção B entrega a menor contagem. O runtime é o mesmo; a diferença é arquitetural.

---

## 3. Pipeline de consolidação de arquivos

### 3.1 O que remover do artefato

| Item | Ação | Por quê |
|---|---|---|
| `src/engine_tests.m` / `bin/engine-tests` | mover para o repositório do compilador (`test/native/`), construir sob demanda | teste não é runtime; recompila o motor inteiro e dobra o build |
| `src/repack.c` / `bin/repack` | mover para ferramenta do compilador, construída sob demanda por `compiler weights` | packing é build-time; não precisa ser distribuído |
| `plan.json` | remover | nenhum código lê esse arquivo (`grep` confirmou) |
| `tokenizer/spec.json` | remover | o manifest já tem `tokenizer`; o runtime TS lê `tokenizer.json` e o padrão do manifest |
| `chat/template.json` / `chat/template.jinja` | remover | `ChatTemplateRegistry` usa templates built-in; o manifest tem `chat.format`/`toolProtocol` |
| `chat_prefixes.bin` na raiz | remover no emit | obsoleto; a versão usada está dentro de `model.weights` |
| `Makefile` de templates | remover/atualizar | layout modular legado; não é emitido |

### 3.2 O que manter

- `manifest.json` — metadados e caminhos.
- `model.weights` — bundle LMW1.
- `tokenizer/tokenizer.json` — necessário ao servidor TS atual. No futuro, substituir por um `tokenizer.bin` único lido por TS e C.
- `src/engine.m` ou os 3 arquivos da opção A.
- `bin/engine`.

### 3.3 Contagem alvo

| Layout | Código | Dados | Binário | Total |
|---|---:|---:|---:|---:|
| Hoje (com obsoletos) | 3 | 6–8 | 3 | 12–14 |
| Opção A (3 fontes) | 3 | 3 | 1 | 7 |
| Opção A + tokenizer embutido no bundle | 3 | 2 | 1 | 6 |
| Opção B (1 fonte) | 1 | 3 | 1 | 5 |
| Opção B + tokenizer embutido no bundle | 1 | 2 | 1 | 4 |

### 3.4 Mudanças de código necessárias (para a fase de implementação)

1. `src/compiler/codegen/artifact-codegen.service.ts`: parar de emitir `repack.c`, `engine_tests.m`, `plan.json`, `spec.json`, `chat/template.*`; limpar arquivos obsoletos da raiz; emitir `engine.h`/`engine.c`/`engine_metal.m` (ou `engine.cu`).
2. `src/compiler/codegen/artifact-manifest.factory.ts`: tornar `repackSource`/`repackBinary` opcionais e remover do manifest novo.
3. `src/compiler/toolchain/clang-metal.adapter.ts` / `nvcc-cuda.adapter.ts`: compilar apenas o motor; um binário; suportar layout de 1 ou 3 arquivos.
4. `src/cli/commands/weights.main.ts`: construir a ferramenta de repack sob demanda (usar `ArtifactAmalgamator.buildRepackSource` + `ModelConfigHeaderEmitter` em diretório temporário) em vez de depender de `bin/repack`.
5. `src/compiler/codegen/artifact-amalgamator.ts`: manter `buildEngineSource` para o modo single-file; adicionar `buildEngineHeader`/`buildEngineCore`/`buildBackend` para o modo 3 arquivos.
6. Testes: atualizar fixtures que citam `repack.c`/`repackBinary`; adicionar teste que valida a contagem de arquivos do artefato.
7. README/docs: atualizar a árvore e os comandos.

### 3.5 Critérios de aceitação

- `find artifacts/<slug>/src -type f` retorna exatamente 3 arquivos (opção A) ou 1 (opção B).
- `find artifacts/<slug>/bin -type f` retorna exatamente `engine`.
- `typecheck`, `lint`, `bun test` passam.
- `compiler build --artifact ... --force` passa.
- Smoke prompt produz o hash esperado (ou KL desprezível, se a fusão mudar arredondamento).
- Nenhum `plan.json`, `repack.c`, `engine_tests.m`, `spec.json` ou `chat/template.*` no artefato.

---

## 4. Medições de performance

### 4.1 Ambiente

| Item | Valor |
|---|---|
| Máquina | MacBook Pro M3 Max, 30-core GPU, 36 GB unificados |
| `maxThreadsPerThreadgroup` | 1024 |
| `maxThreadgroupMemoryLength` | 32768 bytes |
| `recommendedMaxWorkingSetSize` | 30.150.672.384 bytes |
| SO | macOS 27.x |
| Alimentação | AC, sem aviso térmico no momento da medição |

**Cuidado:** durante parte das medições havia outro processo `engine`/`engine-tests` em execução (outro agente). Os números de modos especulativos estão contaminados por contenção de GPU; os números de perfil de componentes e as tabelas de tamanho/peso são os mais confiáveis. Repetir em ambiente isolado antes de decisões.

### 4.2 Perfil por componente (GPU-only)

Comando: `engine --weights=... --profile --max-ctx=4096`, prefix cache 0, modo mtp3, epilogue 1, AOT 0-ULP.

| B | LUT4b (TFLOPS) | DeltaNet | FlashAttn | Norms/Swi | ExactLM8 | Soma GPU | tok/s GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49,73 ms (0,99) | 2,36 ms | 1,56 ms | 1,41 ms | 4,94 ms | 60,00 ms | 16,7 |
| 3 | 56,08 ms (2,62) | 2,57 ms | 1,69 ms | 1,48 ms | 4,94 ms | 66,76 ms | 44,9 |
| 4 | 55,73 ms (3,52) | 2,63 ms | 1,69 ms | 1,49 ms | 4,91 ms | 66,44 ms | 60,2 |
| 6 | 71,04 ms (4,14) | 2,88 ms | 2,47 ms | 1,58 ms | 5,07 ms | 83,04 ms | 72,3 |
| 8 | 90,34 ms (4,34) | 3,08 ms | 3,13 ms | 1,58 ms | 5,12 ms | 103,24 ms | 77,5 |
| 16 | 164,88 ms (4,76) | 3,84 ms | 1,09 ms | 0,79 ms | 4,76 ms | 175,36 ms | 91,2 |
| 32 | 256,92 ms (6,11) | 7,81 ms | 1,13 ms | 1,99 ms | 4,94 ms | 272,80 ms | 117,3 |
| 64 | 436,75 ms (7,19) | 11,53 ms | 2,29 ms | 3,66 ms | 4,74 ms | 458,98 ms | 139,4 |
| 128 | 786,97 ms (7,98) | 24,51 ms | 5,03 ms | 7,81 ms | 4,79 ms | 829,11 ms | 154,4 |
| 256 | 1466,85 ms (8,56) | 41,97 ms | 10,76 ms | 20,60 ms | 4,99 ms | 1545,18 ms | 165,7 |
| 512 | 2786,07 ms (9,01) | 76,31 ms | 27,41 ms | 42,71 ms | 4,76 ms | 2937,25 ms | 174,3 |

**Leitura:**

- A B=1, o LUT4b lê 13,03 GB em 49,73 ms = **262 GB/s**. O `ExactLM8` lê 1,295 GB em 4,94 ms = **262 GB/s**. Ambos estão a ~87% da banda nominal.
- O teto físico de decode base é `14,33 GB/token ÷ 300 GB/s = 47,8 ms/token = 20,9 tok/s`; medimos 16,7 tok/s de GPU. A diferença é overhead de atenção/norm/Delta e eficiência.
- Com MTP3, o tráfego efetivo cai para ~7,3 GB/token (`EffRead`), mas o custo por passo sobe para B=4; o ganho limpo é ~1,9x.
- O perfil de B=512 não é o melhor para prefill real; o aumento de bTiles/atenção/buffers piora o tempo de parede.

### 4.3 Prefill real

1024 tokens, modo base, `lmhead=exact_i8`, `maxCtx=2048` (prompt sintético de IDs repetidos; mede GEMM/prefill, não qualidade):

| `prefillB` | Prefill | Throughput |
|---:|---:|---:|
| 16 | 11.465 ms | 89,3 tok/s |
| 64 | 8.386 ms | 122,1 tok/s |
| 256 | 7.381 ms | 138,7 tok/s |
| 512 | 11.028 ms | 92,8 tok/s |

**Leitura:**

- 256 é o melhor ponto medido. O default de tuning já é 256.
- 1024 tokens × ~24,4 B parâmetros × 2 FLOP = ~50 TFLOP. Em 7,38 s, isso é ~6,8 TFLOPS efetivos; o LUT4b isolado reporta 8,56 TFLOPS.
- O pico FP16 do M3 Max é da ordem de 28 TFLOPS; o kernel está a ~25–30%. Há espaço para 1,5–2,5x com ocupação/tiling.
- Prefill é **compute-bound**: reduzir bits dos pesos não acelera proporcionalmente o prefill, porque o custo dominante é MMA/dequant, não a leitura de DRAM (a B=256, os pesos são reutilizados por 256 tokens).

### 4.4 Gargalo de ocupação do GEMM de prefill

O kernel `sb512_mma_b64_64r` (`src/compiler/codegen/templates/shaders/02a_quant_sb512_core.metal`, linha ~522) usa:

- 128 threads (4 simdgroups, 4 warps).
- 16 KB de threadgroup memory (`sW` 8 KB + `sX` 8 KB; reutiliza como `sO` 16 KB).
- Cada threadgroup calcula um tile 64×64 de saída; 16 acumuladores 8×8 por SG (4×4).
- Dois `threadgroup_barrier` por grupo de 64 colunas; 80 grupos por tile.

Com `maxThreadgroupMemoryLength=32768`, cabem 2 threadgroups por core. Com 128 threads cada, isso dá **8 warps por core** — cerca de 25% da ocupação máxima de 32 warps. O kernel é latency-bound por barriers e pela serialização do dequant.

**Hipótese prioritária:** variantes com 256 ou 512 threads por threadgroup, mantendo o tile 64×64 e 16 KB de shared, podem subir a ocupação para 16–32 warps/core:

- 256 threads (8 SGs): 2 TGs/core = 16 warps/core (50%).
- 512 threads (16 SGs): 2 TGs/core = 32 warps/core (100%).
- Cada SG passaria a calcular 2×2 (256 threads) ou 1×2/2×1 (512 threads) tiles 8×8, reduzindo o trabalho por SG e aumentando o paralelismo.
- O dequant de pesos pode continuar distribuído; a carga de X e o MMA se beneficiam de mais warps.

**Outra hipótese:** o codebook de 16 halfs é passado em `constant half *CB16` e indexado com códigos divergentes (`CB16[(pk.x >> ...) & 15]`). Memória constant é otimizada para acesso uniforme; índices divergentes podem serializar. Mover o codebook para `threadgroup half cb[16]` (32 bytes) ou carregá-lo em vetores e usar `simd_shuffle` pode reduzir o custo de dequant. O GEMV de decode já está perto da banda, mas o MMA de prefill é compute-bound e pode se beneficiar.

**Variante sugerida (primeiro experimento):**

```text
threads/TG = 512 (16 SGs)
SG grid    = 4 x 4; cada SG calcula 2 x 2 tiles 8x8 = 16 x 16 saídas
acumuladores por SG = 4 (acc[2][2])
shared     = sW 8 KB + sX 8 KB = 16 KB
X load     = 512 threads, 2 half4 por thread
dequant    = primeiros 128/256 threads (mantém o padrão atual)
barriers   = 2 por grupo de 64 colunas (igual)
```

Com 2 TGs/core, isso dá 32 warps/core e 32 KB de shared, no limite do hardware. Se o ganho vier, a segunda etapa é remover `sO` (store direto dos acumuladores) para liberar shared/padding.

**Outras alavancas de prefill:**

- `simdgroup_async_copy`/double buffering para sobrepor carga de X/pesos e MMA; com 32 KB de shared, um pipeline de 2 estágios de 8 KB+8 KB usaria todo o shared e reduziria a ocupação; testar contra a variante de 512 threads.
- Store direto dos acumuladores para global, eliminando `sO` (16 KB) e liberando shared; isso pode permitir mais TGs/core ou padding anti-bank-conflict.
- Padding de `sW`/`sX` (ex.: 64+8 halfs) para reduzir conflitos de banco; com `sO` removido, 64×72×2×2 ≈ 18,4 KB, ainda cabe em 32 KB.
- Fundir o epílogo (`sb512_res` + `sb512_gate_up_swiglu`) para B>16; hoje `useEpi` só vale até B=16, então prefill usa 4 kernels separados em vez de 3.
- Acumulação FP16 (`simdgroup_half8x8`) em vez de FP32 pode dobrar throughput, mas muda precisão; testar com KL/token hash.
- Aumentar o tile de tokens por threadgroup (ex.: 128) para reutilizar pesos; porém os acumuladores crescem e a ocupação cai. O trade-off precisa ser medido.

### 4.5 Número de dispatches e overhead de CPU

No decode B=1, o motor codifica aproximadamente:

- 48 camadas DeltaNet × ~11 dispatches = 528
- 16 camadas de atenção × ~10 dispatches = 160
- embedding + final norm + lmhead + argmax ≈ 4

Total ≈ **692 dispatches por token**. A ~6 µs por dispatch, isso dá ~4,2 ms de CPU; o perfil limpo (GPU 60 ms vs ponta a ponta ~64,6 ms no README) confirma ~7% de overhead. **ICB/persistent kernels têm teto de ~7% no decode base**; não são a prioridade. O modo adaptativo, que faz mais sincronizações, pode se beneficiar mais.

---

## 5. Quantização: o que os pesos dizem

### 5.1 Metodologia

- Checkpoint BF16 lido diretamente dos safetensors (sem torch).
- Amostras de 512–2048 linhas por matriz; grupos de 64 colunas.
- Codebooks reais do artefato extraídos de `layer_00.bin` (16 níveis) para 4-bit; Lloyd-Max aprendido para 3/2-bit.
- Métrica principal: erro relativo de Frobenius `||W - Wq|| / ||W||`.
- Erro de saída: `||Wx - Wq x|| / ||Wx||` para `x ~ N(0,1)` (8 vetores); aproxima o erro de uma ativação genérica, não a distribuição real.
- Limitação: não há logits BF16 de referência nesta máquina (o modelo original não cabe em 36 GB). A qualidade absoluta do 4-bit atual também não foi medida contra BF16; a certificação existente é contra um artefato de referência.

### 5.2 Estatísticas e erro atual do SB512 4-bit (artefato real)

| Matriz | Shape | std | kurtosis | max/σ | >3σ | >5σ | 4-bit Frobenius | Erro de saída (x aleatório) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `down_proj` | 5120×17408 | 0,01063 | 18,52 | 92,2 | 0,313% | 0,0193% | 9,114% | 9,081% |
| `gate_proj` | 17408×5120 | 0,01017 | 3,31 | 41,5 | 0,345% | 0,0065% | 9,046% | 8,984% |
| `in_proj_qkv` | 10240×5120 | 0,01569 | 4,48 | 27,8 | 0,606% | 0,0495% | 9,018% | 9,365% |
| `q_proj` | 12288×5120 | 0,01725 | 3,64 | 18,6 | 0,604% | 0,0092% | 9,117% (sim) | — |
| embedding | 248320×5120 | 0,01501 | 5,04 | 38,8 | 0,411% | 0,0188% | 9,361% (sim) | — |
| `lm_head` | 248320×5120 | 0,01436 | 3,23 | 12,4 | 0,402% | 0,0027% | 9,003% (sim) | — |

As linhas com `(sim)` vêm da simulação com Lloyd/codebook aprendido em amostra de 512–8192 linhas; as demais são o decode real do artefato com codebook real. A tabela completa das demais matrizes medidas:

| Matriz | Shape | 4-bit Frobenius | Erro de saída (x aleatório) |
|---|---|---:|---:|
| `linear_attn.in_proj_qkv` | 10240×5120 | 9,018% | 9,365% |
| `linear_attn.in_proj_z` | 6144×5120 | 9,176% | 9,343% |
| `linear_attn.out_proj` | 5120×6144 | 9,274% | 8,889% |
| `mlp.gate_proj` | 17408×5120 | 9,046% | 8,984% |
| `mlp.up_proj` | 17408×5120 | 9,020% | 9,143% |
| `mlp.down_proj` | 5120×17408 | 9,114% | 9,081% |

O codebook real é aproximadamente simétrico, com 16 níveis entre -0,96 e 0,96; a escala é `maxAbs` por grupo de 64. O erro de ~9% é consistente entre matrizes; não é um caso isolado.

### 5.3 Erro por número de bits (simulação + código real)

| Matriz | 8-bit | 6-bit | 5-bit | 4-bit | 3-bit | 2-bit |
|---|---:|---:|---:|---:|---:|---:|
| `down_proj` | 0,60% | 2,41% | 4,76% | 9,16% | 17,99% | 34,78% |
| `gate_proj` | 0,60% | ~2,4% | ~4,8% | 9,14% | 17,95% | 34,70% |
| `in_proj_qkv` | 0,60% | ~2,4% | ~4,8% | 9,15% | 17,98% | 34,75% |
| `q_proj` | 0,60% | ~2,4% | ~4,8% | 9,12% | 17,89% | 34,60% |
| embedding | 0,63% | 3,37% | 6,54% | 9,36% | 18,63% | 36,36% |
| `lm_head` | 0,59% | 2,41% | 4,77% | 9,00% | 17,75% | 34,31% |

**Implicação:** 4-bit é o piso prático da quantização escalar atual. 3-bit ingênuo praticamente dobra o erro; 2-bit triplica. Não é seguro assumir que 3-bit mantém a qualidade só porque o modelo é grande.

### 5.4 O que não funcionou

| Ideia | Resultado | Conclusão |
|---|---|---|
| Low-rank/SVD | Rank 256 reconstrói com erro ~94,9% (captura ~10% da energia total); rank 32 ~98,2% | **Inviável** para estas matrizes; espectro muito plano |
| Hadamard só nos pesos | Kurtosis cai de 18,5 para 3,0, max cai de 0,98 para 0,061, mas 4-bit fica 9,05% e 3-bit 17,79% | Não melhora o MSE de peso; o valor do Hadamard é para **ativações**, não para pesos isolados |
| Escala ótima por grupo | 4-bit: 9,11% → 8,90% (~2% relativo); 3-bit: 18,01% → 17,59% | Ganho pequeno; não muda de faixa de bits |
| Clipping por percentil | 99% piora (9,57%); 99,9% piora (9,26%) | A cauda não é o único problema; o bulk gaussiano domina |
| Outlier side channel com bitmap | 4-bit + side: 8,58% a 5,50 bpw; 3-bit + side: 18,18% a 4,50 bpw | Overhead de 1,25 bpw não compensa; um formato esparso (posição+valor) poderia reduzir, mas ainda não resolve o bulk |
| Embedding = `lm_head` | Cosine média 0,012; `‖L-E‖/‖L‖` = 141% | Não são compartilháveis; sem delta compression |
| 4-bit `lm_head`/embedding | 9,0–9,4% vs 0,6% do INT8 atual | Risco alto; 6-bit (2,4–3,4%) é um meio-termo mais seguro |

### 5.5 O que pode funcionar

1. **GPTQ/AWQ com calibração**: o erro de peso de 18% em 3-bit não prediz diretamente o erro de saída; GPTQ compensa o erro coluna a coluna usando a Hessiana das ativações. É a única rota realista para 3-bit com qualidade próxima do 4-bit atual.
2. **Alocação de bits por sensibilidade**: usar 4-bit nas matrizes sensíveis e 3-bit nas demais; o ganho médio depende da distribuição de sensibilidade. Sem Hessiana, é chute.
3. **6-bit para `lm_head`/embedding**: 2,4–3,4% de erro, 24% menor que INT8; economiza ~0,63 GB de RAM/disco e ~1,2 ms/token no lm_head (~2% do decode). Ainda é 4–5x pior que INT8; testar KL/top-1.
4. **5-bit para `lm_head`/embedding**: 4,8–6,5% de erro, 36% menor; economiza ~0,95 GB de RAM/disco e ~1,8 ms/token no lm_head (~3% do decode). Mais agressivo.
5. **Atenção:** o embedding é lido por **uma linha por token** (~5 KB); reduzir seus bits economiza RAM/disco, mas **não reduz bytes/token de decode**. O `lm_head` é lido inteiro por token; esse sim reduz tempo.
6. **Quantização de KV/estado**: reduz RAM/tráfego; o erro é no estado recorrente, não nos pesos; testar em contexto longo.
7. **2-bit/Hadamard/outliers**: pesquisa; não é um quick win.

### 5.6 Tamanho e ganho estimado

| Cenário | Camadas | Embed+lmHead | MTP | Total aprox. | Δ vs atual |
|---|---:|---:|---:|---:|---:|
| Atual 4-bit + INT8 | 13,03 GB | 2,61 GB | 0,23 GB | 15,87 GB | — |
| 3-bit GPTQ + INT8 | 9,96 GB | 2,61 GB | 0,23 GB | 12,80 GB | −19,3% |
| 3-bit GPTQ + 6-bit | 9,96 GB | 1,97 GB | 0,23 GB | 12,16 GB | −23,4% |
| 2-bit + INT8 (pesquisa) | 6,90 GB | 2,61 GB | 0,23 GB | 9,74 GB | −38,6% |
| 2-bit + 6-bit (pesquisa) | 6,90 GB | 1,97 GB | 0,23 GB | 9,10 GB | −42,7% |

Ganho de decode (assumindo mesma banda e mesma aceitação; o embedding não entra nos bytes/token porque só uma linha é lida):

- 3-bit: bytes/token base 14,33 → 11,26 GB (−21,4%); MTP3 efetivo ~7,3 → ~5,75 GB; potencial +25–30%.
- 2-bit: bytes/token 14,33 → 8,20 GB (−42,8%); MTP3 ~4,2 GB; potencial +50–70%.
- 6-bit lmhead: bytes/token 14,33 → 14,01 GB (−2,2%); ~+2% no decode. Embedding 6-bit: −0,31 GB de RAM, sem ganho de decode.
- 4-bit lmhead: 14,33 → 13,68 GB (−4,5%); ~+4% no decode, mas risco de qualidade. Embedding 4-bit: −0,65 GB de RAM, sem ganho de decode.

**Sensibilidade (estimativa):**

| Cenário | Bytes/token | Teto a 262 GB/s | Comentário |
|---|---:|---:|---|
| Base 4-bit + INT8 | 14,33 GB | 18,3 tok/s | medido 16,7 GPU |
| 3-bit + INT8 | 11,26 GB | 23,3 tok/s | +27% teórico; GPTQ necessário |
| 2-bit + INT8 | 8,20 GB | 32,0 tok/s | +75% teórico; pesquisa |
| 6-bit lmhead | 14,01 GB | 18,7 tok/s | +2%; risco menor |
| 4-bit lmhead | 13,68 GB | 19,1 tok/s | +4%; risco maior |

No prefill, se o GEMM subir de 8,56 para 12/16/20 TFLOPS, o tempo de 1024 tokens cai de ~7,4 s para ~5,7/4,6/4,0 s (incluindo ~1,5 s de overhead não-GEMM).

---

## 6. Decode especulativo

### 6.1 Medições (contaminadas por outro processo de GPU)

Holdout prompt 0 (`ho_en_systems`, 64 tokens), `gen=96`, `temp=0`, `lmhead=exact_i8`, `maxCtx=2048`:

| Modo | ms/token | tok/s | Passos | tok/passo | MTP acc | NGram acc | Ver ms/passo | MTP ms/passo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 101,44 | 9,86 | 95 | 1,000 | 0/0 | 0/0 | 101,44 | 0,00 |
| mtp3 | 85,04 | 11,76 | 46 | 2,065 | 49/135 (36,3%) | 0/0 | 164,62 | 11,00 |
| mtp4 | 100,42 | 9,96 | 45 | 2,111 | 50/176 (28,4%) | 0/0 | 200,01 | 11,99 |

**Atenção:** havia outro `engine`/`engine-tests` ativo; os tempos absolutos estão ~1,6–2x piores que o perfil limpo. As taxas de aceitação e a ordem relativa são o dado útil.

### 6.2 Interpretação

- MTP3 tem aceitação de ~36% por draft; MTP4 cai para ~28% por draft. O custo do passo cresce mais que o ganho de tokens; **MTP3 é o melhor dos dois**.
- Com o perfil limpo (B=1 60 ms, B=4 66,4 ms) e aceitação ~2,3, o ganho teórico é ~1,9x; o README reporta 28,5–31 tok/s, consistente.
- `EffRead` medido: 14,30 GB/token no base; 7,31 GB/token no mtp3. O ganho vem de amortizar a leitura dos pesos em ~2 tokens por passo.
- **Aumentar B além de 4** (tree6/tree8) aumenta o custo do passo (~83/103 ms no perfil) e só compensa se a aceitação subir proporcionalmente. Precisa de medição limpa com prompts PT/código; o NGram pode ajudar código.
- **NGram no prompt 0 foi 0**; o prompt 0 é inglês/systems. Medir `ho_py_code` para ver o ganho de NGram.
- **Modo adaptativo** faz um command buffer + `waitUntilCompleted` por draft; pode ter overhead de sincronização. Medir limpo.
- **Combinação NGram+MTP**: hoje o código usa NGram se disponível, senão MTP; uma árvore que combine candidatos NGram e MTP pode aumentar a aceitação sem aumentar muito o custo de verificação.

---

## 7. Atenção, DeltaNet e KV cache

### 7.1 Atenção GQA

Qwen3.8-27B: 24 query heads, 4 KV heads, head_dim 256, output gate; **6 query heads compartilham cada KV head**. No decode B=1, `attn_flash_tree` lança 24 threadgroups (um por query head), 256 threads cada. Com 30 cores, isso deixa 24 cores ativos e 8 warps por core (~25% de ocupação); a atenção fica subutilizada.

- Cada query head lê K/V do seu KV head; os 6 query heads do mesmo KV head releem os mesmos dados (com L2 ajudando).
- **Split-K sobre o contexto (FlashDecoding)**: dividir o KV em S chunks, um threadgroup por (head, chunk), e reduzir softmax parcial no final. A 8k, 24 heads × 8 chunks = 192 TGs; melhora ocupação e latência. A 16k, o ganho é maior.
- **Fusão GQA**: um TG processar 2–6 query heads do mesmo KV head, carregando K/V uma vez em shared; reduz tráfego de KV, mas reduz o número de TGs; combinar com split-K.
- **Custo atual**: FlashAttn 1,56 ms a 4k (2,6% do decode); ~3 ms a 8k; ~6 ms a 16k. Um ganho de 2x vale 1–5%.
- **RoPE**: `cos/sin` são calculados por camada/head; pré-computar uma tabela por posição (maxCtx × ropeHalf) elimina SFU repetido; ganho pequeno, mas exato se os valores forem idênticos.

### 7.2 DeltaNet

- 48 camadas DeltaNet, 48 V heads, head_dim 128. O estado `M` é 48×128×128 float = 3,15 MB por slot; 2 slots por camada = 6,29 MB; 48 camadas = **302 MB**; `C` ring = 70,8 MB; total **373 MB**.
- No decode, a recorrência lê/escreve esse estado: ~373 MB de tráfego por token; o perfil DeltaNet 2,36 ms a B=1 está próximo da banda (373 MB / 2,36 ms ≈ 158 GB/s, com reads+writes).
- **FP16/BF16 no estado** reduziria para ~186 MB e ~1,2 ms, mas erro acumulado na recorrência precisa ser testado.
- **INT8 com escala por linha/head** reduziria 4x; risco maior.
- **Low-rank do estado**: a recorrência é rank-1; após T tokens o rank pode crescer, mas o rank efetivo pode ser baixo. Medir SVD do estado após um prompt; se rank 32–64 capturar a maior parte, reduziria muito RAM/tráfego. Não foi medido ainda.
- **Fusão conv+QK+recorrência** reduz dispatches e tráfego intermediário; o DeltaNet é 4% do decode, então o ganho é limitado no base, mas ajuda prefill.

### 7.3 KV cache

- 16 camadas full attention + 2 MTP slots; K+V FP16: `ATTN_KVH(4) × maxCtx × ATTN_HD(256) × 2 bytes × 2 (K/V) × 16 = 65.536 bytes/token` para as camadas + 4.096 bytes/token para MTP.
- A 8k: **576 MB**; a 16k: **1,15 GB**.
- O decode lê todo o KV por token: 576 MB/token a 8k (≈2 ms a 300 GB/s), 1,15 GB/token a 16k (≈4 ms). É 3–7% do decode.
- **FP8/INT8** reduz 2x; 4-bit reduz 4x. O erro entra nos scores de atenção; testar KL/top-1 em contexto longo.
- **Layout**: `[kvh][ctx][hd]` é coalescido; a fusão GQA/split-K pode reduzir leituras duplicadas.

### 7.4 `lm_head` exato por branch-and-bound

O `lm_head_exact_i8.bin` já tem 2048 clusters (`fineC`), offsets (`fineOff`) e ids (`tokIds`). Hoje o modo MIPS seleciona os K clusters de maior score de centroide e faz probe exato só neles; isso é rápido, mas pode perder o argmax. Uma busca **exata** pode usar um limite superior:

```text
para cada cluster c:
  score_centroide(c) = fineC[c] · x
  bound(c) = score_centroide(c) + raio(c) * ||x||
```

- `raio(c)` = maior distância entre uma linha INT8 de c e o centroide `fineC[c]` (calculado no packing; array de 2048 floats = 8 KB).
- Processar clusters em ordem decrescente de `bound`; avaliar as linhas exatas; manter o melhor score `best`.
- Parar quando `bound(c) <= best`; nenhum cluster restante pode superar o melhor. O argmax é **exato**, sem depender de K fixo.
- Para top-k, parar quando `bound(c) <= k-ésimo melhor`.
- O custo inicial é 2048 × 5120 halfs = 20 MB de leitura + 2048 × ||x||; depois só as linhas dos clusters promissores. Em tokens confiantes, poucos clusters são avaliados; em tokens incertos, mais clusters (ainda potencialmente menos que 1,3 GB).
- **Risco:** os centroides em FP16 e as linhas INT8 introduzem erro; o bound precisa de uma margem que cubra o arredondamento para continuar exato. Validar contra o argmax exato em 100+ prompts antes de adotar.
- **Ganho potencial:** o ExactLM8 é 4,94 ms/token (8,2% do decode GPU); se a busca exata ler 20–40% das linhas, economiza 3–4 ms/token (~5–7%).

---

## 8. RAM, startup e artefato

### 8.1 Orçamento de RAM (maxCtx=8192, 5 prefix slots de 1k)

| Item | Tamanho | Observação |
|---|---:|---|
| Pesos mapeados (RSS) | ~14,7 GB | 15,87 GB de bundle; nem todas as páginas residentes |
| Estado Delta vivo | 373 MB | M 302 MB + C 71 MB |
| KV vivo | 576 MB | 16 camadas + MTP |
| `bWarmH` | 160 MiB | prompt até 8192; 320 MiB a 16k |
| Scratch de prefill | 243 MB | `MAX_PREFILL_B=512`; 125 MB se 256 |
| Prefix snapshots (5 × 1k) | ~1,15 GB | 230 MB/slot a 1k; 729 MB/slot a 8k |
| `bExactSc` + sampler + hist | ~10 MB | 8 MB de logits + 2 MB de candidatos |
| **Total aproximado** | **~17 GB** | Pode variar com slots e comprimento |

O README reporta RSS 15,7 GB com `maxCtx=8192`; isso sugere que os 5 slots não estavam todos cheios ou que parte das páginas foi comprimida/evictada. Em uso longo, o prefix cache pode crescer para 3–4 GB.

### 8.2 Prefix cache: o maior overhead controlável

- Cada snapshot copia o estado Delta **inteiro** (não só o prefixo): 159 MB por slot, independente do comprimento. Isso é 5 × 159 MB = 795 MB só de Delta.
- KV é proporcional ao prefixo: 64 KB/token para as 16 camadas + 4 KB/token MTP. A 1k: 68 MB; a 8k: 545 MB.
- Snapshots são copiados com `memcpy` em `dispatch_apply` (`prefix_cache.m`), usando buffers shared; 159 MB + KV por save; pode adicionar dezenas de ms por requisição.
- **Ações:** reduzir default de 5 para 1–2; armazenar Delta em FP16 (80 MB/slot) ou INT8 (40 MB/slot); comprimir KV (FP8/INT8); compartilhar prefixo comum (radix tree) ou recomputar Delta em vez de armazenar; manter prewarm lazy.

### 8.3 `bWarmH` e MTP warmup

- `ensure_warm_buffers` aloca `promptLen × HIDDEN × 4` para guardar o hidden de **todos** os tokens do prompt; o MTP warmup depois lê esses slices.
- A 8k: 160 MiB; a 16k: 320 MiB. Além da RAM, há um blit GPU→GPU de `B × HIDDEN × 4` por chunk e uma segunda passada de leitura no warmup.
- **Ação:** fundir o warmup MTP no loop de prefill: após cada chunk de B tokens, rodar o MTP warmup desse chunk usando `bH` diretamente e os tokens do chunk; eliminar `bWarmH` (ou reduzi-lo a `prefillB`). Isso remove a alocação O(contexto), o blit e uma passada de leitura; ganho de RAM de 160–320 MB e TTFT menor.

### 8.4 Scratch de prefill

- Alocado para `MAX_PREFILL_B=512` (243 MB), mesmo com `prefillB=256` (125 MB). **Ação:** dimensionar os buffers por `cfg.prefillB` arredondado para o tile (64/128), não pelo máximo compile-time. Ganho ~120 MB.
- `bExactSc` 8 MB, `sampleCandBuf` 2 MB; pequenos.

### 8.5 Startup / load time

- Load medido: 11–15 s limpo; 60 s sob contenção. 15,87 GB / 12 s ≈ 1,3 GB/s; o SSD pode entregar mais.
- `load_shader_library` compila MSL em runtime (`newLibraryWithSource`), o que adiciona ~0,5–2 s e exige o compilador Metal no runtime. Não há `xcrun metal` disponível neste ambiente para precompilar offline.
- **Ações:** cache de `MTLBinaryArchive`/metallib em disco após o primeiro boot; prefetch paralelo do bundle (`F_RDADVISE`/`dispatch_io` por chunks); reduzir o bundle (3-bit/6-bit) reduz o load proporcionalmente.
- **Tokenizer**: `bpe_pre_regex` usa `NSRegularExpression`/Foundation e NFC; é correto para Qwen, mas lento e não é C. Para o caminho nativo, substituir por um scanner C gerado a partir do padrão do tokenizer; para chat HTTP, o TS já tokeniza. O padrão de pré-tokenização do `ModelSpec` não é serializado para o C (gap de agnosticismo).

### 8.6 Duplicação de assets

- `tokenizer.json` (~11 MB) + `bpe_encoder.bin` (8,4 MB) + `vocab_decode.bin` (2,8 MB) = ~22 MB com duas representações. O C usa os binários; o TS usa o JSON.
- **Ação:** um `tokenizer.bin` único (ou usar as entradas do bundle no TS) remove ~11 MB e 2 arquivos. Requer um loader binário no TS.

---

## 9. Agnosticismo de modelo e backend

### 9.1 Gaps atuais

1. **Binder/layout Qwen hardcoded**: `qwen-layer.binder.ts` usa `model.language_model.layers.N.*` e `linear_attn.*`; `qwen-layer.layout.ts` define a ordem; `metal_runtime.m` repete os offsets; `cuda_engine_main.cu` repete tudo de novo.
2. **Packer Qwen-only**: `QwenWeightPacker` e `COPIED_ENTRIES` são específicos; `StandardTransformerProfile` só gera config, não pesos.
3. **`q_norm`/`k_norm` obrigatórios**: o template de atenção sempre lê `qNormOff`/`kNormOff`; Llama 3.1 não tem esses tensores. Falta um flag `HAS_QK_NORM` ou síntese de ones.
4. **Tokenizer nativo Qwen**: o regex C é o padrão Qwen; `tokenizer.preTokenizerPattern` existe no `ModelSpec` mas não é usado no C. Llama3 usa outro padrão.
5. **Quantização literal**: `ModelSpec.quantization` fixa `superblock512_q4`, `exact_i8`, `embed f16|b8`; não há registry de codecs (q6, q5, q3, affine, etc.).
6. **Backend por `if`**: `ArtifactAmalgamator` escolhe `metal`/`cuda` por string; não há `BackendEmitter` com validação de ops.
7. **CUDA sem paridade**: não tem MTP, tree, prefix cache, tokenizer/chat/serve; é um motor separado, não o mesmo core.
8. **Experimentos CUDA-only**: `collapse`, `megablock`, `wide-tree` emitem defines para Metal, mas o código Metal não os implementa; pode gerar artefato “configurado” que não faz o que o manifest diz.

### 9.2 Alvo arquitetural

```text
ModelProfile -> ModelSpec + WeightPlan (papéis -> tensores) + LayerPlan (ops por camada)
QuantPlan   -> codec por tensor/matriz (sb512_q4, q6, q3, affine, ...)
BackendEmitter -> Metal / CUDA / CPU (valida ops, compila fontes, define args)
ArtifactLayout -> single-file ou h+c+backend
```

- `WeightPlan`: `embed`, `final_norm`, `lm_head`, e por camada `input_norm`, `post_norm`, `mlp.{gate,up,down}`, `attn.{q,k,v,o,q_norm,k_norm}`, `delta.{qkv,z,out,conv,a_log,dt_bias,norm,in_a,in_b}`.
- `LayerPlan`: lista de ops (RMSNorm, MatMul, RoPE, Attention, SwiGLU, DeltaNet, ...) com shapes e flags; o C pode emitir código straight-line por tipo de camada.
- `LayerLayout`: offsets gerados a partir do `WeightPlan`; o packer e o runtime usam a mesma tabela, eliminando offsets duplicados.
- `QuantCodec`: encoder (TS) + snippet de decode (C/MSL/CUDA) + validação; o plano escolhe bits por matriz.
- `BackendEmitter`: lista de fontes, extensão, args de compilação, ops suportadas; falha cedo se o modelo usa uma op não suportada.
- **Teste de aceitação:** Llama 3.1 8B ponta a ponta (config, pesos, tokenizer Llama3, q/k norm ausente, chat Llama3). O fixture de config já existe em `test/unit/compiler/profile-and-codegen.test.ts`.

---

## 10. Backlog priorizado

Legenda: **Impacto** (H/M/L), **Esforço** (H/M/L), **Risco** (H/M/L), **Confiança** (alta/média/baixa).

### P0 — baixo risco, ganho rápido

| ID | Oportunidade | Evidência | Impacto | Esforço | Risco |
|---|---|---|---|---|---|
| P0-1 | Consolidar artefato em 3 fontes/1 binário; remover tests/repack/plan/spec/chat | 12–14 → 7 arquivos; build 2x menor | M | M | L |
| P0-2 | Protocolo de medição limpo (sem outros engines; AC; 3 repetições) | medições contaminadas | M | L | L |
| P0-3 | Variante de 512 threads/16 SGs no MMA de prefill | 8 warps/core (25% ocupação) | H | M | L |
| P0-4 | Fundir warmup MTP no prefill; eliminar `bWarmH` | 160–320 MB + blit O(contexto) | M | M | L |
| P0-5 | Dimensionar scratch por `prefillB` | 243 MB → 125 MB | M | L | L |
| P0-6 | Prefix cache: default 2 slots + Delta FP16 | 159 MB/slot só de Delta; 5 slots ~0,8 GB + KV | M | M | M |

### P1 — maior ganho, médio risco

| ID | Oportunidade | Evidência | Impacto | Esforço | Risco |
|---|---|---|---|---|---|
| P1-1 | Reescrever GEMM de prefill (double buffer, codebook em threadgroup, store direto, tile 128) | 8,56 TFLOPS; 7,4 s/1024 tok | H (1,5–2,5x TTFT) | H | M |
| P1-2 | Atenção GQA + split-K/FlashDecoding | 24 TGs no B=1; 6 Q/KV; 1,56 ms@4k | M (3–7% decode@8k+) | M | L |
| P1-3 | 6-bit `lm_head`/embedding | 2,4–3,4% erro; -0,63 GB; -1,2 ms/token | M | M | M |
| P1-4 | GPTQ/AWQ 3-bit nas camadas | 18% erro ingênuo; 4-bit atual 9% | H (-19% total, -24% camadas, +25% decode) | H | H |
| P1-5 | `lm_head` exato por branch-and-bound | 4,94 ms/token (8% decode); 2048 clusters existentes | M (5–8% decode greedy) | H | L (exato) |
| P1-6 | Medir tree6/tree8/NGram em prompt de código; ajustar árvore | MTP3 36%/draft; MTP4 28% | M (+10–30%) | M | M |

### P2 — pesquisa / ganho condicional

| ID | Oportunidade | Evidência | Impacto | Esforço | Risco |
|---|---|---|---|---|---|
| P2-1 | Estado Delta FP16/INT8 | 373 MB; 2,36 ms | M (2–4% decode, -190 MB) | M | M |
| P2-2 | KV cache FP8/INT8/4-bit | 576 MB@8k; 1,15 GB@16k | M (2–6% decode, -0,3–0,9 GB) | M | H |
| P2-3 | 2-bit + Hadamard/outliers/PQ | 34% erro ingênuo; Hadamard não ajuda peso | H (-40% tamanho) | H | H |
| P2-4 | Cache/binário de shaders (MTLBinaryArchive) | compilação MSL no startup | M (-0,5–2 s) | M | L |
| P2-5 | Prefetch paralelo do bundle | load 11–15 s (60 s sob carga) | M (até 2x) | M | L |
| P2-6 | Tokenizer binário único | 22 MB duplicados; 2–3 arquivos | L/M | M | L |
| P2-7 | Low-rank do estado Delta | não medido; pesos não são low-rank | M (se rank baixo) | H | H |

### P3 — arquitetura / micro

| ID | Oportunidade | Evidência | Impacto | Esforço | Risco |
|---|---|---|---|---|---|
| P3-1 | `WeightPlan`/`LayerPlan`/`QuantCodec`/`BackendEmitter` | gaps de agnosticismo | H (longo prazo) | H | M |
| P3-2 | Paridade CUDA (MTP/tree/prefix/tokenizer) | CUDA é motor separado | H | H | M |
| P3-3 | ICB/persistent kernels | CPU ~7% do decode base | L/M | H | M |
| P3-4 | Fundir epílogo de prefill B>16 | 4 kernels vs 3 | L/M (5–10% prefill) | M | L |
| P3-5 | Tabela RoPE + fusão de normas | SFU por head/camada | L (1–3%) | L/M | L |
| P3-6 | Acumulação FP16 no MMA | 2x throughput teórico | M | M | H (precisão) |
| P3-7 | Bank-conflict padding/direct store no MMA | shared stride 64 | M | M | L |

---

## 11. Experimentos recomendados (ordem)

1. **Medição limpa** (sem `engine`/`engine-tests` concorrentes; AC; 3 repetições):
   - `--profile --max-ctx=4096` para componentes.
   - Holdout prompts 0/1/2 com `--out` para JSON; modos `base`, `mtp3`, `mtp4`, `adaptive`, `tree6`, `tree8`, `mtp_auto`.
   - Prefill 1024/4096 tokens com `prefillB=64/128/256/512`.
2. **Variante de ocupação do MMA**:
   - Copiar `sb512_mma_b64_64r` para um microbenchmark temporário; variantes 256/512 threads; medir B=64/256; comparar com o kernel atual; verificar token hashes/KL.
3. **Dequant codebook**:
   - Variante com `threadgroup half cb[16]` vs `constant` vs `simd_shuffle`; medir o mesmo microbenchmark.
4. **GPTQ/AWQ 3-bit**:
   - Escolher uma matriz (ex.: `mlp.down_proj`), calibrar com 64–128 prompts, gerar q3; comparar KL/top-1 contra q4 no `engine-tests` (já existe `kl-dump`/`kl`).
   - Se a matriz passar, expandir para todas as camadas; se não, testar 4-bit com escala ótima/AWQ (qualidade, não tamanho).
5. **6-bit lm_head/embedding**:
   - Implementar codec 6-bit (64 níveis) ou usar q6; comparar logits/top-1 vs INT8; medir tempo e RAM.
6. **Branch-and-bound lm_head**:
   - Offline: usar os 2048 centroides/offsets do `lm_head_exact_i8.bin`, calcular raios por cluster, simular a busca exata em 100 prompts; medir quantos clusters/linhas são lidos e confirmar que o argmax é idêntico ao exato.
   - Se promissor, implementar kernel de bounds + probe.
7. **Prefix cache**:
   - Medir RSS com 0/1/2/5 slots em 1k/8k; medir tempo de save/restore; testar Delta FP16 e KV FP8.
8. **Consolidação de arquivos**:
   - Implementar P0-1 depois da aprovação; validar contagem, build, smoke e hash.

---

## 12. Critérios de qualidade e riscos

### 12.1 Gate para mudanças exatas

- Token hash idêntico nos 3 prompts de holdout; se a ordem de soma mudar (tiling/fusão), comparar logits com KL < 1e-6 e top-1 100%.
- Benchmarks de decode/prefill sem regressão >2%.
- Sem vazamento/erro de memória; RSS medido.

### 12.2 Gate para mudanças lossy (3-bit, KV/state, 4/6-bit lm_head)

- KL média e p95 contra o artefato 4-bit atual; idealmente contra BF16 em máquina com >52 GB.
- Top-1 agreement, top-5, perplexity em holdout EN/PT/código.
- Testes de contexto longo (8k/16k): recall, consistência, tool calling.
- Tokens raros/português (o README cita cluster misses em subwords raras).
- Se não houver referência BF16, declarar que a avaliação é **relativa ao 4-bit**, não absoluta.

### 12.3 Riscos conhecidos

- O 4-bit atual já tem ~9% de erro de peso/saída; a qualidade absoluta contra BF16 é desconhecida. Não assumir que “4-bit é lossless”.
- Low-rank e Hadamard de pesos não são a resposta; evitar gastar tempo neles sem dados novos.
- Medições de GPU são sensíveis a processos concorrentes, energia e térmica; registrar condições.
- Pré-compilar shaders pode mudar math mode/arredondamento; validar hashes.
- Prefix cache em FP16/INT8 é lossy no estado recorrente; testar contexto longo.
- CUDA e Metal divergem; qualquer mudança no core precisa de validação nos dois backends.

---

## 13. Fórmulas e números de referência

### 13.1 Roofline

```text
bytes_por_token = bytes_camadas + bytes_lmhead + bytes_embed_por_token
tempo_min = bytes_por_token / banda_memoria
tok/s_max = 1 / tempo_min
```

- Base atual: 13,03 GB + 1,30 GB ≈ 14,33 GB/token.
- 300 GB/s → 47,8 ms → 20,9 tok/s.
- 262 GB/s (medido) → 54,7 ms → 18,3 tok/s.
- Medido 16,7 tok/s GPU; ~91% do roofline medido.

### 13.2 Prefill

```text
FLOPs = 2 × parametros_ativos × tokens
tempo_min = FLOPs / pico_FP16
```

- 24,4 B × 2 × 1024 = 50 TFLOP.
- 28 TFLOPS → 1,79 s; 8,56 TFLOPS → 5,84 s; medido 7,38 s.
- 30% do pico → 2,5x de espaço teórico.

### 13.3 Tamanho

- SB512: 272 bytes / 512 pesos = 4,25 bits/peso.
- 3-bit + escala 16 bits/64 = 3,25 bits/peso.
- 2-bit + escala = 2,25 bits/peso.
- 6-bit + escala = 6,25 bits/peso.
- 5-bit + escala = 5,25 bits/peso.

### 13.4 Prefix cache

- Delta por slot: 48 × 3.145.728 + 48 × 163.840 = 158.859.264 bytes (151,5 MiB).
- KV por token (16 camadas + MTP): 65.536 + 4.096 = 69.632 bytes.
- Snapshot: 158,9 MB + 69,6 KB × len.
- 1k: 230 MB; 4k: 444 MB; 8k: 729 MB; 16k: 1,30 GB.

### 13.5 Estado Delta vivo

- M: 48 × 2 × 48 × 128 × 128 × 4 = 301.989.888 bytes (288 MiB).
- C: 48 × 9 × 10.240 × 4 × 4 = 70.778.880 bytes (67,5 MiB).
- Total: 372.768.768 bytes (355,5 MiB).

### 13.6 Scratch de prefill

- `MAX_PREFILL_B=512`: 243,0 MB.
- `prefillB=256`: 125,5 MB.
- `bGate`/`bUp` são os maiores (35,6 MB cada a 512).

---

## 14. Reprodução

### 14.1 Perfil de componentes

```bash
./artifacts/qwen3.8-27b/bin/engine \
  --weights=artifacts/qwen3.8-27b/model.weights \
  --profile --max-ctx=4096
```

Saída: tabela `LUT4b/DeltaNet/FlashAttn/Norms/ExactLM` e `Sum(Ex)`.

### 14.2 Prefill de 1024 tokens

```bash
IDS=$(python3 -c 'print(",".join(["1000"]*1024))')
for PB in 16 64 256 512; do
  ./artifacts/qwen3.8-27b/bin/engine \
    --weights=artifacts/qwen3.8-27b/model.weights \
    --mode=base --lmhead=exact_i8 --prefill-b=$PB \
    --max-ctx=2048 --gen=1 --temp=0 --prompt-ids="$IDS" 2>&1 | grep '\[metrics\]'
done
```

### 14.3 Modos especulativos (holdout)

```bash
for M in base mtp3 mtp4 adaptive tree6 tree8 mtp_auto; do
  ./artifacts/qwen3.8-27b/bin/engine \
    --weights=artifacts/qwen3.8-27b/model.weights \
    --mode=$M --lmhead=exact_i8 --delta-mode=wy \
    --prefill-b=256 --prefix-cache=0 --max-ctx=2048 \
    --prompt-index=0 --gen=96 --temp=0
done
```

Repetir com `--prompt-index=1` (PT) e `2` (código) e sem outros processos de GPU.

### 14.4 Análise de pesos (Python + NumPy)

O checkpoint BF16 foi lido diretamente dos safetensors; os offsets do header têm 8 bytes de tamanho + JSON, e os `data_offsets` são relativos ao fim do header. Para BF16:

```python
u = np.frombuffer(raw, dtype='<u2')
f32 = (u.astype(np.uint32) << 16).view(np.float32)
```

Matrizes analisadas: `layers.0.mlp.down_proj`, `layers.0.mlp.gate_proj`, `layers.0.linear_attn.in_proj_qkv`, `layers.3.self_attn.q_proj`, `embed_tokens`, `lm_head`. Amostras de 512–2048 linhas; grupos de 64; codebook real de `layer_00.bin` para 4-bit; Lloyd-Max para 3/2-bit; erro Frobenius e erro de saída com `x ~ N(0,1)`.

### 14.5 Observação sobre medições

- Executar com a máquina em AC, sem outros `engine`/`engine-tests` ativos.
- Aquecer uma vez e medir 3 vezes; reportar mediana.
- Registrar `Loaded in`, RSS, `Sum(Ex)`, `tok/s REAL`, `Mean tok/step`.
- Para mudanças de kernel/fusão, comparar token hash e, se diferente, KL dos logits.

---

## 15. Referências de código

- `src/compiler/codegen/artifact-codegen.service.ts` — emissão atual (engine/repack/tests/plan/assets).
- `src/compiler/codegen/artifact-amalgamator.ts` — `buildEngineSource`, `buildRepackSource`.
- `src/compiler/codegen/amalgamator-manifest.ts` — listas `ENGINE_HEADERS`, `ENGINE_SOURCES`, `REPACK_PARTS`, shaders.
- `src/compiler/codegen/model-config-header.emitter.ts` — `ModelConfigHeaderEmitter`.
- `src/compiler/toolchain/clang-metal.adapter.ts` — build de engine/tests/repack.
- `src/compiler/toolchain/nvcc-cuda.adapter.ts` — build CUDA.
- `src/compiler/weights/qwen-layer.binder.ts` — nomes Qwen hardcoded.
- `src/compiler/weights/qwen-layer.layout.ts` — ordem de tensores.
- `src/compiler/weights/qwen-weight.packer.ts` — packer Qwen-only.
- `src/compiler/profiles/qwen35-hybrid.profile.ts` — spec Qwen.
- `src/compiler/profiles/standard-transformer.profile.ts` — config Llama, sem packer.
- `src/compiler/codegen/templates/engine/forward_pass.m` — `ensure_warm_buffers`, MTP warmup, loop de geração.
- `src/compiler/codegen/templates/engine/layer_dispatch.m` — `encode_main_tree_layers`, `run_prefill_segment`.
- `src/compiler/codegen/templates/engine/layer_ops.m` — `encode_sb512`, epílogos.
- `src/compiler/codegen/templates/engine/metal_runtime.m` — `load_shader_library`, buffers, load de pesos.
- `src/compiler/codegen/templates/engine/prefix_cache.m` — snapshots e cópias.
- `src/compiler/codegen/templates/engine/bpe_tokenizer.m` — `NSRegularExpression` e NFC.
- `src/compiler/codegen/templates/shaders/02a_quant_sb512_core.metal` — kernels SB512 (b16/b32/b64).
- `src/compiler/codegen/templates/shaders/04_attention_flash.metal` — `attn_flash_tree`, `attn_flash_prefill_mma`.
- `src/compiler/codegen/templates/shaders/05_lmhead_i8.metal` — exact lm_head, MIPS.
- `src/compiler/codegen/templates/cuda/cuda_engine_main.cu` — motor CUDA separado.
- `src/compiler/ir/model-spec.dto.ts` — enums/literais que limitam agnosticismo.

---

## 16. Conclusão

A maior oportunidade de velocidade de **prefill** é o GEMM SB512: ocupação de 8 warps/core, barriers e dequant com codebook divergente. A maior oportunidade de **decode** é reduzir bytes/token, mas 3-bit não é um ganho automático: o 4-bit atual já está em ~9% de erro e o 3-bit ingênuo em ~18%. O caminho científico é GPTQ/AWQ com calibração e gate de qualidade, começando por uma matriz e comparando KL/top-1 contra o 4-bit.

A maior oportunidade de **RAM** é o prefix cache (estado Delta inteiro por slot) e os buffers `bWarmH`/scratch; juntos podem liberar 0,5–1,5 GB com mudanças localizadas. A maior oportunidade de **arquitetura** é separar `WeightPlan`/`LayerPlan`/`BackendEmitter`/`QuantCodec`, o que também resolve a paridade CUDA e o suporte a Llama.

A consolidação de arquivos é simples e de baixo risco: o artefato pode cair de ~12–14 para 7 (ou 5) arquivos, com um único binário, sem mexer no runtime. O núcleo C pode ser separado do adaptador Metal sem perder o arquivo único de distribuição, se o amalgamador continuar disponível.
