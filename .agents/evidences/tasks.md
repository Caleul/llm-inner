# tasks.md — Plano de execução por bounded context

**Data:** 2026-11-26
**Base:** `.agents/evidences/improvements.md`
**Status:** plano de tarefas; nenhuma implementação foi iniciada por este documento

---

## 0. Como usar este documento

Cada fase é um **bounded context**: todas as tarefas do mesmo domínio ficam juntas. As fases têm dependências entre si, mas tarefas de fases diferentes podem andar em paralelo quando a dependência permitir.

### 0.1 Definição de pronto (DoD)

Uma task só é considerada concluída quando:

- [ ] O código foi implementado no repositório atual, sem quebrar o build.
- [ ] Os critérios de validação da task foram executados e registrados.
- [ ] Testes automatizados foram adicionados/atualizados quando aplicável.
- [ ] `bun run typecheck`, `bun run lint` e a suíte de testes aplicável passam.
- [ ] O artefato foi regenerado e validado quando a mudança afeta codegen/runtime.
- [ ] Mudanças exatas preservam token hash; mudanças lossy passam pelo gate de qualidade.
- [ ] A documentação (README, ADR ou comentário de código) foi atualizada quando necessário.
- [ ] Não há regressão de performance acima dos limites definidos na task.

### 0.2 Protocolo de medição

- Executar com a máquina em AC, sem outros `engine`/`engine-tests` ativos.
- Aquecer uma vez; medir 3 vezes; reportar mediana.
- Registrar `Loaded in`, RSS, `Sum(Ex)`, `tok/s REAL`, `Mean tok/step`, `prefillMs`.
- Para prefill, usar prompt sintético de 1024 IDs repetidos e também um prompt real de 1024 tokens.
- Para decode, usar holdout prompts 0 (EN), 1 (PT) e 2 (código).
- Para mudanças de kernel/fusão, comparar token hash; se mudar, comparar KL dos logits.
- Para mudanças lossy, comparar contra o artefato 4-bit atual e, se possível, contra BF16 em máquina com >52 GB.

### 0.3 Mapa das fases

| Fase | Bounded context | Objetivo | Depende de |
|---|---|---|---|
| 0 | Medição e baseline | medir antes de mudar; congelar referência | — |
| 1 | Empacotamento do artefato | reduzir arquivos, um binário, remover ferramentas de build do runtime | 0 |
| 2 | Runtime C e contrato de backend | núcleo C portátil + adaptador Metal/CUDA | 1 |
| 3 | Pesos e quantização | WeightPlan/LayerPlan, codecs, GPTQ/AWQ, 6-bit | 2 (layout) |
| 4 | Kernels de prefill | ocupação, dequant, tiling, epílogo | 0 |
| 5 | Decode, especulação e atenção | MTP/tree/NGram, GQA/split-K, lm_head exato | 2, 3 |
| 6 | Memória e recursos | prefix cache, KV/Delta, scratch, startup | 2 |
| 7 | Plataformas e agnosticismo | Llama, tokenizer, BackendEmitter, CUDA | 2, 3, 5 |
| 8 | Qualidade e certificação | gates, regressão, long-context, evidência final | todas |

---

## Fase 0 — Medição, baseline e observabilidade

**Bounded context:** performance engineering / quality engineering.
**Objetivo:** criar uma linha de base confiável e um protocolo reproduzível antes de qualquer alteração de runtime.

### F0-T01 — Criar harness de benchmark reproduzível

**Contexto**
As medições atuais foram feitas com comandos manuais e, em parte, com outro `engine`/`engine-tests` concorrente. Isso torna os números de decode não confiáveis.

**Objetivo**
Ter um comando único que execute perfil, prefill, decode especulativo e holdout, com detecção de processos concorrentes e saída JSON.

**Detalhes técnicos**
- Criar `scripts/bench/run-baseline.ts` (ou shell) que:
  - verifica `pgrep -f 'bin/engine|engine-tests'` e aborta se houver concorrência;
  - executa `--profile --max-ctx=4096`;
  - executa prefill de 64/256/1024 tokens com `prefill-b=16/64/256/512`;
  - executa holdout prompts 0/1/2 nos modos `base`, `mtp3`, `mtp4`, `adaptive`, `tree6`, `tree8`, `mtp_auto`;
  - salva JSON + Markdown em `.agents/evidences/bench/<timestamp>/`.
- Incluir metadados: commit, data, máquina, AC/bateria, `Loaded in`, RSS.
- Mediana de 3; descartar a primeira execução (warmup).

**Dependências**
Nenhuma.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] O harness falha com mensagem clara se houver outro engine ativo.
- [ ] Gera JSON válido e tabela Markdown legível.
- [ ] Repetir duas vezes em ambiente limpo produz variação <5% no decode e <3% no prefill.
- [ ] O README documenta o comando.

### F0-T02 — Congelar baseline do artefato atual

**Contexto**
O baseline atual é 15,87 GB, 3 arquivos de código, 5 binários auxiliares e RSS ~14,7 GB. Sem um snapshot formal, não é possível comparar regressões.

**Objetivo**
Registrar arquivos, tamanhos, hashes e métricas do artefato antes das mudanças.

**Detalhes técnicos**
- Gerar `manifest` de baseline com `find`, `shasum`, `du`, `stat`.
- Registrar: `model.weights` 15.872.103.951 bytes; `engine.m`; `engine_tests.m`; `repack.c`; `bin/engine`; `engine-tests`; `repack`; `engine.compat`; `libllm_draft.dylib`.
- Registrar perfil B=1..512 e prefill 1024 tokens.
- Guardar em `.agents/evidences/bench/baseline/`.

**Dependências**
F0-T01.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] O snapshot contém hashes de todos os arquivos de código/binário.
- [ ] Os números batem com `.agents/evidences/improvements.md` dentro de 5%.
- [ ] O baseline é referenciado nas tasks de regressão.

### F0-T03 — Criar harness de qualidade/logits

**Contexto**
O 4-bit atual tem ~9% de erro de peso/saída; não há referência BF16 nesta máquina. A qualidade de 3-bit/6-bit/KV/estado precisa ser medida de forma incremental.

**Objetivo**
Ter um harness que compare logits e tokens entre duas variantes, com KL, top-1, top-5 e perplexity.

**Detalhes técnicos**
- Usar `engine-tests` (`gen`, `kl-dump`, `kl`) ou criar `scripts/quality/compare-logits.ts`.
- Entradas: sequências de referência (holdout prompts 0/1/2 + prompts longos).
- Métricas: KL média/p95, top-1 agreement, top-5 overlap, perplexity, hash de tokens.
- Suportar comparação `q4` vs `q3`, `q4` vs `q6`, `q4` vs KV/state comprimido.
- Documentar que comparações contra q4 são relativas; para absoluto, usar BF16 em máquina com >52 GB.

**Dependências**
F0-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Gera relatório JSON com as métricas por prompt.
- [ ] Comparar q4 com ele mesmo resulta KL 0, top-1 100%.
- [ ] O harness detecta uma diferença artificial (ex.: logits perturbados) com KL > 0.
- [ ] O README documenta o threshold inicial.

### F0-T04 — Instrumentar CPU, GPU e dispatches

**Contexto**
O perfil atual mede GPU por componente, mas não separa CPU de GPU no caminho real. O número de ~692 dispatches/token é estimado.

**Objetivo**
Medir tempo de codificação CPU, tempo de GPU e contagem de dispatches por token.

**Detalhes técnicos**
- Adicionar contadores no runtime (atrás de `--profile` ou `--trace`):
  - tempo de `encode_main_tree_layers`/`run_main_tree`;
  - tempo de `waitUntilCompleted`;
  - número de `setBuffer`, `setBytes`, `dispatchThreadgroups`;
  - tempo de MTP draft/commit.
- Exportar no `[metrics]` ou JSON.
- Comparar com `GPUEndTime - GPUStartTime`.

**Dependências**
F0-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] O relatório mostra CPU vs GPU e dispatches/token.
- [ ] A soma CPU+GPU+overhead fecha com o tempo de parede dentro de 10%.
- [ ] O baseline é atualizado com esses números.

---

## Fase 1 — Empacotamento do artefato e build

**Bounded context:** compiler delivery / artifact packaging.
**Objetivo:** reduzir o artefato ao menor conjunto de arquivos, com um único binário e sem ferramentas de build no runtime.

### F1-T01 — Emitir um único arquivo de código por backend

**Contexto**
O artefato atual tem `engine.m`, `engine_tests.m` e `repack.c`. `engine_tests` e `repack` são ferramentas de build/teste, não runtime.

**Objetivo**
Emitir um único código por backend (`engine.m` no Metal, `engine.cu` no CUDA) ou o layout de 3 arquivos (`engine.h` + `engine.c` + `engine_metal.m`/`engine_cuda.cu`). Remover `engine_tests.m` e `repack.c` do artefato.

**Detalhes técnicos**
- `ArtifactCodegenService.emit`:
  - parar de escrever `repack.c`, `engine_tests.m` e `plan.json`;
  - remover `chat/template.*` e `tokenizer/spec.json` (o manifest já carrega os dados);
  - limpar arquivos obsoletos na raiz (`chat_prefixes.bin`);
  - se layout 3 arquivos: escrever `engine.h`, `engine.c`, `engine_metal.m`/`engine_cuda.cu`.
- `ArtifactAmalgamator`: manter `buildEngineSource` para single-file; adicionar `buildEngineHeader`/`buildEngineCore`/`buildBackend`.
- `artifact-manifest.factory`: tornar `repackSource`/`repackBinary` opcionais e não emitir no layout novo.

**Dependências**
F0-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `find artifacts/<slug>/src -type f` retorna exatamente 1 (single) ou 3 (split) arquivos.
- [ ] Não existe `plan.json`, `spec.json`, `chat/template.*`, `engine_tests.m` ou `repack.c` no artefato.
- [ ] `manifest.json` valida contra o schema e não referencia arquivos removidos.
- [ ] `compiler compile --build --force` funciona no layout escolhido.
- [ ] Smoke prompt funciona.

### F1-T02 — Unificar o binário de runtime

**Contexto**
Hoje o artefato tem `bin/engine`, `bin/engine-tests`, `bin/repack`, além de `engine.compat` e `libllm_draft.dylib` de experimentos.

**Objetivo**
Distribuir apenas `bin/engine` (ou o binário do backend) e remover binários auxiliares do artefato.

**Detalhes técnicos**
- `ClangMetalAdapter.buildArtifact`/`NvccCudaAdapter.buildArtifact`: compilar apenas o engine.
- Remover builds de `engine-tests` e `repack`.
- Auditar `engine.compat`/`libllm_draft.dylib`: manter somente se forem dependências de runtime declaradas; caso contrário, remover do emit/build.
- `BuiltArtifactResult`: `repackBinaries`/`testBinary` opcionais ou removidos.
- Linkar com `-flto` quando o layout tiver múltiplas TUs; validar que não quebra Objective-C/Metal.

**Dependências**
F1-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `find artifacts/<slug>/bin -type f` retorna apenas `engine`.
- [ ] `otool -L bin/engine` não aponta para bibliotecas do repositório/experimentos.
- [ ] `compiler build --force` não compila testes/repack.
- [ ] Smoke prompt e `--profile` funcionam.
- [ ] Tempo de build cai (medir antes/depois).

### F1-T03 — Mover o repack para ferramenta do compilador

**Contexto**
`repack.c` empacota 15 GB e é usado por `compiler weights`; não é necessário no runtime.

**Objetivo**
Construir a ferramenta de repack sob demanda no compilador, sem distribuí-la no artefato.

**Detalhes técnicos**
- Criar `src/compiler/weights/repack-tool.builder.ts`:
  - usar `ArtifactAmalgamator.buildRepackSource(templatesDir, spec, plan)`;
  - escrever em diretório temporário;
  - compilar com `clang`/`cc` conforme plataforma;
  - retornar o caminho do binário temporário.
- `weights.main`: usar o builder quando `manifest.paths.repackBinary` não existir.
- `QwenWeightPacker`: aceitar caminho do binário; não assumir `bin/repack`.
- Remover `repackSource`/`repackBinary` do manifest novo.

**Dependências**
F1-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `compiler weights --checkpoint ... --artifact ... --all` funciona sem `bin/repack`.
- [ ] O bundle gerado é byte-idêntico ao anterior (ou diferenças documentadas).
- [ ] `compiler weights --layer=0` continua funcionando.
- [ ] O artefato não contém `repack.c`/`repack`.

### F1-T04 — Mover o harness nativo para o repositório do compilador

**Contexto**
`engine_tests.m` é copiado para o artefato e recompila o motor inteiro; é uma ferramenta de teste, não runtime.

**Objetivo**
Manter o harness em `test/native/` (ou `src/compiler/native/`) e construir sob demanda no repositório do compilador.

**Detalhes técnicos**
- Mover `templates/tests/engine_tests.m` para `test/native/engine_tests.m`.
- Ajustar `#include "engine.m"`/`engine.h` para o layout escolhido.
- Adicionar script `scripts/native/build-tests.ts` que:
  - gera o artefato de teste em diretório temporário;
  - compila `engine_tests` com o toolchain do backend;
  - executa parity/KL.
- Não copiar o harness para `artifacts/<slug>/src`.

**Dependências**
F1-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `test/native/engine_tests.m` existe e compila contra o engine gerado.
- [ ] `scripts/native/build-tests.ts` produz um binário executável.
- [ ] `parity`/`kl` continuam passando no baseline.
- [ ] O artefato não contém `engine_tests.m`/`engine-tests`.

### F1-T05 — Limpar manifest, assets e arquivos obsoletos

**Contexto**
O manifest ainda referencia `repackSource`, `repackBinary`, `specPath`, `templatePath` e `sourcePath`; o artefato tem `chat_prefixes.bin` obsoleto.

**Objetivo**
Emitir um manifest v2 enxuto, com apenas caminhos usados, e limpar arquivos obsoletos no emit.

**Detalhes técnicos**
- `ArtifactManifestFactory`: remover campos não usados; manter `engineSource`/`engineBinary`/`weights`/`tokenizer.path`/`chat.format`.
- `ArtifactManifestLoader`/`normalizeArtifactPaths`: manter compatibilidade com manifests antigos (campos opcionais).
- `ArtifactCodegenService.emit`: `rm` de `plan.json`, `chat/`, `tokenizer/spec.json`, `chat_prefixes.bin` na raiz.
- `writeAssets`: copiar apenas `tokenizer/tokenizer.json` (até o tokenizer binário da F7-T02).
- Remover/atualizar `templates/Makefile` legado (não é emitido e lista o layout modular antigo).
- Atualizar fixtures/testes de manifest.

**Dependências**
F1-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `manifest.json` valida e não contém caminhos para arquivos inexistentes.
- [ ] Artefato limpo não tem `plan.json`, `chat/`, `tokenizer/spec.json`, `chat_prefixes.bin`.
- [ ] `ArtifactManifestLoader.load` lê manifests antigos e novos.
- [ ] Testes de manifest passam.

### F1-T06 — Validar contagem e estrutura do artefato

**Contexto**
A redução de arquivos precisa ser garantida por teste, não só por inspeção manual.

**Objetivo**
Adicionar teste/CI que valide o conjunto exato de arquivos do artefato e falhe em regressões.

**Detalhes técnicos**
- Teste de codegen (unit/integration) que emite um artefato em temp e compara a lista de arquivos.
- Layout single: 1 código + `manifest.json` + `model.weights` + tokenizer (se existir) + `bin/engine`.
- Layout split: 3 códigos + os mesmos dados.
- Verificar ausência de `plan.json`, `repack.c`, `engine_tests.m`, `chat/template.*`, `tokenizer/spec.json`.
- Documentar a árvore no README.

**Dependências**
F1-T01, F1-T05.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] O teste passa no layout single e split.
- [ ] O teste falha se um arquivo proibido aparecer.
- [ ] README mostra a árvore nova.

### F1-T07 — Modo de distribuição single-file opcional

**Contexto**
O layout de 3 arquivos é melhor para C/extensibilidade, mas a distribuição pode preferir um único `.m`/`.cu`.

**Objetivo**
Permitir `--layout=single|split`, mantendo o mesmo runtime e os mesmos dados.

**Detalhes técnicos**
- `ArtifactCodegenService` aceita `layout`; default `split` (recomendado) ou `single` (mínimo).
- `ArtifactAmalgamator` concatena `engine.h` + `engine.c` + `engine_metal.m` em um `.m` quando single.
- Build adapter detecta o layout por presença de arquivos.
- Manifest registra `paths.layout`.

**Dependências**
F1-T01, F1-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `--layout=single` gera 1 código e compila.
- [ ] `--layout=split` gera 3 códigos e compila.
- [ ] Smoke/hash idênticos nos dois layouts.
- [ ] Tempo de build é comparável.

---

## Fase 2 — Runtime C e contrato de backend

**Bounded context:** runtime architecture / backend contract.
**Objetivo:** separar o núcleo C portátil do adaptador Metal/CUDA, maximizando o código C e permitindo novos backends.

### F2-T01 — Definir o ABI `engine.h`

**Contexto**
Hoje `engine_types.h` contém campos Metal (`id<MTLBuffer>`) e o forward pass é Metal-específico. Não há contrato de backend.

**Objetivo**
Criar `engine.h` com config do modelo, `EngineState`, `LayerLayout` e `BackendOps`, sem headers Metal/CUDA.

**Detalhes técnicos**
- Mover `ModelConfigHeaderEmitter` + tipos comuns para `engine.h`.
- `EngineState`: config, tokens, sampler, prefix cache policy, histórico, `void *backend`.
- `LayerLayout`: offsets de pesos por camada, gerados pelo compilador; sem `id`.
- `BackendOps`: `init`, `load_weights`, `alloc`, `prefill`, `forward_tree`, `mtp_draft`, `commit_delta`, `warmup_mtp`, `save_prefix`, `restore_prefix`, `profile`, `shutdown`.
- `engine.h` deve ser C-compatível (`#ifdef __cplusplus extern "C"`).
- Arrays `static const` de config devem ter linkage único (definir no `.c` ou usar macros).

**Dependências**
F1-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `engine.h` compila em C11 e C++17.
- [ ] Nenhum `#import <Metal/...>` ou `#include <cuda...>` no header.
- [ ] Teste de compilação de um `.c` stub que inclui `engine.h`.
- [ ] `ModelConfigHeaderEmitter` emite as mesmas constantes do baseline.

### F2-T02 — Extrair o núcleo C portátil

**Contexto**
CLI, sampler, chat, prefix cache policy, profiling e tratamento de erros não dependem da GPU.

**Objetivo**
Criar `engine.c` com o loop de geração, CLI, sampler e políticas, chamando `BackendOps`.

**Detalhes técnicos**
- Mover de `main.m`, `sampler.c`, `chat_prefix.c`, `utils.c`, `forward_pass.m` (parte de política) e `prefix_cache.m` (política) para `engine.c`.
- Tokens/chat: manter tokenização como frontend separado (`engine_frontend.c`/`.m`) por causa de NFC/regex; o core recebe IDs.
- `engine_generate` usa `ops->forward_tree`/`mtp_draft`/`commit_delta`.
- Prefix cache: decisão de slots/save/restore no core; cópia GPU via `ops`.
- Repack fora do core (F1-T03).

**Dependências**
F2-T01.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] `engine.c` compila sem Metal/CUDA e sem Foundation.
- [ ] Um backend stub executa `--help`/parse de args.
- [ ] `engine_generate` compila e o fluxo de tokens é testável com stub.
- [ ] Token hash/parity no Metal não muda.

### F2-T03 — Extrair o backend Metal

**Contexto**
`metal_runtime.m`, `layer_ops.m`, `layer_dispatch.m`, `forward_pass.m`, `mtp_engine.m` e `buffers` são Metal-específicos.

**Objetivo**
Mover device, queue, pipelines, buffers, encoders, shaders e cópias para `engine_metal.m`, implementando `BackendOps`.

**Detalhes técnicos**
- `MetalState` contém `id<MTLDevice>`, `queue`, pipelines, buffers, residency set.
- `LayerLayout` do header é mapeado para `LayerPack` (buffers/offsets).
- Implementar `forward_tree`, `prefill`, `mtp_draft`, `commit_delta`, `warmup_mtp`, `save/restore_prefix`, `profile`.
- Manter `encode_*` existentes; mover para o arquivo do backend.
- Shaders: embutidos como string ou `metallib` (F6-T08).

**Dependências**
F2-T01, F2-T02.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] `engine_metal.m` implementa todos os `BackendOps`.
- [ ] Build `clang -fobjc-arc engine.c engine_metal.m -framework Metal -framework Foundation` funciona.
- [ ] Smoke prompt e `--profile` funcionam.
- [ ] Token hash do baseline preservado.

### F2-T04 — Extrair o backend CUDA para o mesmo contrato

**Contexto**
`cuda_engine_main.cu` é um motor separado, sem MTP/tree/prefix cache/tokenizer.

**Objetivo**
Fazer o CUDA implementar `BackendOps` sobre o mesmo core C, reduzindo duplicação e permitindo paridade futura.

**Detalhes técnicos**
- Mover kernels/launches para `engine_cuda.cu`; compilar `engine.c` com `cc -std=c11` e linkar com `nvcc`.
- Mapear `LayerLayout` para `CudaLayerPack`.
- Implementar `prefill`/`forward_tree`; MTP/tree podem retornar `NOT_SUPPORTED` inicialmente, com diagnóstico claro.
- Validar que o core não inclui headers CUDA.

**Dependências**
F2-T01, F2-T02.

**Esforço/Risco**
G / H.

**Critérios de validação**
- [ ] `engine.c` + `engine_cuda.cu` compilam em Linux com CUDA.
- [ ] O core roda com backend CUDA para o caminho base.
- [ ] Ops não suportadas falham com mensagem clara, não silenciosamente.
- [ ] Teste de fumaça CUDA (se GPU disponível).

### F2-T05 — Gerar e consumir o `LayerLayout`

**Contexto**
Os offsets de `layer_XX.bin` estão duplicados em `metal_runtime.m` e `cuda_engine_main.cu`; qualquer mudança exige editar dois lugares.

**Objetivo**
Gerar offsets a partir do `WeightPlan` e usá-los no packer e nos backends.

**Detalhes técnicos**
- `LayerLayout` no `engine.h`: `kind`, `layerIdx`, offsets de norms, conv, aLog, dtBias, headNorm, wA/wB, QMatSB de cada matriz.
- O packer TS usa a mesma ordem/planilha para escrever.
- Backends leem o layout, sem `off += ...` hardcoded.
- Adicionar validação de tamanho/magic no load.

**Dependências**
F2-T01, F3-T01 (WeightPlan).

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] O layout gerado para Qwen é idêntico ao atual (byte offsets).
- [ ] Metal e CUDA usam o layout; não há offsets hardcoded duplicados.
- [ ] Load valida shapes/magic e falha com mensagem clara.
- [ ] Token hash preservado.

### F2-T06 — Testes de contrato com backend stub

**Contexto**
A separação C/backend só é real se o core puder ser compilado/testado sem GPU.

**Objetivo**
Criar um backend stub que implemente `BackendOps` com operações no-op/fake e testes do core.

**Detalhes técnicos**
- `test/native/stub_backend.c` implementa init/alloc/forward retornando tokens determinísticos.
- Testar parse de CLI, sampler, prefix cache policy, fluxo de geração, erros.
- Compilar com `cc -std=c11` sem frameworks.
- Adicionar ao CI.

**Dependências**
F2-T01, F2-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `cc -std=c11 engine.c stub_backend.c` compila sem Metal/CUDA.
- [ ] Testes de CLI/sampler passam.
- [ ] O backend stub não é incluído no artefato final.

### F2-T07 — Medir impacto de LTO/inlining

**Contexto**
A separação em TUs pode perder inlining entre core e backend.

**Objetivo**
Garantir que a divisão não regride decode/prefill.

**Detalhes técnicos**
- Compilar com `-flto` e sem; medir decode/prefill.
- Se necessário, manter funções quentes no backend e usar `static inline` no header para utilitários.
- Comparar `Sum(Ex)` e tempo de parede.

**Dependências**
F2-T03, F2-T06.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Regressão de decode <2% e prefill <2% vs baseline.
- [ ] Se `-flto` não ajudar, documentar e manter a configuração vencedora.
- [ ] Build determinístico.

---

## Fase 3 — Pesos e quantização

**Bounded context:** weights / quantization / model IR.
**Objetivo:** tornar o packing agnóstico a modelo, formalizar codecs e buscar compressão com qualidade controlada.

### F3-T01 — Criar `WeightPlan` e `LayerPlan`

**Contexto**
`QwenLayerBinder`, `QwenLayerWriter` e `qwen-layer.layout` codificam nomes/ordem Qwen; `StandardTransformerProfile` não tem packer.

**Objetivo**
Definir um plano de papéis→tensores e ops por camada, consumido por packer e codegen.

**Detalhes técnicos**
- `WeightPlan`: `embed`, `finalNorm`, `lmHead`, e por camada `inputNorm`, `postNorm`, `mlp.{gate,up,down}`, `attn.{q,k,v,o,qNorm,kNorm}`, `delta.{...}`.
- `LayerPlan`: kind + ops (RMSNorm, MatMul, RoPE, Attention, SwiGLU, DeltaNet) + shapes/flags.
- `ModelProfile` fornece o plano; Qwen e standard transformer implementam.
- `LayerLayout` (F2-T05) é derivado do `WeightPlan`.
- Validar tensores ausentes/duplicados no plan.

**Dependências**
F2-T01.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] Qwen gera o mesmo layout/bytes do packer atual.
- [ ] O plano de Llama (fixture) é gerado sem tensores Qwen.
- [ ] Erros de tensor ausente apontam o papel e o nome esperado.
- [ ] Testes unitários do binder/plan.

### F3-T02 — Consolidar o packer genérico/standalone

**Contexto**
Há trabalho em andamento: `qwen-weight.packer.ts` foi alterado, `qwen-standalone.packer.ts`, `lmhead-exact-i8.packer.ts` e `sb512-codebook.ts` foram adicionados. O packer ainda tem nomes Qwen e não é genérico.

**Objetivo**
Consolidar o packer para operar a partir do `WeightPlan`, com ou sem bundle de origem, e cobrir embed/final norm/MTP/lm_head.

**Detalhes técnicos**
- Mover `QwenWeightPacker` para `WeightPacker` genérico; manter Qwen como profile.
- `packAll` usa `WeightPlan`; `packLayer` usa `LayerPlan`.
- Standalone: gerar `embed`, `final_norm`, `mtp_layer`, `lm_head_exact_i8` a partir do checkpoint (já iniciado).
- `lmhead-exact-i8.packer` valida shapes/dtype, trata tied embeddings, e gera clusters/offsets.
- `qwen-standalone.packer` deve usar `WeightPlan` e não nomes fixos.
- Empacotar em `outDir` e chamar repack tool (F1-T03).

**Dependências**
F3-T01, F1-T03.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] Packing standalone Qwen gera bundle com os mesmos tamanhos/shapes do atual (hash pode diferir se codebook novo; documentar).
- [ ] `packAll` funciona com e sem `sourceBundle`.
- [ ] `lm_head_exact_i8.bin` valida magic/vocab/hidden/cFine.
- [ ] Teste de pack de uma camada + load no engine.

### F3-T03 — Criar registry de `QuantCodec`

**Contexto**
`ModelSpec.quantization` fixa `superblock512_q4`, `exact_i8`, `embed f16|b8`; adicionar q6/q5/q3 exige mudanças espalhadas.

**Objetivo**
Definir codecs plugáveis com encoder TS, decode C/MSL/CUDA e metadados.

**Detalhes técnicos**
- Interface `QuantCodec`:
  - `id` (`sb512_q4`, `sb512_q6`, `sb512_q3`, `q8`, `f16`, ...);
  - `encode(tensor, plan) -> Buffer`;
  - `decodeSnippet(lang)`/`meta`;
  - `bytesPerWeight`, `requiresCodebook`.
- `QuantPlan` por matriz/tensor; `ModelSpec.quantization` referencia codecs.
- `ModelConfigHeaderEmitter` emite `#define`/enum do codec.
- Runtime seleciona o kernel por codec; falha cedo se não suportado.

**Dependências**
F3-T01.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] Qwen q4 atual continua idêntico.
- [ ] Um codec q8/f16 trivial passa round-trip encode/decode.
- [ ] O runtime rejeita codec não suportado com mensagem clara.
- [ ] Testes unitários por codec.

### F3-T04 — Consolidar codebook/scale do SB512

**Contexto**
`fitSb512Codebook` foi adicionado; o codebook real é por matriz e a escala é `maxAbs` por grupo. A análise mostra que escala ótima reduz ~2% e clipping/outlier não compensa no formato atual.

**Objetivo**
Validar o codebook fitting e decidir se ele entra no packing default, com gate de qualidade.

**Detalhes técnicos**
- `fitSb512Codebook`: k-means 16 níveis, init simétrico, amostragem de grupos; validar determinismo.
- Comparar codebook antigo vs novo em matrizes representativas: erro Frobenius, erro de saída, KL/top-1.
- Considerar escala ótima por grupo (least squares) como opção; não usar clipping/outlier sem evidência.
- Registrar no `QuantPlan` o codebook usado; hash para reprodutibilidade.

**Dependências**
F3-T02, F0-T03.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Codebook fitting é determinístico para o mesmo input.
- [ ] Erro Frobenius não piora vs codebook atual; idealmente melhora.
- [ ] KL/top-1 vs q4 atual dentro do gate (proposta: KL <0,01, top-1 ≥99,5%).
- [ ] Packing completo reproduzível.

### F3-T05 — Pipeline GPTQ/AWQ para 3-bit

**Contexto**
3-bit ingênuo tem ~18% de erro de peso; 4-bit atual ~9%. A única rota realista é compensação de erro com calibração.

**Objetivo**
Implementar/experimentar GPTQ (ou AWQ) em uma matriz, medir KL/top-1, e decidir go/no-go para todas as camadas.

**Detalhes técnicos**
- Coletar ativações de calibração (64–128 prompts) para a matriz alvo.
- GPTQ: Hessiana `H = XᵀX`, damping, Cholesky, quantização coluna a coluna com compensação.
- AWQ: escalas por canal baseadas em magnitude de ativação; mais simples.
- Codec q3: 8 níveis + escala; opcional outlier side channel esparso.
- Comparar q3-GPTQ vs q4 atual: erro de peso, KL, top-1, perplexity.
- Se passar em uma matriz, expandir por camada; medir tempo de packing.

**Dependências**
F3-T03, F3-T04, F0-T03.

**Esforço/Risco**
G / H.

**Critérios de validação**
- [ ] Uma matriz q3-GPTQ tem KL média <0,05 e top-1 ≥98% vs q4 (threshold inicial; ajustar com o gate).
- [ ] O packing é reproduzível e documentado.
- [ ] Se falhar, registrar no-go com números e não expandir.
- [ ] Se passar, todas as camadas q3 mantêm o gate e reduzem ~24% das camadas.

### F3-T06 — Codecs 6-bit e 5-bit para lm_head/embedding

**Contexto**
4-bit lm_head/embed tem ~9–12% de erro; 6-bit ~2,4–3,4%; 5-bit ~4,8–6,5%. O lm_head é lido inteiro por token; o embedding só uma linha.

**Objetivo**
Adicionar q6/q5 para lm_head/embedding e medir qualidade/velocidade/RAM.

**Detalhes técnicos**
- Codec 6-bit (64 níveis) e 5-bit (32 níveis), escala por grupo/linha, codebook Lloyd.
- Incluir q4 como experimento de go/no-go (maior ganho de tempo/RAM, maior risco); não usar como default sem gate.
- lm_head: manter clusters/offsets e busca exata; compatível com branch-and-bound (F5-T04).
- Embedding: q6/q5/q4; a primeira RMSNorm cancela escala global, mas não erro por grupo.
- Medir: tamanho, tempo do lm_head, KL/top-1 vs INT8 e vs q4.

**Dependências**
F3-T03, F3-T02.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] q6 lm_head reduz ~0,31 GB e mantém KL <0,01/top-1 ≥99,5% vs INT8.
- [ ] q5 reduz ~0,47 GB com KL <0,03/top-1 ≥99% (ou no-go documentado).
- [ ] q4 reduz ~0,65 GB com KL <0,05/top-1 ≥98% (ou no-go documentado; não default sem gate).
- [ ] Embedding q6/q5/q4 mede impacto em tokens raros/PT.
- [ ] O runtime valida o formato.

### F3-T07 — Pesquisa de 2-bit, Hadamard e PQ (go/no-go)

**Contexto**
2-bit escalar tem ~34% de erro; Hadamard só nos pesos não melhora MSE; low-rank não se sustentou. Antes de investir, é preciso um gate claro.

**Objetivo**
Explorar alternativas com critérios de go/no-go, sem comprometer o roadmap principal.

**Detalhes técnicos**
- Avaliar:
  - Hadamard/rotação aplicada a **ativações** + quantização de ativação (não só peso);
  - product quantization/VQ com codebooks compartilhados;
  - outlier side channel esparso (posição+valor, overhead <0,1 bpw);
  - low-rank + resíduo quantizado em matrizes específicas.
- Medir erro de saída/KL, não só Frobenius.
- Timebox: se não bater o gate, documentar no-go.

**Dependências**
F3-T03, F0-T03.

**Esforço/Risco**
G / H.

**Critérios de validação**
- [ ] Relatório com erro/KL/tamanho para cada abordagem.
- [ ] Go somente se 2-bit atingir KL <0,05/top-1 ≥98% vs q4 com tamanho ≤50% do q4.
- [ ] No-go documentado para low-rank/Hadamard de peso se repetir os resultados atuais.

---

## Fase 4 — Kernels de prefill (Metal)

**Bounded context:** GPU kernels / performance engineering.
**Objetivo:** reduzir o TTFT atacando o GEMM SB512, que é ~95% do prefill e está a ~30% do pico.

### F4-T01 — Variante de 512 threads/16 SGs no MMA

**Contexto**
`sb512_mma_b64_64r` usa 128 threads (4 SGs) e 16 KB de shared; com 32 KB por core, isso limita a 2 TGs/core = 8 warps/core (25% de ocupação). É a hipótese prioritária para o prefill.

**Objetivo**
Implementar uma variante com 512 threads/16 SGs, tile 64×64, 4 acumuladores por SG, e medir contra o kernel atual.

**Detalhes técnicos**
- SG grid 4×4; `sr=(sg>>2)*16`, `sc=(sg&3)*16`; `acc[2][2]`.
- X load com 512 threads (2 half4/thread); dequant com 128/256 threads.
- Shared 16 KB (sW 8 KB + sX 8 KB); 2 TGs/core.
- Microbenchmark com weights sintéticos (rows 5120, cols 5120, nSB 10) e B=64/256.
- Integrar atrás de flag/define; comparar token hash.

**Dependências**
F0-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Microbenchmark: ≥15% de ganho no GEMM a B=256 (meta ideal 30–50%).
- [ ] Prefill 1024 tokens: ≥10% de ganho sem regressão de decode.
- [ ] Token hash idêntico ou KL <1e-6.
- [ ] Sem erros de compilação/shared memory.

### F4-T02 — Otimizar dequant do codebook

**Contexto**
O codebook de 16 halfs está em `constant` e é indexado com códigos divergentes por lane; memória constant pode serializar acessos.

**Objetivo**
Testar codebook em `threadgroup` ou `simd_shuffle` e medir dequant/MMA.

**Detalhes técnicos**
- Variante A: copiar CB16 para `threadgroup half cb[16]` no início do kernel.
- Variante B: carregar CB16 em vetores (`half4` x4) e usar `simd_shuffle`/permute.
- Variante C: manter constant (baseline).
- Medir no microbenchmark de F4-T01, B=64/256, com e sem a variante de 512 threads.
- Cuidado com bank conflicts e uso de shared.

**Dependências**
F4-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Medição mostra qual variante é mais rápida; documentar.
- [ ] Se ganho ≥5%, integrar no kernel default.
- [ ] Token hash/KL preservado.
- [ ] Shared memory dentro de 32 KB.

### F4-T03 — Store direto, padding e bank conflicts

**Contexto**
O kernel usa `sO` (16 KB) para armazenar a saída e shared stride 64, que pode causar conflitos de banco; remover `sO` libera shared.

**Objetivo**
Testar store direto dos acumuladores para global, padding de `sW`/`sX` e impacto em ocupação/throughput.

**Detalhes técnicos**
- Store direto de `acc[i][j]` para global com índices corretos; comparar coalescência.
- Padding `64+8` halfs em sW/sX; medir bank conflicts/throughput.
- Se `sO` for removido, testar 2–4 TGs/core.
- Validar precisão/ordem de escrita.

**Dependências**
F4-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Microbenchmark: ≥5% de ganho ou justificativa de no-go.
- [ ] Saída correta em B=64/256 (comparar com kernel atual).
- [ ] Shared memory/occupancy medidos.

### F4-T04 — Double buffering / async copy

**Contexto**
O kernel tem dois `threadgroup_barrier` por grupo de 64 colunas e não sobrepõe carga de X/pesos com MMA.

**Objetivo**
Testar pipeline de 2 estágios (8 KB W + 8 KB X por estágio) ou `simdgroup_async_copy` para reduzir stalls.

**Detalhes técnicos**
- Shared 2×16 KB = 32 KB; 1 TG/core; medir se o ganho de overlap compensa a perda de ocupação.
- Alternativa: async copy sem double buffer, mantendo 2 TGs/core.
- Comparar com F4-T01 (512 threads).
- Manter ordem de acumulação para bit-exactness.

**Dependências**
F4-T01.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Microbenchmark e prefill medidos; ganho ≥5% ou no-go.
- [ ] Token hash/KL preservado.
- [ ] Sem race conditions; validar com múltiplas execuções.

### F4-T05 — Epílogo fundido no prefill B>16

**Contexto**
`useEpi` só vale até B=16; prefill usa `sb512` + `res_add_rmsnorm` + gate/up + swiglu + down em kernels separados.

**Objetivo**
Estender `sb512_res`/`sb512_gate_up_swiglu` para B=32/64 e reduzir dispatches/tráfego intermediário.

**Detalhes técnicos**
- Adicionar kernels `b32`/`b64` para res+rm e gate+up+swiglu.
- Ajustar `encode_main_tree_layers` para `useEpi` em prefill.
- Medir prefill e qualidade.
- Cuidado com shared/occupancy.

**Dependências**
F4-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Prefill 1024 tokens: ≥5% de ganho.
- [ ] Token hash/KL preservado.
- [ ] Sem regressão em B=16.

### F4-T06 — Acumulação FP16 e auto-tuning de tile/prefillB

**Contexto**
O MMA usa acumulação FP32; FP16 pode dobrar throughput, mas muda precisão. O prefillB=256 é o melhor medido, mas tiles maiores podem ajudar.

**Objetivo**
Avaliar `simdgroup_half8x8` e auto-tuning de `prefillB`/tile por tamanho de prompt.

**Detalhes técnicos**
- Variante `simdgroup_half8x8` com acumulação FP16; comparar erro/KL e throughput.
- Testar `prefillB=64/128/192/256/384/512` por comprimento de prompt.
- Se FP16 não passar no gate, manter FP32 e documentar.
- Se auto-tuning, escolher B por heurística (ex.: 256 para >512, 128 para <512).

**Dependências**
F4-T01, F0-T01.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] FP16: ganho ≥10% e KL <0,01/top-1 ≥99,5% vs FP32; senão no-go.
- [ ] Auto-tuning: prefill mediano melhor ou igual ao B=256 fixo.
- [ ] Sem regressão de decode.

---

## Fase 5 — Decode, especulação e atenção

**Bounded context:** inference runtime / decoding.
**Objetivo:** aumentar tokens por leitura de pesos e reduzir custo de atenção/lm_head.

### F5-T01 — Benchmark limpo e tuning dos modos especulativos

**Contexto**
As medições atuais de MTP3/MTP4 estão contaminadas; a aceitação é ~36%/draft no MTP3 e ~28% no MTP4. Tree/NGram/adaptive não foram medidos limpos.

**Objetivo**
Medir todos os modos em ambiente isolado e escolher o default por tipo de prompt.

**Detalhes técnicos**
- Usar F0-T01; prompts 0/1/2; gen 96/128; temp 0.
- Modos: base, mtp3, mtp4, adaptive, tree6, tree8, mtp_auto.
- Registrar tok/s, tok/step, MTP/NGram acc, draft prop/acc, ver/mtp ms.
- Testar NGram em prompt de código (2).
- Definir default no `ModelSpec.tuning`/serve config.

**Dependências**
F0-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Mediana de 3 por modo/prompt, sem concorrência.
- [ ] Relatório mostra qual modo vence em EN/PT/código.
- [ ] Default escolhido tem ganho ≥10% vs base e não regride em PT.
- [ ] Dados anexados em `.agents/evidences/bench/`.

### F5-T02 — Combinar NGram + MTP em uma árvore

**Contexto**
O código usa NGram se disponível, senão MTP; não combina os dois. NGram ajuda código; MTP ajuda texto geral.

**Objetivo**
Gerar candidatos NGram e MTP no mesmo passo e verificar em uma árvore, aumentando a aceitação.

**Detalhes técnicos**
- Coletar até N candidatos NGram e M drafts MTP; montar `inBatch/parent/depth/ancMask`.
- Verificar com árvore existente (B≤8/16).
- Medir aceitação e custo; comparar com modos atuais.
- Cuidado com duplicatas e caminhos.

**Dependências**
F5-T01.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] Ganho de tok/s ≥10% em prompt de código vs MTP3 atual.
- [ ] Sem regressão >2% em EN/PT.
- [ ] Token hash preservado (verificação exata).
- [ ] Relatório de aceitação por tipo.

### F5-T03 — GQA + split-K/FlashDecoding

**Contexto**
24 query heads compartilham 4 KV heads (6:1); no decode B=1 são 24 TGs com 256 threads, ~25% de ocupação. A 8k/16k a atenção cresce.

**Objetivo**
Aumentar paralelismo e reutilização de K/V na atenção de decode.

**Detalhes técnicos**
- Split-K: dividir contexto em S chunks por head; softmax parcial + redução final.
- GQA fusion: processar 2–6 query heads do mesmo KV head por TG, carregando K/V uma vez.
- Testar S=2/4/8; comparar latência e tráfego de KV.
- Manter ordem de soma para bit-exactness quando possível.

**Dependências**
F2-T03.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] FlashAttn a 8k/16k: ≥20% de redução de tempo.
- [ ] Decode end-to-end: ≥3% de ganho a 8k, ≥5% a 16k.
- [ ] Token hash/KL preservado.
- [ ] Sem regressão a 4k/B=1.

### F5-T04 — `lm_head` exato por branch-and-bound

**Contexto**
O ExactLM8 lê 1,3 GB/token (4,94 ms; 8% do decode). O arquivo já tem 2048 clusters/offsets/ids; o MIPS atual é aproximado.

**Objetivo**
Implementar busca exata por limite superior (centroide + raio), reduzindo linhas lidas sem perder o argmax.

**Detalhes técnicos**
- Adicionar `raio[c]` ao `lm_head_exact_i8.bin` (2048 floats) calculado no packing.
- `bound(c) = fineC[c]·x + raio[c]·||x||`; processar clusters em ordem decrescente; parar quando bound ≤ best.
- Margem para erro FP16/INT8.
- Protótipo offline em Python/TS com 100 prompts para medir clusters/linhas e confirmar argmax exato.
- Depois, kernel GPU/CPU híbrido.

**Dependências**
F3-T02, F5-T01.

**Esforço/Risco**
G / L (se exato).

**Critérios de validação**
- [ ] Protótipo confirma argmax idêntico ao exato em 100+ prompts.
- [ ] Linhas lidas caem ≥50% em tokens confiantes, sem misses.
- [ ] ExactLM8: ≥30% de redução no tempo em greedy.
- [ ] Funciona com q6/q5 (F3-T06) mantendo margem.

### F5-T05 — RoPE table e fusões exatas

**Contexto**
`cos/sin` são calculados por camada/head; há fusões de norma/lm_head possíveis.

**Objetivo**
Pré-computar RoPE e fundir operações exatas de baixo risco.

**Detalhes técnicos**
- Tabela `cos/sin` por posição (maxCtx × ropeHalf) em FP32; carregar no init.
- Substituir cálculo em `attn_flash_tree`/prep por lookup.
- Fusões: `rmsnorm+scale` quando B≥16; `final_norm+lm_head` se preservar arredondamento.
- Validar token hash/KL.

**Dependências**
F2-T03.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Token hash idêntico ou KL <1e-6.
- [ ] Decode: ≥1% de ganho; prefill ≥2%.
- [ ] Tabela não aumenta RSS de forma relevante (<10 MB a 16k).

### F5-T06 — ICB/persistent kernels (opcional)

**Contexto**
O CPU overhead é ~7% no decode base (~692 dispatches/token); não é o gargalo principal, mas pode reduzir jitter e ajudar modos com muitas sincronizações.

**Objetivo**
Avaliar ICB/persistent kernels como otimização opcional.

**Detalhes técnicos**
- Medir CPU vs GPU com F0-T04.
- Protótipo de ICB para um subconjunto (ex.: bloco MLP) ou kernel persistente.
- Comparar complexidade vs ganho.
- Não bloquear outras fases.

**Dependências**
F0-T04, F2-T03.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] Ganho ≥3% no decode ou no modo adaptativo; senão no-go.
- [ ] Sem regressão de qualidade.
- [ ] Manutenibilidade aceitável (documentar).

---

## Fase 6 — Memória e recursos

**Bounded context:** runtime resource management.
**Objetivo:** reduzir RSS, pressão de memória e tempo de startup sem perder qualidade.

### F6-T01 — Política de prefix cache e orçamento de slots

**Contexto**
Cada snapshot Delta custa ~159 MB (estado inteiro) + KV proporcional; 5 slots podem usar 1–3,6 GB. O default de tuning é 5.

**Objetivo**
Definir default por orçamento de RAM e evitar crescimento descontrolado.

**Detalhes técnicos**
- Medir RSS/tempo de save/restore com 0/1/2/5 slots em 1k/8k.
- Definir default (proposta: 2) e limite por `maxCtx`/RAM.
- Melhorar LRU/pinning; evitar slots vazios; logar custo.
- Expor `--prefix-cache` e documentar.

**Dependências**
F2-T03.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] 5 slots a 8k não excedem o orçamento definido (ex.: ≤2 GB).
- [ ] Hit rate de chat não piora >5% com default 2.
- [ ] Save/restore medidos e documentados.
- [ ] Sem vazamento de memória.

### F6-T02 — Comprimir snapshots do prefix cache

**Contexto**
Delta é FP32 (159 MB/slot); KV é FP16. Comprimir reduz RAM e cópia.

**Objetivo**
Testar Delta FP16/INT8 e KV FP8/INT8 nos snapshots, mantendo qualidade no restore.

**Detalhes técnicos**
- Delta M/C: FP16 (80 MB/slot) e INT8 com escala por head (40 MB/slot).
- KV snapshot: FP8/INT8 com escala por head/grupo.
- Manter estado vivo em FP32; comprimir só o snapshot.
- Medir erro no restore (KL/top-1) em contexto longo.

**Dependências**
F6-T01, F0-T03.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Delta FP16 reduz ≥40% da RAM do snapshot e mantém KL <0,02/top-1 ≥99% após restore.
- [ ] KV FP8 reduz 50% e mantém KL <0,03/top-1 ≥99%.
- [ ] Se falhar, manter FP32/FP16 e documentar.

### F6-T03 — Radix tree / compartilhamento de prefixo

**Contexto**
Chat multi-turno compartilha system prompt/tools; snapshots duplicam o mesmo prefixo.

**Objetivo**
Compartilhar prefixos comuns e reduzir RAM/hit cost.

**Detalhes técnicos**
- Radix tree de tokens → snapshot; copy-on-write ou reconstrução de sufixo.
- Delta state é o desafio (matriz completa); avaliar compartilhar só KV e recomputar Delta, ou snapshots por nó.
- Medir hit rate e RAM.
- Pesquisa; go/no-go.

**Dependências**
F6-T01, F6-T02.

**Esforço/Risco**
G / H.

**Critérios de validação**
- [ ] Em 5 conversas com system prompt comum, RAM cai ≥30% vs slots independentes.
- [ ] Hit rate não piora.
- [ ] Qualidade no restore preservada.
- [ ] Se não compensar, documentar no-go.

### F6-T04 — Precisão do estado DeltaNet

**Contexto**
Estado vivo = 373 MB; leitura/escrita ~2,36 ms no decode. FP16 reduziria ~50%; INT8 ~75%.

**Objetivo**
Testar FP16 e INT8 (escala por head) no estado M/C, com gate de qualidade.

**Detalhes técnicos**
- `bufDeltaM`/`bufDeltaC` em FP16; kernels de recorrência/commit ajustados.
- INT8 com escala por head/linha; quantização/dequantização no update.
- Medir erro acumulado em 1k/8k/16k.
- Comparar RAM, tempo e KL/top-1.

**Dependências**
F2-T03, F0-T03.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] FP16: RAM -50%, tempo -30–50%, KL <0,02/top-1 ≥99% em 8k.
- [ ] INT8: RAM -75%, KL <0,05/top-1 ≥98% (ou no-go).
- [ ] Sem divergência em contexto longo.

### F6-T05 — Compressão do KV cache vivo

**Contexto**
KV vivo = 576 MB a 8k/1,15 GB a 16k; leitura/token é 3–7% do decode.

**Objetivo**
Testar FP8/INT8/4-bit no KV vivo, com escala por head/grupo.

**Detalhes técnicos**
- Layout atual `[kvh][ctx][hd]` FP16; adicionar escala e códigos.
- Atenção lê/dequantiza no kernel; cuidado com custo de dequant.
- Medir latência e qualidade em 8k/16k.
- Prefix snapshots usam o mesmo formato (F6-T02).

**Dependências**
F2-T03, F0-T03.

**Esforço/Risco**
M / H.

**Critérios de validação**
- [ ] FP8: RAM -50%, decode ≥2% melhor a 8k, KL <0,03/top-1 ≥99%.
- [ ] 4-bit: RAM -75%, KL <0,05/top-1 ≥98% (ou no-go).
- [ ] Testes de contexto longo/recall.

### F6-T06 — Fundir warmup MTP no prefill e eliminar `bWarmH`

**Contexto**
`bWarmH` guarda o hidden de todos os tokens do prompt (160 MB a 8k, 320 MB a 16k) e é relido no warmup MTP, além de um blit GPU→GPU.

**Objetivo**
Aquecer o KV MTP chunk a chunk durante o prefill, usando `bH` diretamente, e eliminar/reduzir `bWarmH`.

**Detalhes técnicos**
- Em `run_prefill_segment`, após cada chunk, chamar `warmup_mtp_kv_range` com `bH` e tokens do chunk.
- Ajustar offsets de hidden/token; manter `lastH` para o próximo segmento.
- Remover `bWarmH`/`bWarmTok` ou reduzi-los a `prefillB`.
- Cuidado com `splitSaveLen`/prefix cache e MTP warmup já feito.

**Dependências**
F2-T03.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] RAM: -160 MB a 8k / -320 MB a 16k.
- [ ] TTFT: sem regressão; ideal -5%.
- [ ] Token hash/KL preservado.
- [ ] Prefix cache/MTP continuam corretos.

### F6-T07 — Dimensionar scratch de prefill por `prefillB`

**Contexto**
Os buffers são alocados para `MAX_PREFILL_B=512` (243 MB) mesmo com `prefillB=256` (125 MB).

**Objetivo**
Alocar dinamicamente conforme `cfg.prefillB` arredondado para o tile, com cap em 512.

**Detalhes técnicos**
- Substituir `MAX_PREFILL_B` nos tamanhos de buffer por `ctx->cfg.prefillB` arredondado.
- Validar `--prefill-b` e defaults; manter buffers de segurança para o último chunk.
- Medir RSS e prefill.

**Dependências**
F2-T03.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] RSS cai ~120 MB com prefillB=256.
- [ ] Prefill não regride.
- [ ] `--prefill-b=512` continua funcionando.

### F6-T08 — Startup: cache de shaders, prefetch e tokenizer único

**Contexto**
Load 11–15 s limpo; compilação MSL em runtime; 22 MB de assets duplicados.

**Objetivo**
Reduzir startup e duplicação de assets.

**Detalhes técnicos**
- `MTLBinaryArchive`/metallib cache em disco após o primeiro boot; fallback para source.
- Prefetch paralelo do bundle (`F_RDADVISE`/`dispatch_io` por chunks) antes do load.
- Tokenizer binário único (ver F7-T02) ou usar entradas do bundle no TS; remover `tokenizer.json` duplicado.
- Medir `Loaded in` e RSS.

**Dependências**
F2-T03, F7-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Segundo boot: ≥20% mais rápido (cache de shaders).
- [ ] Load não regride no primeiro boot.
- [ ] Assets caem ~11 MB e 2 arquivos.
- [ ] Tokenização idêntica.

---

## Fase 7 — Plataformas e agnosticismo

**Bounded context:** model/backend extensibility.
**Objetivo:** permitir novos modelos e backends sem editar templates/offsets à mão.

### F7-T01 — Llama 3.1 8B ponta a ponta

**Contexto**
`StandardTransformerProfile` gera config, mas não há packer/binder para Llama; `q_norm`/`k_norm` são obrigatórios no template, e Llama não os tem.

**Objetivo**
Rodar Llama 3.1 8B (ou fixture tiny) do checkpoint ao engine.

**Detalhes técnicos**
- `WeightPlan` Llama: `model.layers.N.self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, norms, `lm_head`/`embed`.
- Flag `HAS_QK_NORM`/`HAS_ATTN_OUTPUT_GATE`; sintetizar ones quando ausente.
- Tokenizer Llama3 (padrão/pre-tokenizer) no C/TS.
- Chat template Llama3 já suportado.
- Teste end-to-end com checkpoint/tiny fixture.

**Dependências**
F3-T01, F3-T02, F7-T02.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] Packing/Llama gera bundle com shapes corretos.
- [ ] Engine carrega e gera tokens coerentes.
- [ ] Comparar com referência (llama.cpp/transformers) em prompt curto; KL/top-1.
- [ ] Teste tiny no CI.

### F7-T02 — Plano de tokenizer e binário único

**Contexto**
O C usa regex Qwen hardcoded + NFC; o `ModelSpec.tokenizer.preTokenizerPattern` não é serializado; o TS usa `tokenizer.json` (11 MB) além dos binários.

**Objetivo**
Serializar o plano de tokenização (padrão, normalizador, added tokens) e usar um único binário para TS/C.

**Detalhes técnicos**
- Estender `TokenizerSpec`/`bpe_encoder.bin` com `pretokenizerId`/pattern e normalizer (NFC/NFKC/none).
- Implementar scanner C para os padrões suportados (Qwen2, Llama3) ou gerar DFA/tabela.
- Loader binário no TS (`BpeBinaryLoader`) para ler o mesmo arquivo.
- Remover `tokenizer.json`/`spec.json` quando o modelo for suportado; fallback para JSON.
- Testar PT/acentos/emoji/código.

**Dependências**
F3-T01.

**Esforço/Risco**
G / M.

**Critérios de validação**
- [ ] `encode` TS e C produzem os mesmos IDs para os 3 holdouts + PT/emoji.
- [ ] Artefato tem 1 asset de tokenizer.
- [ ] Llama3 e Qwen funcionam.
- [ ] Fallback JSON documentado.

### F7-T03 — Registry de `BackendEmitter` e validação de ops

**Contexto**
`ArtifactAmalgamator` escolhe Metal/CUDA por `if`; não valida se o backend suporta as ops do modelo.

**Objetivo**
Criar `BackendEmitter` plugável com fontes, extensão, args e ops suportadas.

**Detalhes técnicos**
- Interface `BackendEmitter`: `id`, `sourceParts`, `platformFile`, `compilerArgs`, `supportedOps`, `emitSource`.
- `BackendEmitterRegistry`; remover `if (backendId === 'cuda')`.
- `validate(spec, plan)` falha cedo para op não suportada.
- Manifest registra `backend.kernelPlan`/ops.

**Dependências**
F2-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Adicionar um backend fake de teste sem editar o amalgamador.
- [ ] Modelo com op não suportada falha com mensagem clara.
- [ ] Metal/CUDA emitem os mesmos arquivos do baseline.
- [ ] Testes unitários do registry.

### F7-T04 — Paridade CUDA

**Contexto**
O CUDA não tem MTP/tree/prefix cache/tokenizer/chat; é um motor separado.

**Objetivo**
Levar o CUDA ao mesmo core/contrato e implementar/declarar ops.

**Detalhes técnicos**
- Usar F2-T04; implementar `prefill`/`forward_tree`.
- MTP/tree/prefix: implementar ou retornar `NOT_SUPPORTED` com diagnóstico.
- Chat/serve: usar o mesmo frontend TS ou backend.
- Testes em GPU CUDA (se disponível).

**Dependências**
F2-T04, F7-T03.

**Esforço/Risco**
G / H.

**Critérios de validação**
- [ ] Engine CUDA roda base e produz tokens coerentes.
- [ ] Ops não suportadas falham claramente.
- [ ] Teste de fumaça em CI/GPU.
- [ ] Documentação de paridade.

### F7-T05 — Validar experimentos por backend

**Contexto**
`collapse`, `megablock`, `wide-tree` emitem defines para Metal, mas só CUDA implementa; pode gerar manifest enganoso.

**Objetivo**
Garantir que cada backend só anuncie/emit o que implementa.

**Detalhes técnicos**
- `BackendEmitter.supportedExperiments`.
- `PassPipelineService`/manifest: se um experimento não for suportado, falhar ou marcar `unsupported`.
- Testes para Metal/CUDA.
- Documentar matriz de suporte.

**Dependências**
F7-T03.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] `--collapse` com Metal falha ou é ignorado com warning claro.
- [ ] Manifest não anuncia experimento não implementado.
- [ ] Testes de matriz.

### F7-T06 — ADR e documentação de arquitetura

**Contexto**
As decisões de layout 1/3 arquivos, `WeightPlan`, `BackendOps`, codecs e fases precisam ficar registradas.

**Objetivo**
Criar ADRs curtos e atualizar README.

**Detalhes técnicos**
- ADR 001: layout do artefato (single vs split).
- ADR 002: `EngineState`/`BackendOps`.
- ADR 003: `WeightPlan`/`LayerPlan`/`QuantCodec`.
- ADR 004: política de qualidade/quantização.
- README: árvore do artefato, comandos, matriz de backends.

**Dependências**
F1–F7.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] ADRs revisados e linkados no README.
- [ ] Um novo desenvolvedor consegue gerar/rodar o artefato seguindo o README.
- [ ] Matriz de suporte atualizada.

---

## Fase 8 — Qualidade e certificação

**Bounded context:** quality assurance / certification.
**Objetivo:** garantir que as mudanças não degradem tokens, qualidade ou performance, com evidência reproduzível.

### F8-T01 — Restaurar/criar a suíte de testes

**Contexto**
O diretório `test/` não existe no estado atual, mas `package.json` aponta `bun test test/`. Sem suíte, as validações das tasks ficam manuais.

**Objetivo**
Restaurar/criar testes unitários e de integração para compilador/runtime.

**Detalhes técnicos**
- Criar `test/unit/compiler`: manifest, codegen multibackend, profiles, binder, quant codecs, pass pipeline.
- Criar `test/unit/runtime`: tokenizer, templates, tool calling, serve config.
- Criar `test/integration`: emit → build → smoke.
- Fixtures de config/tiny model.
- Atualizar `package.json`/CI.

**Dependências**
F1, F2.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `bun test test/` passa.
- [ ] Cobertura dos fluxos críticos (codegen, manifest, tokenizer, serve).
- [ ] Teste falha se um arquivo proibido aparecer no artefato.

### F8-T02 — Integrar harness de hash/KL no CI

**Contexto**
A validação atual é manual via `engine-tests`; precisa ser automatizada.

**Objetivo**
Rodar parity/hash e KL/top-1 em CI para mudanças de runtime/quantização.

**Detalhes técnicos**
- Script `scripts/quality/run-gates.ts` usa F0-T03 + native harness.
- Gates:
  - exato: hash idêntico ou KL <1e-6;
  - lossy: KL <0,05/top-1 ≥98% (ajustar por task).
- Rodar nos 3 holdouts + PT/emoji.
- Publicar relatório.

**Dependências**
F0-T03, F8-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] CI falha em regressão de hash/KL.
- [ ] Relatório com prompts/métricas.
- [ ] Gates documentados.

### F8-T03 — Gate de quantização (q3/q6/q4 lm_head/KV/estado)

**Contexto**
As mudanças lossy precisam de critérios uniformes; a qualidade absoluta BF16 não está disponível nesta máquina.

**Objetivo**
Definir e aplicar thresholds por tipo de mudança.

**Detalhes técnicos**
- Tabela de gates:
  - q3 layers: KL <0,05, top-1 ≥98%, ppl +2%;
  - q6 lm_head/embed: KL <0,01, top-1 ≥99,5%;
  - KV/state: KL <0,05, top-1 ≥98%, contexto 8k/16k.
- Comparar contra q4 e, se possível, BF16.
- Documentar no-go.

**Dependências**
F0-T03, F3, F6.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Relatório por variante.
- [ ] Nenhuma variante entra no default sem passar.
- [ ] Thresholds revisados com o usuário.

### F8-T04 — Regressão de chat, tool calling e contexto longo

**Contexto**
As mudanças de tokenizer/chat/KV podem quebrar fluxos OpenAI/tool calling.

**Objetivo**
Garantir paridade funcional no servidor.

**Detalhes técnicos**
- Testes de `/v1/chat/completions`, streaming SSE, tool calls, roles.
- Prompts PT/EN/código; contexto 8k/16k.
- Comparar respostas/hashes.
- Testar prefix cache/prewarm.

**Dependências**
F8-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Testes de servidor passam.
- [ ] Tool calling funciona.
- [ ] Contexto longo sem erro/OOM.

### F8-T05 — Regressão de performance, RSS e startup

**Contexto**
O objetivo final inclui velocidade e RAM; é preciso impedir regressões.

**Objetivo**
Automatizar limites de performance/RSS/startup no CI/bench.

**Detalhes técnicos**
- Baselines de F0-T02.
- Limites:
  - decode/prefill: regressão ≤2%;
  - RSS: ≤ baseline + 2%;
  - startup: ≤ baseline + 10%;
  - arquivos: exatos.
- Rodar em máquina de referência; documentar variância.
- Relatório final de certificação.

**Dependências**
F0-T02, F8-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] CI/bench falha em regressão acima dos limites.
- [ ] Relatório final com antes/depois.
- [ ] Artefato final certificado (hash/estrutura/RSS).

---

## Apêndice A — Matriz de dependências resumida

| Task | Depende de |
|---|---|
| F1-T01..T07 | F0-T02 |
| F2-T01 | F1-T01 |
| F2-T02 | F2-T01 |
| F2-T03 | F2-T01, F2-T02 |
| F2-T04 | F2-T01, F2-T02 |
| F2-T05 | F2-T01, F3-T01 |
| F2-T06 | F2-T01, F2-T02 |
| F2-T07 | F2-T03 |
| F3-T01 | F2-T01 |
| F3-T02 | F3-T01, F1-T03 |
| F3-T03 | F3-T01 |
| F3-T04 | F3-T02, F0-T03 |
| F3-T05 | F3-T03, F3-T04, F0-T03 |
| F3-T06 | F3-T03, F3-T02 |
| F3-T07 | F3-T03, F0-T03 |
| F4-T01..T06 | F0-T01 |
| F5-T01 | F0-T01 |
| F5-T02 | F5-T01 |
| F5-T03 | F2-T03 |
| F5-T04 | F3-T02, F5-T01 |
| F5-T05 | F2-T03 |
| F5-T06 | F0-T04, F2-T03 |
| F6-T01 | F2-T03 |
| F6-T02 | F6-T01, F0-T03 |
| F6-T03 | F6-T01, F6-T02 |
| F6-T04 | F2-T03, F0-T03 |
| F6-T05 | F2-T03, F0-T03 |
| F6-T06 | F2-T03 |
| F6-T07 | F2-T03 |
| F6-T08 | F2-T03, F7-T02 |
| F7-T01 | F3-T01, F3-T02, F7-T02 |
| F7-T02 | F3-T01 |
| F7-T03 | F2-T01 |
| F7-T04 | F2-T04, F7-T03 |
| F7-T05 | F7-T03 |
| F7-T06 | F1–F7 |
| F8-T01 | F1, F2 |
| F8-T02 | F0-T03, F8-T01 |
| F8-T03 | F0-T03, F3, F6 |
| F8-T04 | F8-T01 |
| F8-T05 | F0-T02, F8-T02 |

---

## Apêndice B — Mapeamento com `improvements.md`

| Oportunidade em improvements.md | Task |
|---|---|
| Consolidar arquivos/remover tests/repack/plan/assets | F1-T01..T07 |
| Layout 3 arquivos / max C | F2-T01..T07 |
| Prefill 512 threads/codebook/double buffer/epílogo | F4-T01..T05 |
| Prefill FP16/auto-tuning | F4-T06 |
| SB512 codebook/escala | F3-T04 |
| GPTQ/AWQ 3-bit | F3-T05 |
| 6/5-bit lm_head/embed | F3-T06 |
| 2-bit/Hadamard/PQ/low-rank | F3-T07 |
| MTP/tree/NGram | F5-T01..T02 |
| GQA/split-K | F5-T03 |
| Branch-and-bound lm_head | F5-T04 |
| RoPE/fusões | F5-T05 |
| ICB/persistent | F5-T06 |
| Prefix cache | F6-T01..T03 |
| Delta state | F6-T04 |
| KV cache | F6-T05 |
| bWarmH/MTP warmup | F6-T06 |
| Scratch prefill | F6-T07 |
| Startup/tokenizer/assets | F6-T08 |
| Llama/tokenizer/BackendEmitter/CUDA | F7-T01..T05 |
| Qualidade/certificação | F8-T01..T05 |

---

## Apêndice C — Ordem de execução sugerida

1. F0 completa (baseline/medição).
2. F1 completa (empacotamento) — ganho rápido e baixo risco.
3. F2 completa (core/backend) — habilita o resto.
4. Em paralelo: F3-T01..T04 (pesos/layout/codebook) e F4-T01..T03 (prefill).
5. F3-T05/T06 (GPTQ/6-bit) e F5-T01/T03/T04 (decode/atenção/lm_head).
6. F6 (memória) e F4-T04..T06 (otimizações avançadas).
7. F7 (Llama/CUDA/agnosticismo) e F8 (gates) contínuos.

**Critério de parada:** nenhuma task lossy entra no default sem F8-T03; nenhuma task de performance entra sem F8-T05.
