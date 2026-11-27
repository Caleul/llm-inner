# tasks.md — Ciclo 2 (evidences-2)

**Data:** 2026-11-27
**Base:** `.agents/evidences-2/improvements.md` + `.agents/evidences-2/f9-profiling.md` + review cego auditado
**Status:** plano de execução; nenhuma task deste ciclo iniciada
**Tasks ativas:** 35 · **Tasks concluídas no estado de partida:** 0 deste ciclo (infra F0–F8 disponível)
**Alvo:** Apple M3 Max 30-core GPU, 36 GB, Metal; runtime split `engine.h`/`engine.c`/`engine_metal.m`

---

## Estado de partida

O ciclo F0–F8 já entregou o artefato final e a certificação parcial. **Não refazer**:

- Runtime split com ABI C, core portátil, backend Metal e contrato CUDA.
- Default `hybrid`, `sb512_q4`/`exact_i8`/`b8`, KV FP16, prefix cache 2, tokenizer binário v3.
- Artefatos `qwen3.8-27b` (6 arquivos) e `qwen3.5-0.8b` (7 arquivos, draft lib).
- Hashes `0xaf236237` (gen8) e `0x4710351a` (gen96); parity 104 PASS; KL 0; draft lossless.
- Scripts `scripts/bench`, `scripts/quality`, `scripts/smoke`, `scripts/artifact`, `scripts/native`.
- NO-GO já documentados: 3-bit MLP/GPTQ/AWQ, 2-bit/Hadamard/PQ, KV vivo INT8, Delta vivo FP16/INT8, lm_head B&B, wide-tree B≥6, collapse/megablock, radix tree, q6/q5 lm_head default.

**Infra pronta para este ciclo:** `--profile --profile-ctx`, `--trace`, `--warmup`, `--flash-gqa2/--flash-split`, `--wide-prefill`, `--prefix-snapshot`, `scripts/quality/run-gates.ts`, `scripts/quality/compare-logits.ts`, `scripts/bench/run-baseline.ts`, `scripts/smoke/run.ts`.

**Fora de escopo deste ciclo:**
- Não restaurar a suíte antiga de testes; validação por scripts/gates manuais.
- Não recompilar/alterar os `model.weights` oficiais.
- CUDA real (sem GPU/nvcc) e Llama 3.1 8B real (sem checkpoint/kernel head_dim=128).
- Retreinar modelos ou mudar o formato de pesos sem passar pelo packer.

---

## 0. Como usar

Cada fase é um **bounded context**. Tarefas da mesma fase compartilham arquivos e devem ser feitas em sequência; fases diferentes podem andar em paralelo quando a matriz de dependências permitir.

### 0.1 Definição de pronto (DoD)

- [ ] Código implementado no workspace atual, sem quebrar o build.
- [ ] `rtk bun run typecheck`, `rtk bunx biome check src scripts`, `rtk bun run src/cli/line-rules.check.ts` e `core-contract` passam.
- [ ] Critérios de validação da task executados e registrados em `.agents/evidences-2/` ou `.agents/evidences-2/bench/`.
- [ ] Default bit-exato preservado (hashes/parity/KL) ou variante lossy explicitamente opt-in e aprovada no gate.
- [ ] Artefato reemitido/validado quando a mudança afeta codegen/runtime.
- [ ] Sem regressão acima dos limites da task; medições com A/B intercalado e spread.
- [ ] Documentação (README/ADR/comentário) atualizada quando aplicável.

### 0.2 Protocolo de medição

- AC, sem `engine`/`engine-tests` concorrente; guarda `pgrep` por `argv[0]`.
- Warmup descartado; 3 medições; mediana e spread; registrar load/AC/RSS.
- Decode: holdout 0 (EN), 1 (PT), 2 (código), gen 32/96, temp 0.
- Prefill: 64/256/1024 tokens sintéticos e um prompt real; `--profile-b-max=8`.
- Atenção: `--profile-ctx=2048/4096/8192/16384`; e2e 2k/8k/16k quando necessário.
- Comparações: A/B intercalado no mesmo minuto; não comparar dias diferentes sem normalização.
- Qualidade: `run-gates` exatos e lossy; comparar logits/top-1/KL/max|Δ|.

### 0.3 Mapa das fases

| Fase | Bounded context | Objetivo | Depende de |
|---|---|---|---|
| G0 | Medição e gates | instrumentar CBs/syncs, A/B 2k–16k, gates de atenção/memória | — |
| G1 | Prefill/GEMM | corrigir epílogo/ordem, destravar wide-prefill, tile/auto-tuning | G0 |
| G2 | Atenção decode | fast path bit-exact, split-K adaptativo, GQA6 MMA opt-in | G0 |
| G3 | Especulação/orquestração | fusionar CBs do hybrid, aceitação, roteamento draft | G0 |
| G4 | Memória/startup | scratch condicional, snapshots, q6 embed, prefetch, NEON | G0 |
| G5 | Simplificação/build | código morto, pipelines, AOT dedupe, artefato default | G1–G4 |
| G6 | Qualidade/certificação | gates finais, artefatos, hashes, relatório | todas |

---

## Fase G0 — Medição, A/B e gates

**Bounded context:** performance/quality engineering.
**Objetivo:** medir command buffers, syncs, atenção e memória de forma reproduzível antes de otimizar.

### G0-T01 — Trace de command buffers e syncs por modo

**Contexto**
O `--trace` atual expõe dispatches, setBuffers e GPU/wall, mas a fusão do hybrid (I-02) precisa quantificar command buffers e esperas por passo. `EngineTraceDelta.commandBuffers` já existe; falta expor no `[metrics]`/JSON e por modo.

**Objetivo**
Ter `commandBuffers`, `waitUntilCompleted`, `waitMs-gpuMs` e `hostMs` por passo em base/hybrid/mtp3.

**Detalhes técnicos**
- Exportar `commandBuffers`, `waitMs`, `cbWallMs`, `gpuMs` no JSON de holdout e no `[metrics]`.
- Adicionar contador de `waitUntilCompleted` e `hostMs` separado.
- Comparar base (`1 CB`), mtp3 (`1 CB`) e hybrid (`~3 CBs`) no prompt 0.
- Não alterar tokens nem overhead fora de `--trace`.

**Dependências**
Nenhuma.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] JSON/Markdown mostram commandBuffers e waits por modo.
- [ ] Hybrid mostra 2–3 CBs/passo e mtp3 1; o número fecha com o trace.
- [ ] `--trace` não muda hash; overhead documentado.

### G0-T02 — Harness A/B intercalado 2k–16k e prefill

**Contexto**
A máquina é compartilhada (load 2–28) e medições sequenciais enganam. Precisamos de um runner intercalado para prefill e decode.

**Objetivo**
Automatizar A/B entre default e variantes, com mediana/spread, contextos 2k/4k/8k/16k, B=1/4/8 e prefill 64/1024.

**Detalhes técnicos**
- Script `scripts/bench/ab.ts` (ou extensão do `run-baseline`) com `--variants`, `--contexts`, `--prompts`, `--rounds`, `--gen`, `--out`.
- Rodar round-robin entre variantes; descartar warmup; guarda de concorrência.
- Gerar JSON + Markdown com tok/s, ms/token, prefill, RSS, spread e condições.
- Suportar flags arbitrárias por variante (`flash-gqa2`, `flash-split`, `wide-prefill`, `prefix-snapshot`).

**Dependências**
G0-T01 (para métricas de CB), mas pode começar antes.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] A/A entre duas execuções iguais mostra spread <10% no decode e <5% no prefill em janela estável.
- [ ] Intercalação reduz o viés vs execução sequencial (documentar).
- [ ] JSON/Markdown legíveis e reutilizáveis nos gates G6.

### G0-T03 — Gate de atenção exact/tight/lossy

**Contexto**
As mudanças de atenção vão de bit-exact (G2-T01/T02) a lossy (G2-T04). O gate precisa distinguir esses níveis.

**Objetivo**
Comparar duas variantes em 2k/8k com hash, top-1, top-5, KL, max|Δlogit| e presets de aceitação.

**Detalhes técnicos**
- Estender `scripts/quality/run-gates.ts`/`compare-logits.ts` com presets:
  - `exact`: hash igual, KL≤1e-6, top-1 100%;
  - `tight`: KL≤1e-4, top-1≥99,9%, max|Δ|≤1e-3;
  - `lossy`: KL≤1e-3, top-1≥99,5%, max|Δ|≤1e-2.
- Rodar no mínimo 3 prompts holdout e um prompt de 8k.
- Exit code 1 quando o preset falhar; salvar logits/seq apenas quando necessário.

**Dependências**
G0-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Self-comparação dá KL 0/top-1 100%.
- [ ] Perturbação artificial detectada.
- [ ] `gqa2-s4` classificado corretamente como tight/lossy; default como exact.
- [ ] Script falha em regressão e passa no default.

### G0-T04 — Baseline de RSS, startup e snapshots

**Contexto**
I-03/I-12/I-13/I-15 mexem em memória e startup; falta uma linha de base reproduzível de RSS e save/restore.

**Objetivo**
Registrar RSS por modo/contexto, `Loaded in` warm/cold e tempo de save/restore dos snapshots.

**Detalhes técnicos**
- Medir RSS em base/hybrid/draft, 2k/8k, prefix cache 0/2.
- Medir startup com `--shader-cache=0/1` e após boot frio.
- Medir save/restore com `--prefix-snapshot=fp32/fp16` e `--prefix-snapshot-kv=fp16/int8`.
- Salvar JSON/Markdown em `.agents/evidences-2/bench/`.

**Dependências**
Nenhuma.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Tabela de RSS/startup/snapshot com condições.
- [ ] Números batem com F8/F9 dentro do spread documentado.
- [ ] Base referenciada por G4.

---

## Fase G1 — Prefill e GEMM

**Bounded context:** GPU kernels / prefill.
**Objetivo:** recuperar o ganho do tile wide, reduzir stores não coalescidos e melhorar a eficiência do GEMM SB512.

### G1-T01 — Corrigir epílogo EPI=1 e shared do gate/up b128

**Contexto**
`sb512_tile_body` no caminho `EPI==1` escreve batch com stride `P.rows` (`m=t>>3`, `n=t&7`), enquanto `sb512_res_rm_b128e` já usa `m=t&7`, `n=t>>3`. O kernel `sb512_mma_b64_128r` e o `gate_up_b128` ficam com stores uncoalescidos e 32 KB de shared.

**Objetivo**
Corrigir o mapeamento de lanes, usar `dst[m*8+n]` e reduzir o shared do gate/up b128 para 24 KB.

**Detalhes técnicos**
- Em `templates/shaders/02a2_quant_sb512_experiments.metal`, trocar `m/n` e a leitura de `dst`.
- Em `sb512_gate_up_swiglu_b128`, aplicar o mesmo epílogo por SG e o buffer de 24 KB.
- Não alterar a ordem de acumulação MMA; validar hash 0 ULP.
- O kernel wide só roda com `--wide-prefill`; default `b64_64r` intocado.

**Dependências**
G0-T02.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Hash gen8/gen96 idêntico no default e com `--wide-prefill=1`.
- [ ] `--profile` B=256/512 sem regressão de precisão.
- [ ] Shared do gate/up b128 ≤24 KB; build sem erro.
- [ ] Prefill 1024 melhora com wide; se não, registrar no-go.

### G1-T02 — Inverter ordem de carga pesos/X no `sb512_tile_body`

**Contexto**
`sb512_tile_body` chama `sb512_load_x` antes de `sb512_decode_w`; o fetch de pesos não é emitido antes do tráfego de X, ao contrário do kernel 64r.

**Objetivo**
Emitir a carga/dequant dos pesos primeiro e sobrepor a latência com o load de X.

**Detalhes técnicos**
- Reordenar as chamadas mantendo as barreiras de threadgroup.
- Carregar `uint4` de pesos em registradores antes de decodificar para `sW`.
- Validar que a mudança não altera a ordem das FMA nem o shared.

**Dependências**
G1-T01.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Hash 0 ULP.
- [ ] GEMM microbench/wide e prefill 1024 medidos; ≥5% ou no-go.
- [ ] Sem regressão no default 64r.

### G1-T03 — Reativar e validar `--wide-prefill=1` e `15`

**Contexto**
O F4 mediu o tile 64×128 +88% no microbench e −3,3% no e2e. O epílogo/ordem podem ser a causa; após G1-T01/T02, vale re-testar.

**Objetivo**
Decidir se o wide-prefill volta a ser competitivo em B≥128 e se pode virar default condicional.

**Detalhes técnicos**
- Testar `--wide-prefill=0`, `1` (GEMM), `15` (GEMM+res+gate) em B=128/256/512.
- Medir prefill 1024 e `--profile` B=256/512; comparar TFLOPS e ms.
- Validar hash/layout em cada flag.
- Se ganho ≥10% e hash igual, propor default para B≥256; senão no-go documentado.

**Dependências**
G1-T01, G1-T02, G0-T02.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] A/B intercalado B=128/256/512.
- [ ] ≥10% no prefill 1024 ou no-go com números.
- [ ] Hash idêntico; sem regressão no default.
- [ ] Decisão registrada no README/improvements.

### G1-T04 — Revisar tile 64×128/64×256, ocupação e bank conflicts

**Contexto**
O tile wide tem 24–32 KB de shared e 1 TG/core; a integração não reproduziu o microbench. Pode haver conflito de banco, epílogo ou seleção de kernel.

**Objetivo**
Medir e ajustar shared/ocupacao/kernel selection para o prefill real.

**Detalhes técnicos**
- Instrumentar `encode_sb512` para registrar o kernel escolhido por B/shape.
- Testar padding de shared, ordem de loads e 64×256/512 threads.
- Comparar microbench e e2e; se o microbench não transferir, documentar a diferença.

**Dependências**
G1-T03.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Kernel escolhido e tempo por shape registrados.
- [ ] ≥5% no e2e ou no-go com explicação.
- [ ] Hash preservado; sem shared >32 KB.

### G1-T05 — Auto-tuning de prefillB/tile por comprimento

**Contexto**
O F4 não achou ganho consistente de auto-tuning; após as mudanças de kernel, vale reavaliar com A/B intercalado.

**Objetivo**
Escolher `prefillB`/tile por comprimento de prompt sem regressão.

**Detalhes técnicos**
- Testar B=64/128/192/256/384/512 para prompts de 64/256/1024/2048.
- Heurística só se mediana melhorar ≥5% em pelo menos dois comprimentos.
- Manter `--prefill-b` explícito; não alterar default sem evidência.

**Dependências**
G1-T04, G0-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Matriz de prefill com mediana/spread.
- [ ] Default atual (256) não regride.
- [ ] Hash preservado; decisão documentada.

---

## Fase G2 — Atenção decode

**Bounded context:** GPU kernels / attention.
**Objetivo:** reduzir o componente dominante em 8k/16k sem quebrar o default bit-exact.

### G2-T01 — Hoist do branch tree/prefix no `attn_flash_tree_aot`

**Contexto**
O kernel checa `linearCausal/basePos` por key em dois loops; em >99% dos tiles a resposta é constante. Isso adiciona branch/instruções no caminho mais quente.

**Objetivo**
Separar tiles de prefixo e de sufixo, removendo o branch por key.

**Detalhes técnicos**
- Calcular `isPrefixTile` por tile e ter loops especializados.
- Preservar a ordem de soma e a semântica de `physOf`.
- Validar em tree (`linearCausal=0`) e causal linear.

**Dependências**
G0-T03.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Hash/parity idênticos.
- [ ] `--profile` 8k/16k mostra ganho no FlashAttn; ≥5% ou no-go.
- [ ] Tree com `ancMask` continua correto.

### G2-T02 — Vetorizar loads `half4` no QK/V

**Contexto**
O loop QK usa 8 loads escalares `half` por lane; a GPU serializa instruções de memória. `half4`/`uint2` pode reduzir issue count, mas muda a ordem de `d` e pode gerar 1 ULP.

**Objetivo**
Testar loads vetorizados preservando a ordem de acumulação quando possível.

**Detalhes técnicos**
- Ler `half4` em `d = lane*8` e `lane*8+4`, ou manter strides de 32 e usar 2 vetores.
- Comparar com a versão escalar em `exact`; se 1 ULP, classificar como `tight` e manter opt-in.
- Validar alinhamento de `Kcache`/`Vcache`.

**Dependências**
G2-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Exact se 0 ULP; tight documentado se 1 ULP.
- [ ] FlashAttn 8k/16k ≥5% ou no-go.
- [ ] Sem regressão em B=1/4/8.

### G2-T03 — Pular merge no split=1 e selecionar split por B/contexto

**Contexto**
O `gqa2_split` sempre dispatcha `attn_flash_merge_gqa2`, mesmo com `split=1`, e o componente ganha 2–4× em 16k enquanto o e2e hybrid 8k/B≈3,5 regride.

**Objetivo**
Eliminar o merge desnecessário e ativar split-K/GQA2 apenas quando houver ocupação/ganho.

**Detalhes técnicos**
- Se `split==1`, escrever `Oxt` direto e pular `bFlashPart`/merge.
- Heurística: ativar quando `TGs = (ATTN_QH/2)*B*split < 30` (30-core) ou quando `ctx≥8k`.
- Testar split=1/2/4 em B=1/2/3,5 e tree.
- Manter default bit-exact (split=1 GQA2 ou kernel atual).

**Dependências**
G2-T01, G2-T02, G0-T02.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] `split=1` não dispatcha merge; trace confirma.
- [ ] A/B 8k/16k: ≥10% no B=1 e sem regressão no hybrid B≥3, ou no-go.
- [ ] Hash default preservado; lossy opt-in com gate.

### G2-T04 — GQA6 × B-batched MMA decode attention (opt-in)

**Contexto**
Hoje há 24 TGs em B=1, uma por Q head, com 6× redundância de K/V por KV head; em 16k/B=8 a atenção chega a 643 ms. A proposta é processar os 6 Q heads por KV head com MMA e split-K.

**Objetivo**
Protótipo opt-in que reduza o componente de atenção em 8k/16k, com gate de qualidade.

**Detalhes técnicos**
- 1 TG por KV head (4) processa 6×B queries; `Q_ROWS = align8(6*B)`.
- K/V em `threadgroup half` com `uint4`; `simdgroup_half8x8` para S e O; softmax online.
- `split = clamp(totalSpan/512,1,16)` para preencher 30 cores; partials + merge único.
- Aplicar `ancMask` só no tile de fronteira.
- Fallback para `attn_flash_tree_aot` quando `head_dim/ALIGN` não suportar.
- Expor flag `--attn-mma=0|1` (default 0).

**Dependências**
G2-T03, G0-T03.

**Esforço/Risco**
G / H.

**Critérios de validação**
- [ ] Componente 16k/B=8 <40 ms (meta) ou no-go com número.
- [ ] Gate lossy: top-1≥99,5%, KL≤1e-3, max|Δ|≤1e-2 vs escalar.
- [ ] e2e 8k/16k sem regressão; opt-in; default bit-exact.
- [ ] Sem spill/erro de shared; testar B=1/4/8.

### G2-T05 — Merge/fusão de partials e suporte a tree

**Contexto**
O merge GQA2 adiciona dispatch e tráfego; em tree, o caminho pode ficar mais lento. É preciso fundir a redução com a saída/gate e validar `ancMask`.

**Objetivo**
Reduzir o custo do merge e tornar o split-K competitivo no hybrid.

**Detalhes técnicos**
- Fundir merge com output gate quando possível.
- Evitar escrever partials quando `split==1`.
- Validar máscaras de árvore e ordem determinística da redução.
- Medir dispatches e ms/passo.

**Dependências**
G2-T03, G2-T04.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] 1 dispatch a menos no caminho split.
- [ ] Tree/hybrid sem regressão; hash/gate.
- [ ] e2e 8k/16k medido.

### G2-T06 — Gate de qualidade/e2e das variantes de atenção

**Contexto**
As variantes de atenção só entram com evidência de qualidade e ganho; o componente isolado não basta.

**Objetivo**
Rodar o gate exact/tight/lossy e o e2e em 2k/8k/16k para cada variante.

**Detalhes técnicos**
- Usar G0-T03 e G0-T02.
- Comparar default, GQA2 split1/2/4, GQA6 MMA.
- Registrar tok/s, tok/step, KL/top-1, RSS.
- Definir default condicional apenas com ganho e gate.

**Dependências**
G2-T01..T05, G0-T03.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Tabela final por variante/contexto.
- [ ] Default bit-exact; lossy opt-in.
- [ ] Decisão registrada em improvements/README.

---

## Fase G3 — Especulação e orquestração

**Bounded context:** runtime / speculative decoding.
**Objetivo:** reduzir overhead de command buffers e aumentar `tok/step` sem perder exatidão.

### G3-T01 — Inline do MTP catchup no CB do draft

**Contexto**
`metal_mtp_draft` chama `flush_mtp_catchup`, que cria um CB separado e espera; é possível codificar o warmup no mesmo CB do draft.

**Objetivo**
Eliminar um CB/sync por passo do hybrid quando há catchup pendente.

**Detalhes técnicos**
- Inlinear `encode_warmup_mtp_slice` no início do CB do draft.
- Manter barreiras/ordem de commit e o estado `mtpKvCatchupCount`.
- Validar hash e trace.

**Dependências**
G0-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `commandBuffers` cai 1/passo quando há catchup.
- [ ] Hash idêntico; sem race.
- [ ] tok/s medido.

### G3-T02 — Usar `TREE_SOURCE_MTP_LINEAR` quando `pldCnt==0`

**Contexto**
No hybrid, `pld_lookup` roda antes; quando não há PLD, ainda se faz `mtp_draft` → CPU → `forward_tree` em CBs separados. O caminho `MTP_LINEAR` já faz catchup+commit+MTP+verify em 1 CB.

**Objetivo**
Eliminar o round-trip CPU/2 CBs no caso comum de EN/PT.

**Detalhes técnicos**
- No bloco hybrid, se `pldCnt==0` e `mtpCnt>0`, montar `TreeRequest` com `TREE_SOURCE_MTP_LINEAR` e `mtpDepth=dM`.
- Preservar `lastH`, `pending commit`, `workSlots`, `mSaveTarget`.
- Fallback para o caminho atual se `MTP_LINEAR` falhar.
- Medir com `--trace` em EN/PT/código.

**Dependências**
G3-T01, G0-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] `commandBuffers` 3→1–2 no hybrid sem PLD.
- [ ] Hash idêntico em EN/PT/código.
- [ ] 1,5–4 ms/passo de ganho ou no-go.

### G3-T03 — Sweep de profundidade/força do hybrid

**Contexto**
O hybrid atual usa MTP 3 + PLD 3; a aceitação é 1,875–2,385 tok/step e PLD 0 em EN. Pode haver combinação melhor por prompt.

**Objetivo**
Encontrar defaults/condicionais de `hybridMtpD`, `hybridPldD`, `hybridPldStrong` e `specAbort`.

**Detalhes técnicos**
- Varrer MTP 2/3/4, PLD 2/3/4, strong 0/2/4/8, spec-abort on/off.
- Holdout 0/1/2, gen 96, A/B intercalado; registrar acc/tok-step.
- Não mudar default sem ganho ≥10% vs base e sem regressão em PT.

**Dependências**
G0-T02.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Matriz por prompt com mediana/spread.
- [ ] Melhor combinação documentada; default escolhido.
- [ ] Hash preservado.

### G3-T04 — Roteamento draft para código

**Contexto**
O draft externo vence em código (42,9 tok/s), mas não é default; o hybrid vence em EN/PT.

**Objetivo**
Avaliar um roteamento barato por classe de prompt (código vs texto) sem quebrar fallback.

**Detalhes técnicos**
- Heurística simples: fences/backticks/keywords/linhas de código; ou medir os dois primeiros tokens.
- Se draft indisponível, fallback hybrid.
- Medir latência da decisão e ganho em código.
- Opt-in; não mudar default sem evidência.

**Dependências**
G3-T03.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Código +10% vs hybrid sem regressão EN/PT.
- [ ] Fallback correto sem draft/vocab incompatível.
- [ ] Decisão registrada.

### G3-T05 — Relatório de aceitação/regressão

**Contexto**
As mudanças de especulação precisam de uma visão agregada para não trocar ganho local por regressão global.

**Objetivo**
Consolidar tok/step, acc, ms/passo e regressões por modo.

**Detalhes técnicos**
- Rodar G0-T02/G0-T03; salvar JSON/Markdown.
- Comparar com F8/F5.
- Incluir EN/PT/código e contextos 64/2k/8k.

**Dependências**
G3-T01..T04.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Tabela final; nenhuma regressão não explicada.
- [ ] Defaults/documentação atualizados.

---

## Fase G4 — Memória e startup

**Bounded context:** resource management.
**Objetivo:** reduzir RSS/startup sem perder modos nem qualidade.

### G4-T01 — Alocação condicional de `bGate/bUp/bOout/bDown`

**Contexto**
Esses buffers somam ~46 MB em cap=256 e ~92 MB em cap=512; no caminho epilogue podem não ser usados, mas há fallbacks.

**Objetivo**
Alocar condicionalmente ou sob demanda, sem quebrar prefill/MTP/tree.

**Detalhes técnicos**
- Mapear todos os usos (`encode_sb512`, MTP, fallback B<16) e decidir condição segura.
- Preferir lazy allocation na primeira utilização se a condição for complexa.
- Validar todos os modos default/hybrid/draft/wide.

**Dependências**
G0-T04.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] RSS −46/−92 MB conforme cap.
- [ ] Todos os modos continuam; hash.
- [ ] Sem aumento de startup >5%.

### G4-T02 — Condicionais `bufRopeTab` e `bFlashPart`

**Contexto**
Rope table (~4 MB @16k) e partials (~1,6 MB) são alocados mesmo com flags default 0.

**Objetivo**
Alocar só quando `useRopeTable`/`flashGqa2` estiverem ativos.

**Detalhes técnicos**
- Alocar depois de ler config; nil-safe nos encodes.
- Garantir que `--rope-table=1`/`--flash-gqa2=1` continuam funcionando.

**Dependências**
G4-T01.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] RSS −5,6 MB no default.
- [ ] Flags opt-in funcionam; hash.
- [ ] Sem crash com buffers nil.

### G4-T03 — Snapshots comprimidos como default

**Contexto**
Delta FP16 + KV INT8 nos snapshots passam qualidade (KL 3,8e-5/top-1 100%) e reduzem ~50% do Delta/50% do KV; hoje são opt-in.

**Objetivo**
Avaliar default `--prefix-snapshot=fp16 --prefix-snapshot-kv=int8`.

**Detalhes técnicos**
- Medir restore em 1k/8k com prefix cache 2.
- Comparar KL/top-1 com default FP32/FP16.
- Medir RSS/slot e tempo de save/restore.
- Se passar, atualizar tuning/manifest/README.

**Dependências**
G0-T04.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] KL≤1e-3/top-1≥99,5% no restore.
- [ ] RSS/slot cai ≥30% a 1k e ≥10% a 8k.
- [ ] Sem regressão de hit rate/tempo; default documentado.

### G4-T04 — q6 embedding default

**Contexto**
`qpack_q6` no embedding passa (top-1 100%, KL 1,1e-5) e economiza ~0,28 GB; q6 lm_head não passa.

**Objetivo**
Tornar q6 embed default se não houver regressão de load/qualidade.

**Detalhes técnicos**
- Repack de embedding para q6 (já implementado), manifest/codec.
- Medir load, RSS, tokens raros/PT.
- Manter q6 lm_head opt-in.

**Dependências**
G0-T04.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Top-1≥99,5%/KL≤1e-3 vs b8.
- [ ] RSS −0,28 GB; load sem regressão.
- [ ] Fallback para b8 se q6 indisponível.

### G4-T05 — Startup: prefetch/mlock

**Contexto**
Startup 4,1 s quente e 11–21 s frio; page-in de 15 GB domina. `F_RDADVISE` já existe; `mlock` pode ajudar ou prejudicar.

**Objetivo**
Medir prefetch paralelo e `mlock` e escolher default seguro.

**Detalhes técnicos**
- Medir `--mlock` on/off, prefetch por chunks, `--shader-cache` on/off.
- Medir `Loaded in`, RSS, swap e primeiro token.
- Não prometer ganho além do SSD.

**Dependências**
G0-T04.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Startup medido quente/frio; ganho ≥10% ou no-go.
- [ ] Sem swap/OOM; sem regressão de decode.

### G4-T06 — NEON no save/restore de snapshot

**Contexto**
`metal_prefix_save/restore` usa loops escalares para FP32↔FP16/INT8 em 150–600 MB.

**Objetivo**
Vetorizar as conversões com NEON mantendo o resultado bit-exact vs implementação atual.

**Detalhes técnicos**
- `vcvt_f16_f32`/`vcvt_f32_f16`, processar 4/8 elementos.
- Manter `dispatch_apply` por camada.
- Comparar snapshot salvo/restored e tempos.

**Dependências**
G0-T04, G4-T03.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Save/restore 4–6× mais rápido no snapshot comprimido.
- [ ] Bytes restaurados idênticos ao caminho escalar.
- [ ] Sem regressão no default.

---

## Fase G5 — Simplificação, build e entrega

**Bounded context:** build/delivery/code health.
**Objetivo:** remover código/pipelines mortos, reduzir cold boot e simplificar o artefato sem mudar o default.

### G5-T01 — Remover código morto

**Contexto**
`gemm_f32_ab_mma` é inicializado e nunca dispatchado; `ngram_lookup` foi substituído por `pld_lookup`; `tiles256` só é atribuído; macros `MTP_DRAFT_*` não são usadas.

**Objetivo**
Remover código/pipelines sem uso e manter o build.

**Detalhes técnicos**
- Confirmar com grep global; remover kernel/init/declarações.
- Remover `tiles256` e macros.
- Atualizar headers/validações.

**Dependências**
G1–G4 (para não remover algo que será usado).

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Nenhuma referência restante; build e hash.
- [ ] Cold boot/pipeline count medidos.
- [ ] Nenhum modo perde funcionalidade.

### G5-T02 — Corrigir índice do `mips_probe_qpack_xt`

**Contexto**
`uint k = sb*512 + g*8 + j` usa grupo de 8, mas cada grupo tem 64 pesos; o probe pode estar lendo posições erradas.

**Objetivo**
Corrigir para `g*64+j` e validar com um teste de probe.

**Detalhes técnicos**
- Comparar scores do probe com referência CPU/GPU em uma matriz sintética.
- Garantir que não afeta o default (probe é debug/treino).

**Dependências**
Nenhuma.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Probe reproduz scores de referência.
- [ ] Nenhuma mudança de token no default.
- [ ] Teste/script documentado.

### G5-T03 — Gate de pipelines por config/macro

**Contexto**
81 pipelines são compilados no boot, muitos não usados na config default; o cache quente resolve, mas o cold boot e o código sofrem.

**Objetivo**
Compilar só pipelines necessários por config, mantendo flags opt-in.

**Detalhes técnicos**
- Mapear pipelines→flags (`qpack`, `flash`, `wide`, `rope`, `kv-int8`, etc.).
- Gate em `init_pipelines`; falhar cedo se um pipeline exigido faltar.
- Medir cold boot com `--shader-cache=0` e contagem de pipelines.

**Dependências**
G5-T01, G4-T05.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Contagem de pipelines cai; cold boot melhora ≥20% ou no-go.
- [ ] Todas as flags suportadas continuam.
- [ ] Default sem regressão; hash.

### G5-T04 — Deduplicar kernels AOT/não-AOT

**Contexto**
`attn_flash_tree`/`_aot` e `mtp2`/`_aot` duplicam ~200 linhas com uma escala diferente.

**Objetivo**
Usar `function_constant` para unificar e reduzir código.

**Detalhes técnicos**
- `constant bool USE_AOT [[function_constant(0)]]`.
- Compilar duas especializações; validar que o pipeline AOT continua 0 ULP.
- Comparar fonte/binário e performance.

**Dependências**
G5-T03.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Fonte/pipelines menores; AOT/default com hash.
- [ ] Sem regressão de performance.
- [ ] Build limpo.

### G5-T05 — Remover caminhos NO-GO do artefato default

**Contexto**
O artefato carrega kernels/flag paths que nunca são default e já foram no-go (qpack lm_head, KV int8, wide, experiments).

**Objetivo**
Reduzir o artefato default ao necessário, mantendo os caminhos no compilador/templates para experimentos.

**Detalhes técnicos**
- Definir perfil default e flags suportadas.
- Emitir apenas shaders/pipelines usados; manter opt-in via flag de compile.
- Atualizar manifest/README/validador.

**Dependências**
G5-T04.

**Esforço/Risco**
M / M.

**Critérios de validação**
- [ ] Fonte/binário menores; pipelines usados.
- [ ] Default/hybrid/draft funcionam; hash.
- [ ] Validador de layout/README atualizados.

### G5-T06 — Documentação e ADR do ciclo 2

**Contexto**
As decisões de epílogo/atenção/defaults precisam ficar registradas; o veredito final é fechado em G6-T03.

**Objetivo**
Preparar README/ADR/improvements com as decisões técnicas e os resultados já disponíveis.

**Detalhes técnicos**
- ADR para epílogo/atenção lossy/defaults.
- Atualizar árvore do artefato, flags, thresholds.
- Linkar evidências G0–G5; deixar a tabela final para G6-T03.

**Dependências**
G5-T01..T05.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Docs refletem defaults e resultados.
- [ ] Links/evidências válidos.
- [ ] Sem contradição com README.

---

## Fase G6 — Qualidade e certificação

**Bounded context:** quality engineering.
**Objetivo:** validar o ciclo e decidir o que vira default.

### G6-T01 — Rodar gates default/lossy/quant

**Contexto**
É preciso provar que o default continua bit-exact e que as variantes lossy/opt-in respeitam os limites.

**Objetivo**
Executar todos os gates e registrar os resultados.

**Detalhes técnicos**
- `run-gates` exact/tight/lossy; `quant-gates`; smoke server.
- Incluir atenção, prefill, hybrid e snapshots.
- Exit code e relatórios.

**Dependências**
G0–G5.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] Default exact passa; lossy passa ou é no-go.
- [ ] Quant gates sem regressão.
- [ ] Relatórios em `.agents/evidences-2/`.

### G6-T02 — Reemitir artefatos e validar entrega

**Contexto**
Mudanças de codegen/backend exigem artefatos novos.

**Objetivo**
Reemitir 27B/0.8B, rebuild, validar layout, hashes, parity/KL, server e draft.

**Detalhes técnicos**
- `compiler compile --build --force` nos dois artefatos.
- `validate-layout`, `hashes`, `parity`, `KL`, `smoke`, `--mode=draft`.
- Não regravar `model.weights`.

**Dependências**
G6-T01.

**Esforço/Risco**
M / L.

**Critérios de validação**
- [ ] 6/7 arquivos; manifest válido.
- [ ] Hashes `0xaf236237`/`0x4710351a`; parity 104/KL0.
- [ ] Smoke/draft/server OK; sem órfãos.

### G6-T03 — Relatório final e decisão de defaults

**Contexto**
O ciclo precisa de um veredito claro do que entrou no default, o que ficou opt-in e o que é no-go.

**Objetivo**
Fechar `.agents/evidences-2/improvements.md`/`tasks.md` e atualizar README.

**Detalhes técnicos**
- Tabela por task: concluída/parcial/no-go, evidência, ganho, risco.
- Defaults finais e flags.
- Pendências/bloqueios.
- Atualizar checkboxes e status.

**Dependências**
G6-T02.

**Esforço/Risco**
P / L.

**Critérios de validação**
- [ ] Relatório final com números.
- [ ] Defaults e no-gos explícitos.
- [ ] README/ADR consistentes.

---

## Apêndice A — Matriz de dependências

| Task | Depende de |
|---|---|
| G0-T01 | — |
| G0-T02 | G0-T01 |
| G0-T03 | G0-T02 |
| G0-T04 | — |
| G1-T01 | G0-T02 |
| G1-T02 | G1-T01 |
| G1-T03 | G1-T01, G1-T02, G0-T02 |
| G1-T04 | G1-T03 |
| G1-T05 | G1-T04, G0-T02 |
| G2-T01 | G0-T03 |
| G2-T02 | G2-T01 |
| G2-T03 | G2-T01, G2-T02, G0-T02 |
| G2-T04 | G2-T03, G0-T03 |
| G2-T05 | G2-T03, G2-T04 |
| G2-T06 | G2-T01..T05, G0-T03 |
| G3-T01 | G0-T01 |
| G3-T02 | G3-T01, G0-T01 |
| G3-T03 | G0-T02 |
| G3-T04 | G3-T03 |
| G3-T05 | G3-T01..T04 |
| G4-T01 | G0-T04 |
| G4-T02 | G4-T01 |
| G4-T03 | G0-T04 |
| G4-T04 | G0-T04 |
| G4-T05 | G0-T04 |
| G4-T06 | G0-T04, G4-T03 |
| G5-T01 | G1–G4 |
| G5-T02 | — |
| G5-T03 | G5-T01, G4-T05 |
| G5-T04 | G5-T03 |
| G5-T05 | G5-T04 |
| G5-T06 | G5-T01..T05 |
| G6-T01 | G0–G5 |
| G6-T02 | G6-T01 |
| G6-T03 | G6-T02 |

---

## Apêndice B — Mapeamento com `improvements.md`

| Item | Tasks |
|---|---|
| I-01 epílogo/ordem wide | G1-T01, G1-T02, G1-T03 |
| I-02 fusão CB hybrid | G3-T01, G3-T02 |
| I-03 scratch condicional | G4-T01, G4-T02 |
| I-04 código/pipelines mortos | G5-T01, G5-T02, G5-T03 |
| I-05 fast path bit-exact atenção | G2-T01, G2-T02 |
| I-06 GQA6 MMA | G2-T04, G2-T05 |
| I-07 split-K adaptativo | G2-T03, G2-T05 |
| I-08 tile/wide prefill | G1-T03, G1-T04 |
| I-09 auto-tuning prefillB | G1-T05 |
| I-10 aceitação/speculação | G3-T03, G3-T04, G3-T05 |
| I-11 spec abort | G3-T03 |
| I-12 snapshots/q6 embed | G4-T03, G4-T04 |
| I-13 startup | G4-T05, G5-T03 |
| I-14 simplificação/dedupe | G5-T04, G5-T05 |
| I-15 NEON snapshots | G4-T06 |
| Medição/gates | G0-T01..T04 |
| Certificação | G6-T01..T03 |

---

## Apêndice C — Ordem de execução sugerida

1. **G0 completa** (medição/gates) — sem isso, qualquer ganho é ruído.
2. **G1-T01/T02** (quick wins de prefill) + **G3-T01/T02** (quick wins de hybrid) em paralelo, se os arquivos não colidirem.
3. **G1-T03/T04** e **G2-T01/T02** — decidir wide e fast path bit-exact.
4. **G2-T03/T04/T05** — split-K adaptativo e GQA6 opt-in.
5. **G4** — memória/startup em paralelo com G3-T03/T04.
6. **G5** — limpeza/pipelines depois que os caminhos vencedores estiverem definidos.
7. **G6** — certificação final.

**Primeiro sprint recomendado:** G0-T01, G0-T02, G1-T01, G1-T02, G3-T01, G3-T02. São bit-exact, de baixo risco e atacam prefill + overhead do hybrid.

---

## Apêndice D — Comandos de referência

```bash
# Default curto
rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=hybrid --lmhead=exact_i8 --prefix-cache=0 --prompt-index=0 --gen=32 --max-ctx=2048 --temp=0

# Profile de atenção/componentes
rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=hybrid --lmhead=exact_i8 --prefix-cache=0 --profile --profile-ctx=8192 --profile-b-max=8 --max-ctx=8576

# Trace de CBs/dispatches
rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=hybrid --lmhead=exact_i8 --prefix-cache=0 --prompt-index=0 --gen=16 --max-ctx=2048 --trace --warmup

# Wide prefill A/B
rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=base --lmhead=exact_i8 --prefix-cache=0 --prompt-ids="$(python3 -c 'print(",".join(["1000"]*1024))')" \
  --gen=1 --max-ctx=2048 --wide-prefill=0

# Gates
rtk bun run scripts/quality/run-gates.ts
rtk bun run scripts/quality/quant-gates.ts
rtk bun run scripts/smoke/run.ts
```

---

## Apêndice E — Riscos transversais

| Risco | Mitigação |
|---|---|
| Load/thermal da máquina | A/B intercalado, mediana/spread, guarda; não comparar dias |
| 1–2 ULP em atenção MMA | Gate tight/lossy; default bit-exact; opt-in |
| Register spill no GQA6/B=8 | Tile de Q (24 rows), 2 TGs/KV head, medir shared |
| Page-in de 15 GB | Não prometer startup além do SSD; medir warm/cold |
| Remover pipeline usado por fallback | Mapear flags→pipelines; falhar cedo; testes de modo |
| `model.weights` oficiais | Só leitura; experimentos em `/tmp` |
| Buffer nil após alocação condicional | nil-safe + smoke de todos os modos |
