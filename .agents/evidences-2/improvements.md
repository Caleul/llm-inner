# Evidências 2 — Improvements

**Data:** 2026-11-27
**Base:** artefato final F0–F8 + profiling F9 + revisão cega externa
**Alvo:** Apple M3 Max, GPU **30 cores**, 36 GB, macOS; runtime Metal split (`engine.h` + `engine.c` + `engine_metal.m`)
**Objetivo:** continuar a otimização com propostas auditadas, experimentos reproduzíveis e gates de qualidade. Este arquivo é o backlog vivo; o plano executável do ciclo está em `.agents/evidences-2/tasks.md`, e o `tasks.md` da raiz fica como histórico do ciclo anterior.

**Regras rápidas**
- Default deve permanecer bit-exato/lossless: hashes `0xaf236237` (gen8) e `0x4710351a` (gen96), parity 104 PASS, KL 0.
- Variantes lossy só entram como opt-in e com gate explícito (top-1/KL/max|Δ|).
- Não regravar `model.weights` oficiais; experimentos usam `/tmp` ou `artifacts/<slug>-exp`.
- Benchmarks com A/B intercalado e mediana/spread; a máquina é compartilhada e o load varia 2–28.
- Toda mudança de código deve passar `typecheck`, `biome check src scripts`, `line-rules`, `core-contract`, hash/parity e, quando aplicável, `--profile`/trace.

---

## 1. Estado de partida

### 1.1 Artefato e defaults

| Item | Valor |
|---|---|
| Fontes 27B | `engine.h` 60 KB / 863 linhas; `engine.c` 117 KB / 3.093 linhas; `engine_metal.m` 620 KB / 13.494 linhas |
| Arquivos 27B | `manifest.json`, `model.weights`, `bin/engine`, 3 fontes (6 no total) |
| Draft 0.8B | 7 arquivos, incluindo `bin/libllm_draft.dylib` |
| Pesos | 27B 15.872.655.360 B; 0.8B 813.481.984 B (SHA preservados) |
| Default | `--mode=hybrid`, q4 SB512, `exact_i8`, embed b8, KV FP16, prefix cache 2, `flash-gqa2=0`, `flash-split=1`, `wide-prefill=0`, `rope-table=0`, tokenizer binário v3 |
| Opt-in | `qpack_q6/q5/q4` embed, q6 lm_head (não default), snapshots `fp16`/`int8`, `flash-gqa2=1 --flash-split=4`, prefix cache até 5 com compressão |

### 1.2 Performance e qualidade de referência

| Métrica | Valor |
|---|---|
| Decode base B=1 curto | 16,2–16,5 tok/s |
| Decode hybrid curto | 32,9 tok/s (28,7 EN / 31,2 PT / 40,9 Python) |
| Decode draft | 28,6 tok/s (42,9 Python) |
| Prefill 64 / 1024 | ~142 / ~120–158 tok/s |
| Profile B=256 / B=512 | 155–165 / 173 tok/s |
| RSS | 15,0–15,8 GB |
| Startup | 4,1–4,6 s com shader cache; 11–21 s a frio |
| Trace hybrid | 419 dispatches/token, GPU 97,8% do wall, CPU encode+host ~1,4% |
| Qualidade default | parity 104 PASS, KL 0, hashes preservados, draft lossless |
| Memória | pesos 14,3 GB; KV 604 MB @8k; Delta 373 MB; scratch 119 MB (B=256); prefix slot 729 MB @8k / 1,3 GB @16k |

### 1.3 Componentes por contexto (hybrid, ms/passo)

| Contexto | B | LUT4b | FlashAttn | DeltaNet | Norms/Swi | ExactLM8 | Soma |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k | 1 | 50,9 | 24,3 | 2,6 | 1,7 | 4,7 | 84,1 |
| 2k | 4 | 106,1 | 51,7 | 6,2 | 2,9 | 6,8 | 173,6 |
| 4k | 1 | 51,3 | 50,7 | 2,7 | 1,9 | 4,6 | 111,1 |
| 4k | 4 | 95,6 | 118,9 | 4,3 | 3,3 | 5,8 | 228,0 |
| 8k | 1 | 53,8 | 93,9 | 2,6 | 1,5 | 5,3 | 157,0 |
| 8k | 4 | 64,3 | 160,5 | 3,1 | 1,6 | 5,0 | 234,6 |
| 8k | 8 | 117,9 | 288,8 | 4,3 | 1,8 | 5,2 | 418,0 |
| 16k | 1 | 50,6 | 181,3 | 2,6 | 1,4 | 4,7 | 240,6 |
| 16k | 8 | 112,0 | 643,6 | 4,9 | 2,0 | 4,6 | 767,0 |

**Leitura:** curto = leitura de pesos; 4k+ = atenção cresce linearmente e domina (60% em 8k/B=1, 84% em 16k/B=8). `lm_head`, DeltaNet e norms são <8% juntos.

### 1.4 Correções importantes ao review cego

- A GPU é **30 cores**, não 40. O pico FP32 estimado é ~10,6 TFLOPS (não ~14). O prefill de 8,1 TFLOPS é **~76%** do pico, não 53–58%; o headroom é ~1,3×, não ~1,7×.
- O tráfego de KV em 16k é ~1,07 GB por leitura completa; com GQA 6×/B=8 chega a ~51,5 GB, mas 643 ms implica ~80 GB/s, muito abaixo dos 300 GB/s. O gargalo de atenção não é só DRAM: é instrução/latência/ocupação/redundância de trabalho. Ganho de GQA6 pode ser grande, mas não necessariamente 15×.
- Os 81 pipelines e 64 sítios de dispatch são reais; “~50 pipelines não usados” é estimativa e precisa ser medida por config.
- `sb512_mma_b64_128r` (EPI=1) só é usado com `--wide-prefill & 1` e B≥128; o default `wide-prefill=0` usa `b64_64r`, então o bug do epílogo é **latente** e bloqueia justamente o caminho wide que se tentou otimizar no F4.

---

## 2. Auditoria do review cego

Texto integral em `.agents/evidences-2/blind-review.md`. Status: **C** = confirmado no código; **H** = hipótese a medir; **N** = novo/observação nossa.

| # | Proposta/achado | Evidência no código | Status | Nota |
|---|---|---|---|---|
| A1 | Epílogo EPI=1 com stores não coalescidos (`m=t>>3`, `n=t&7`) | `engine_metal.m:2137-2143`; `sb512_res_rm_b128e` em 4168 usa `m=t&7`, `n=t>>3` | **C** | 8 lanes escrevem batch com stride `P.rows`; corrigir para `m=t&7`, `n=t>>3`, ler `dst[m*8+n]`; bit-exact. |
| A2 | `sb512_tile_body` carrega X antes dos pesos | `engine_metal.m:2094` (load_x) antes de `2096` (decode_w) | **C** | Inverter a ordem para emitir o fetch de pesos primeiro; bit-exact. |
| A3 | `sb512_gate_up_swiglu_b128` usa 32 KB de shared | `engine_metal.m:3985+`; `sBuf[8192]` | **C** | Cabe em 24 KB com epílogo coalescido; libera 1 TG/core. |
| A4 | GQA2/split sempre executa merge, mesmo split=1 | `engine_metal.m:10801-10815` | **C** | `split=1` deveria escrever direto em `Oxt` e pular `bFlashPart`/merge. |
| A5 | GQA2 funde só 2 dos 6 Q heads por KV head | `engine_metal.m:6654+` | **C** | 12 TGs em B=1; 3 TGs por KV head; ainda há redundância. |
| A6 | Hybrid usa 2–3 command buffers e syncs extras | `engine.c:2121-2190`; `metal_mtp_draft` 12209; `flush_mtp_catchup` 12057; `forward_tree` 12099 | **C** | `pld_lookup` roda antes; se `pldCnt==0`, ainda faz `mtp_draft`→CPU→`forward_tree` em vez de `TREE_SOURCE_MTP_LINEAR`. |
| A7 | `attn_flash_tree_aot` checa `p>=basePos` por key e usa loads escalares | `engine_metal.m:6256+` | **C** | Hoist do branch por tile; `half4`/`uint2` no QK loop; validar ULP/ordem. |
| A8 | Scratch `bGate/bUp/bOout/bDown` alocado sempre | `engine_metal.m:9669-9673` | **C** | 46 MB em cap=256 / 92 MB em cap=512; alocar condicional/lazy, mas há fallback não-epilogue; validar todos os modos. |
| A9 | `bufRopeTab` e `bFlashPart` sempre alocados | `engine_metal.m:9602`, `9693` | **C** | 4 MB @16k + 1,6 MB; alocar só com `useRopeTable`/`flashGqa2`. |
| A10 | `mips_probe_qpack_xt` indexa `k = sb*512 + g*8 + j` | `engine_metal.m:7661` | **C (provável bug)** | Grupo tem 64 pesos; `k` deveria ser `g*64+j`; validar com probe/teste. Não afeta o decode default. |
| A11 | `ngram_lookup`, `gemm_f32_ab_mma`, `tiles256`, macros MTP_DRAFT_* mortos | `engine.c:386`; `engine_metal.m:4272/9151/10208`; `engine.h:651-653` | **C** | Remover; `pld_lookup` substitui `ngram_lookup`; `tiles256` só é atribuído. |
| A12 | Prefix save/restore escalar | `engine_metal.m:12442+`, `12579+` | **C** | `dispatch_apply` por camada, mas conversão FP32↔FP16/INT8 escalar; NEON pode dar 4–6×. |
| A13 | 81 pipelines no boot | `init_pipelines` 9100–9210 | **C** | Gate por config/macro; medir cold compile com `--shader-cache=0`; cache quente já é 0,01 s. |
| A14 | GQA6 × B-batched MMA no decode | `attn_flash_tree_aot` 24 TGs; `attn_flash_prefill_mma` já usa MMA | **H** | Proposta de maior impacto; 30-core tem 30 TGs; GQA6 reduz TGs, então precisa split-K adaptativo. Lossy 1–2 ULP; opt-in. |
| A15 | Fusão dos CBs do hybrid economiza 1,5–4 ms/passo | trace + código | **H** | Medir `commandBuffers`, `waitMs-gpuMs`, tok/s; bit-exact. |
| A16 | Fast path bit-exact na atenção escalar (+25–45%) | branch/loads | **H** | Pode ser o quick win de maior impacto sem lossy. |
| A17 | Snapshot default comprimido/q6 embed | F3/F6 | **H (já validado como opt-in)** | Delta FP16 + KV INT8: KL 3,8e-5/top-1 100%; q6 embed top-1 100%; RAM, não decode. |
| A18 | Pipeline gating reduz 50–60% do cold shader compile | `init_pipelines` | **H** | Cache quente já resolve; medir boot frio. |
| A19 | Deduplicar kernels AOT/não-AOT | `attn_flash_tree`/`_aot`, `mtp2`/`_aot` | **H** | `function_constant` pode remover ~200 linhas; ganho de manutenção, não runtime. |
| A20 | M3 Max 30 vs 40 cores | `system_profiler`: 30 cores | **C** | Corrigir todas as estimativas de pico; ver §1.4. |

---

## 3. Backlog priorizado

### P0 — Quick wins bit-exact (baixo risco, medir já)

#### I-01 — Corrigir epílogo/ordem de carga do GEMM wide
- **Onde:** `templates/shaders/02a2_quant_sb512_experiments.metal` (`sb512_tile_body`, `sb512_mma_b64_128r`, `sb512_gate_up_swiglu_b128`).
- **Mudança:** `m=t&7; n=t>>3; dst[m*8+n]`; emitir carga de pesos antes de `load_x`; epílogo coalescido no gate/up b128; shared 24 KB.
- **Por que:** o kernel wide só é usado com `--wide-prefill`; o F4 viu +88% no microbench e −3,3% no e2e. O epílogo uncoalescido é o suspeito principal.
- **Gate:** hash 0 ULP; prefill 1024 e `--profile` B=256/512; meta +15–35% no GEMM wide; sem regressão no default.
- **Dependências:** nenhuma.

#### I-02 — Fusionar CBs do hybrid e usar MTP_LINEAR quando PLD=0
- **Onde:** `templates/engine/core/engine_generate.c` (bloco hybrid), `templates/engine/metal_backend.m`/`engine_metal.m` (`metal_mtp_draft`, `flush_mtp_catchup`, `metal_forward_tree`).
- **Mudança:** inlinear `encode_warmup_mtp_slice` no CB do draft; se `pldCnt==0`, chamar `TREE_SOURCE_MTP_LINEAR` (catchup+commit+MTP+verify em 1 CB) em vez de `mtp_draft` + `forward_tree`.
- **Gate:** `--trace` mostra queda de commandBuffers/sync; hash idêntico; meta 1,5–4 ms/passo.
- **Dependências:** nenhuma.

#### I-03 — Alocação condicional de scratch
- **Onde:** `templates/engine/metal_runtime.m` (`alloc_runtime_buffers`).
- **Mudança:** alocar `bGate/bUp/bOout/bDown` só quando o caminho não-epilogue/wide puder rodar; `bufRopeTab` só com `useRopeTable`; `bFlashPart` só com `flashGqa2`.
- **Gate:** RSS −52 a −98 MB; todos os modos default/hybrid/draft/prefix continuam; hash.
- **Risco:** caminhos de fallback (B<16, MTP, wide) precisam continuar válidos; preferir lazy allocation se houver dúvida.

#### I-04 — Remover código/pipelines mortos e corrigir probe
- **Onde:** `engine.h`, `engine.c`, `engine_metal.m`.
- **Mudança:** remover `gemm_f32_ab_mma`/`pSmallAbMma`, `ngram_lookup`, `tiles256`, macros `MTP_DRAFT_*`; corrigir `mips_probe_qpack_xt` para `g*64+j`; gate de `make_pipe` por config/macro.
- **Gate:** build e boot; `--shader-cache=0` mede compile frio; sem mudança de tokens; probe test.
- **Nota:** `gemm_f32_ab_mma` só é inicializado, nunca dispatchado; confirmar com grep antes de remover.

#### I-05 — Fast path bit-exact na atenção escalar
- **Onde:** `templates/shaders/04_attention_flash.metal` (`attn_flash_tree_aot`).
- **Mudança:** hoist `isPrefixTile = (linearCausal != 0) || (p0+tLen <= basePos)`; QK com `half4`/`uint2` e ordem de lane preservada.
- **Gate:** `--profile` 8k/16k FlashAttn; hash/parity; meta +25–45% no componente sem lossy.
- **Risco:** mudar a ordem de `d` pode mudar 1 ULP; validar e manter a ordem original se necessário.

### P1 — Atenção (maior impacto em contexto longo)

#### I-06 — GQA6 × B-batched MMA + split-K adaptativo
- **Onde:** `04_attention_flash.metal`, `encode_attn_flash`/`engine_metal.m`.
- **Ideia:** 1 TG por KV head (4 TGs) processa os 6 Q heads (× B) com `simdgroup_half8x8`; split-K dinâmico (`split=clamp(totalSpan/512,1,16)`) para preencher 30 cores; `split=1` escreve direto, sem merge.
- **Gate de qualidade (lossy opt-in):** top-1 ≥99,5%, KL<1e-3, max|Δlogit|<1e-2 vs `attn_flash_tree_aot`; e2e 8k/16k; meta 2–10× no componente.
- **Gate bit-exact:** variante escalar com GQA6 + half4 (I-05) deve manter hash.
- **Riscos:** registro/spill com 48 Q rows em B=8; testar tile de Q (24 rows) e 2 TGs/KV head; validar `ancMask`/tree.

#### I-07 — Corrigir/ativar o split-K existente por B/contexto
- **Mudança:** pular merge quando `split==1`; selecionar `flashGqa2` só quando `TGs < cores` (B=1/2, ctx≥4k); para B≥3, testar split=2 ou manter o kernel atual; instrumentar partials.
- **Gate:** A/B intercalado 8k/16k; default bit-exact; meta +20–40% a 8k/B=1, sem regressão em hybrid B≥3.
- **Evidência:** componente 16k 181→47 ms (B=1); e2e hybrid 8k/B≈3,5 ficou 20–30% pior; é o ponto a resolver.

### P2 — Prefill

#### I-08 — Revisitar o tile 64×128 e a ponte microbench→engine
- **Onde:** `sb512_tile_body`, `sb512_mma_b64_128r`, `encode_sb512`, `02b2_quant_sb512_wide_epilogue.metal`.
- **Mudança:** aplicar I-01, testar `--wide-prefill=1` (GEMM) e `15` (tudo), B=128/256/512; medir shared/ocupação; comparar com `b64_64r`.
- **Gate:** hash 0 ULP; prefill 1024; meta +15–35% no GEMM wide; se não passar, registrar no-go com números.

#### I-09 — Auto-tuning de prefillB/tile por comprimento
- **Mudança:** testar B=64/128/192/256/384/512 por comprimento; heurística só se ganho ≥5% e sem regressão; não repetir o auto-tuning já no-go sem novo mecanismo.
- **Gate:** prefill mediano; hash.

### P3 — Especulação

#### I-10 — Aumentar aceitação/`tok/step` do hybrid
- **Onde:** `core/engine_generate.c` (`hybridMtpD`, `hybridPldD`, `hybridPldStrong`, `specAbort`), `qwen35-hybrid.constants.ts`.
- **Mudança:** varrer profundidades/força por prompt; rotear `draft` para código; medir `MTP_acc`, `NGram_acc`, `Mean tok/step`.
- **Gate:** mediana intercalada EN/PT/código; meta +10–20% no curto; sem regressão em PT; hash.
- **Evidência:** EN 1,875–2,385 tok/step; PLD 0 em EN; draft vence código.

#### I-11 — Fusão/abort de MTP quando a aceitação é baixa
- **Mudança:** usar `specAbort`/`adaptMaxD` com histórico; evitar draft quando `pldCnt==0` e MTP recente <50%; medir.
- **Gate:** sem regressão; hash.

### P4 — Memória/startup

#### I-12 — Defaults de memória com gate
- **Mudança:** avaliar `--prefix-snapshot=fp16 --prefix-snapshot-kv=int8` como default; `qpack_q6` embed; budget de prefix cache.
- **Gate:** KL<1e-3/top-1≥99,5% em restore; RSS −0,3 a −1 GB; sem crash; documentar.
- **Nota:** são opt-in validados; não mexer no lm_head q6 (top-1 98,78%).

#### I-13 — Startup/prefetch/mlock
- **Mudança:** medir `mlock`, `F_RDADVISE`, prefetch paralelo, gate de pipelines; cold load.
- **Gate:** startup −1–3 s; RSS/sem swap; sem regressão.
- **Nota:** page-in de 15 GB é limitado por SSD; não prometer mais que o medido.

### P5 — Simplificação

#### I-14 — Remover caminhos NO-GO do artefato default
- **Mudança:** compilar só kernels usados pela config default; manter experimentos atrás de flags de build; deduplicar AOT/não-AOT com `function_constant`.
- **Gate:** fonte/binário menores; cold compile menor; default bit-exact; nenhum pipeline não usado.
- **Nota:** ganho de runtime pequeno; foco em manutenção/risco/startup.

#### I-15 — NEON nos snapshots
- **Mudança:** `vcvt_f16_f32`/`vcvt_f32_f16` nos loops de save/restore; testar.
- **Gate:** 4–6× no snapshot comprimido; bit-exact vs implementação atual; opt-in.

---

## 4. Ordem de execução sugerida

| Sprint | Itens | Objetivo | Critério de saída |
|---|---|---|---|
| 1 | I-01, I-02, I-04 | Quick wins bit-exact; destravar wide-prefill e remover overhead de CB/código morto | Hash/parity; prefill wide A/B; trace de CBs; typecheck |
| 2 | I-03, I-13, I-15 | RAM/startup: scratch condicional, prefetch/mlock, NEON snapshots | RSS −52–98 MB; startup; snapshots |
| 3 | I-05, I-07 | Atenção bit-exact + split-K adaptativo | Profile 8k/16k; e2e; hash |
| 4 | I-06, I-08 | GQA6 MMA (opt-in) e revisão do prefill wide | Gate lossy; prefill A/B; decisão de default |
| 5 | I-10, I-11, I-12 | Aceitação/speculação e defaults de memória | Holdout EN/PT/código; KL/top-1; RSS |
| 6 | I-14, I-09 | Simplificação e auto-tuning | Fonte/binário; cold compile; sem regressão |

**Primeiro passo recomendado:** I-01 + I-02, porque são bit-exact, de baixo risco e atacam prefill e overhead do hybrid; servem também para validar o harness de A/B antes das mudanças maiores de atenção.

## 5. Experimentos prioritários

1. **I-01 (quick win):** patch do epílogo e ordem de carga; build temp; `--wide-prefill=0/1/15`; prefill 1024; `--profile` B=256/512; hash.
2. **I-02:** `--mode=hybrid --trace` antes/depois; contar commandBuffers, `wait-gpu`, tok/s; hash.
3. **I-05:** `--profile --profile-ctx=8192/16384` antes/depois; hash/parity; comparar FlashAttn.
4. **I-07:** A/B intercalado 8k/16k, B=1 e hybrid B≈3,5; `flash-gqa2/split` 1/2/4; qualidade; decidir default condicional.
5. **I-06:** protótipo GQA6 MMA; microbench/componente; e2e; gate lossy.
6. **I-10:** holdout intercalado EN/PT/código; varrer `hybrid-*`/`spec-abort`; escolher default.
7. **I-03/I-12/I-13:** RSS, startup e snapshots; A/B.

Comandos-base:
```bash
rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=hybrid --lmhead=exact_i8 --prefix-cache=0 --prompt-index=0 --gen=32 --max-ctx=2048 --temp=0

rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=hybrid --lmhead=exact_i8 --prefix-cache=0 --profile --profile-ctx=8192 --profile-b-max=8 --max-ctx=8576

rtk artifacts/qwen3.8-27b/bin/engine --weights=artifacts/qwen3.8-27b/model.weights \
  --mode=hybrid --lmhead=exact_i8 --prefix-cache=0 --prompt-index=0 --gen=16 --max-ctx=2048 --trace --warmup
```

---

## 6. Gates e invariantes

- **Bit-exact default:** hashes `0xaf236237`/`0x4710351a`, parity 104 PASS, KL 0; qualquer mudança default deve reproduzir.
- **Lossy opt-in:** top-1 ≥99,5%, KL<1e-3, max|Δlogit|<1e-2; nunca default sem aprovação.
- **Prefill:** hash idêntico; medir 64/1024 e B=256/512; spread intercalado.
- **RSS:** sem regressão >50 MB fora de alocação intencional; documentar.
- **Startup:** sem regressão >5%; cold/warm separados.
- **Bench:** guarda de concorrência, load/spread, mediana; não comparar dias diferentes sem A/B.

---

## 7. Decisões pendentes

1. Aceitar uma atenção MMA **lossy opt-in** (top-1/KL) ou exigir bit-exact no default? (Recomendação: opt-in para I-06, default bit-exact em I-05.)
2. Tornar snapshots comprimidos/q6 embed default? (Recomendação: sim, após gate de restore; lm_head q6 não.)
3. Remover kernels NO-GO do artefato default ou manter atrás de flags? (Recomendação: remover do default, manter no compilador.)
4. Priorizar I-01/I-02 (quick wins) antes de I-06 (atenção MMA) para ganhar confiança e reduzir risco.

---

## 8. Referências

- `.agents/evidences-2/tasks.md` — plano executável do ciclo 2 (G0–G6, 35 tasks).
- `.agents/evidences-2/blind-review.md` — texto integral da revisão cega.
- `.agents/evidences-2/f9-profiling.md` — profiling desta rodada.
- `.agents/evidences-2/history/f8-report.md` — certificação e defaults.
- Histórico F0–F8 — no commit anterior (removido do workspace).
- `.agents/evidences-2/bench/f9/` — logs de profile, trace e A/B.
- `.agents/evidences-2/external-review/` — prompt e medições enviados ao agente cego; `engine-review.tar.gz`.
- `docs/adr/` — decisões de arquitetura.
