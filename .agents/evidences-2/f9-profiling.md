# F9 — Reprofile do artefato final

**Data:** 2026-11-27
**Artefato:** `artifacts/qwen3.8-27b` (split, default `hybrid`, `exact_i8`, KV FP16)
**Máquina:** Apple M3 Max 36 GB, GPU de **30 cores** (não 40). Load average 14–28 durante as janelas; números absolutos variam, então a análise usa proporções e A/B intercalado. Evidências em `.agents/evidences-2/bench/f9/`.

## 1. Mapa de componentes

`--profile --profile-ctx=N --profile-b-max=8` (modo hybrid; tempos por passo, não tok/s do engine):

| Contexto | B | LUT4b | FlashAttn | DeltaNet | Norms/Swi | ExactLM8 | Soma |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2k | 1 | 50,9 ms | 24,3 ms | 2,6 ms | 1,7 ms | 4,7 ms | 84,1 ms |
| 2k | 4 | 106,1 ms | 51,7 ms | 6,2 ms | 2,9 ms | 6,8 ms | 173,6 ms |
| 4k | 1 | 51,3 ms | 50,7 ms | 2,7 ms | 1,9 ms | 4,6 ms | 111,1 ms |
| 4k | 4 | 95,6 ms | 118,9 ms | 4,3 ms | 3,3 ms | 5,8 ms | 228,0 ms |
| 8k | 1 | 53,8 ms | 93,9 ms | 2,6 ms | 1,5 ms | 5,3 ms | 157,0 ms |
| 8k | 4 | 64,3 ms | 160,5 ms | 3,1 ms | 1,6 ms | 5,0 ms | 234,6 ms |
| 8k | 8 | 117,9 ms | 288,8 ms | 4,3 ms | 1,8 ms | 5,2 ms | 418,0 ms |
| 16k | 1 | 50,6 ms | 181,3 ms | 2,6 ms | 1,4 ms | 4,7 ms | 240,6 ms |
| 16k | 8 | 112,0 ms | 643,6 ms | 4,9 ms | 2,0 ms | 4,6 ms | 767,0 ms |

**Leitura:** no curto contexto o `LUT4b` (leitura/dequant dos pesos) domina; a partir de ~4k a atenção cresce linearmente e vira o maior componente (60% em 8k/B=1 e 84% em 16k/B=8). `lm_head`, `DeltaNet` e norms são secundários (<8% juntos).

## 2. Teto de banda no decode curto

- Pesos lidos por passo: ~14,3 GB.
- LUT4b a 2k/B=1: 50,9 ms para ~14,3 GB → **~281 GB/s** (~94% dos ~300 GB/s teóricos).
- Teto de decode B=1 só com leitura de pesos: `14,3 GB / 300 GB/s = 47,7 ms/token` → **~21 tok/s**.
- Base medido limpo: 16,2–16,5 tok/s; sob carga, 11–13 tok/s. O caminho base B=1 está perto do roofline; ganho relevante exige **menos bytes** ou **mais tokens por leitura** (especulação).

## 3. Atenção e split-K

Trace do hybrid em prompt curto: 419 dispatches/token, GPU 97,8% do wall, CPU encode+host ~1,4%, `tok/step=1,875`, MTP 9,55 ms/passo, verify 118 ms/passo.

A/B em 8k (prompt de 8.000 tokens, 8 gerados, hybrid B≈3,5):

| Rodada | Default | `--flash-gqa2=1 --flash-split=4` |
|---|---:|---:|
| 1 (decode) | 13,04 tok/s | 10,35 tok/s |
| 2 (decode) | 11,03 tok/s | 7,48 tok/s |

A/B em 8k/B=1 base: default **6,42 tok/s** vs gqa2-s4 **8,57 tok/s** (+33%; prefill contaminado).

O componente de atenção em 16k com gqa2-s4 cai de **181,3 → 47,0 ms** (B=1) e **643,6 → 300,5 ms** (B=8), mas o e2e hybrid com árvore ficou pior. Hipóteses: custo do merge/partials, seleção de split inadequada para B≥3, ou interação com `ancMask`/tree. O flag é promissor, mas não está pronto para default.

## 4. Prefill

- 1024 tokens: ~7,7 s a quente (~133 tok/s); `--profile` B=256 ~1,56 s (155–165 tok/s).
- TFLOPS do GEMM SB512: 7,45–8,11 (B=256/512). A GPU é de 30 cores; o pico FP32 estimado é ~10,6 TFLOPS (o valor ~14 TFLOPS vale para a GPU de 40 cores). Isso dá **~70–76% de eficiência**, não 53–58%.
- Microbench F4 de tile 64×128/256 threads: **+88%** no GEMM, mas a integração e2e ficou **+3,3% pior** no prefill 1024. Há ganho não capturado na ponte microbench→engine (layout shared, ocupação, epílogo ou seleção de kernel).
- Prefill 64 a quente ~0,45–0,7 s; a 1024 ~6,3–7,7 s. É o maior custo de TTFT e tem headroom de ~1,7× se a eficiência chegar ao pico.

## 5. Especulação e aceitação

- Hybrid no prompt EN curto: `E[tok/step]=1,875`, MTP 18/39, PLD 0/0; em 2k, `2,385` e 18/39.
- O PLD só ajudou em código; o default hybrid não adapta profundidade/força por tipo de prompt.
- `draft` externo ainda vence em código (42,9 tok/s no README), mas não é default.
- O custo de MTP draft é ~9,5 ms/passo e verify ~118 ms/passo; a aceitação baixa limita o ganho.

## 6. Memória e startup

- RSS 15,5–15,8 GB a 8k; prefix slot 729 MB (8k) e 1.300 MB (16k); default 2 slots.
- Snapshot comprimido opt-in: Delta FP16 −50% (159→80 MB), KV INT8 −50% (683→341 MB/slot a 8k), KL 3,8e-5/top-1 100%; ainda não é default.
- `q6` embedding é opt-in e passa (top-1 100%, KL 1,1e-5), economiza ~0,28 GB.
- Startup: 4,07–4,6 s com shader cache; 11–21 s em boot frio; o mmap/page-in dos 15 GB domina. Shader cache já reduziu 0,24→0,01 s.

## 7. Simplificação

- `engine_metal.m` tem ~620 KB, 81 pipelines e 64 sítios de dispatch; boa parte dos kernels é experimental/opt-in (wide-prefill, rope-table, qpack, KV INT8, flash split, epílogo wide).
- `engine.c` tem ~117 KB e ~3,1 mil linhas; o core já está separado.
- Remover do artefato default os caminhos NO-GO reduz código, pipelines, tempo de compilação e risco, sem afetar o decode bit-exato; o ganho de runtime é pequeno, o de manutenção/startup é real.
- O binário tem 547 KB; o custo dominante não é tamanho de binário, é o bundle de 15 GB.

## 8. Oportunidades priorizadas

| # | Oportunidade | Evidência | Impacto esperado | Risco |
|---|---|---|---|---|
| 1 | Split-K/GQA adaptativo para atenção (B/contexto), com merge otimizado e caminho tree | 16k: atn 181→47 ms B=1; e2e 8k B=1 +33% | Alto em 8k/16k (20–45%) | Médio |
| 2 | Revisitar tile 64×128 no prefill e a ponte microbench→engine | microbench +88%, e2e −3,3% | Alto no TTFT (15–40%) | Médio |
| 3 | Aumentar aceitação/`tok/step` do hybrid por prompt (PLD/MTP depth, confidence, roteamento draft) | 1,875–2,385 tok/step; PLD 0 em EN | Médio (10–25% no curto) | Baixo/médio |
| 4 | Reduzir bytes/peso sem perder qualidade (3–3,5 bits, outlier/mixed precision) | LUT4b 281 GB/s, teto 21 tok/s base | Alto no base, mas 3-bit atual é NO-GO | Alto |
| 5 | Tornar snapshots comprimidos default (FP16/INT8) | slot 729→341 MB a 8k, top-1 100% | RAM, não decode | Baixo |
| 6 | Simplificar/remover kernels NO-GO do artefato default | 81 pipelines, 620 KB | Manutenção/startup | Baixo |
| 7 | Prefetch/mlock do bundle no startup | load 4–21 s | 1–3 s no cold start | Baixo |
| 8 | lm_head/Delta: micro-otimizações | 3–5 ms e 2,4 ms | Baixo (<5%) | Baixo |

## 9. Conclusão

O decode curto já está perto do roofline de banda; o ganho grande está em **atenção em contexto longo** e **eficiência do prefill**. O split-K existente mostra que há headroom de 2–4× no componente de atenção, mas a integração e2e com árvore ainda não converte isso. O prefill está a ~70–76% do pico estimado da GPU de 30 cores; o microbench de tile indica que ainda há ganho, mas menor do que a comparação original com 14 TFLOPS sugeria. As demais frentes (lm_head, Delta, dispatches, startup) são secundárias.
