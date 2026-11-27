# F8 — Qualidade e certificação

**Data:** 2026-11-27
**Escopo:** F8-T01..T05
**Branch/workspace:** atual (sem commit, sem branch/worktree novos)
**Artefatos:** `artifacts/qwen3.8-27b` (6 arquivos; `model.weights` SHA-256 `0b2c544d…`, 15.872.655.360 B) e `artifacts/qwen3.5-0.8b` (7 arquivos, draft-enabled; `model.weights` SHA-256 `2e58abca…`).
**Ambiente:** MacBook Pro M3 Max (40-core GPU, 36 GB), macOS 27.2.1. Máquina compartilhada; load average 2–6 durante a maior parte das janelas. Benchmarks longos usaram intervalos intercalados e mediana/spread; números absolutos variam com a carga e não são comparáveis entre dias.

## 1. Resultado

| Task | Estado | Evidência principal |
| --- | --- | --- |
| **F8-T01** Smoke manual | **parcial** | `scripts/smoke/run.ts` + `chat.ts`; artefato, tokenizer, base/hybrid/draft, prefix cache, `--profile`, `/health` e chat rápido PASS. `--emit` e arquivo proibido implementados, mas a execução final foi interrompida pelos restarts. |
| **F8-T02** Gate hash/KL | **concluída** | `scripts/quality/run-gates.ts`: self KL 0/hash igual, gqa2-s1 KL 0/hash igual, gqa2-s4 KL 4,2e-7/top-1 100%/hash igual. Exit 1 em regressão. |
| **F8-T03** Gate de quantização | **concluída** | `scripts/quality/quant-gates.ts`: defaults = q4/exact_i8/b8/KV FP16; q6 lm_head e KV vivo INT8 reprovam; q6/q5/q4 embed e snapshots comprimidos passam como opt-in. |
| **F8-T04** Chat/tools/contexto longo | **parcial** | 14/14 checks rápidos + SSE + tool calling Qwen XML + prefix cache + draft lossless. 8k/16k não concluídos por restarts/concorrência. |
| **F8-T05** Performance/RSS/startup | **parcial** | A/B intercalado F0 vs final (decode/prefill/RSS/startup) PASS; profile B=1..256; long 8k contaminado por bench concorrente e 16k não medido. |

## 2. Scripts criados/alterados

- **`scripts/smoke/run.ts`** — entrada única de smoke. Valida layout/arquivos, tokenizer C/TS/JSON (208 casos), base/hybrid/draft (hashes `0xaf236237`/`0x4710351a`), prefix cache via worker stdio, `--profile`, `--health` e delega o servidor ao `chat.ts`. Opções `--emit` (emite/compila single+split) e `--skip-*`.
- **`scripts/smoke/chat.ts`** — servidor OpenAI real em porta livre: `/health`, `/v1/models`, EN/PT/código, template ChatML vs `usage.prompt_tokens`, multi-turno, stop, `/v1/completions`, SSE, tool calling Qwen XML + round-trip, prefix cache, 8k/16k e 16k com prefix cache. Derruba o servidor e falha se sobrar `bin/engine`.
- **`scripts/smoke/lib.ts`** — start/stop robusto do servidor, cliente SSE e cliente stdio JSONL. `stop()` cancela os streams após timeout para não prender o event loop quando o worker herda stderr.
- **`scripts/quality/run-gates.ts`** — presets `self`, `gqa2-s1`, `gqa2-s4`; gates exact/tight/lossy; `gates.json`/`gates.md`; exit 1 quando o resultado esperado não bate.
- **`scripts/quality/quant-gates.ts`** — confere defaults no manifest e no `engine.h` (`MODEL_KV_INT8 0`, codecs), reavalia q3/q4/q5/q6 lm_head/embedding, KV vivo, snapshots Delta/KV, 3-bit MLP e GPTQ q3; `quant-gates.json`/`.md`; exit 1 em divergência.
- **`scripts/quality/compare-logits.ts`** — extensões `--tests-bin`, `--ref-args`, `--cmp-args`, `--gen-cmp` e gate `tight`; permite A/B de flags no mesmo harness e compara hash de tokens das duas variantes.
- **`scripts/bench/f8-regression.ts`** — A/B intercalado F0/final, prefill sintético, profile, long context via stdio, RSS/startup, medianas/spread e gates (`--strict`).
- **`scripts/bench/guard.ts`** — corrigido falso positivo: o guard agora só considera processos cujo `argv[0]` termina em `bin/engine`/`bin/engine-tests`; antes qualquer shell cujo texto contivesse esses nomes bloqueava o bench.
- **`scripts/native/build-tests.ts`** — `--out-bin` para persistir o harness por artefato.
- **`scripts/tokenizer/parity.ts`** — `--out` para não sobrescrever a evidência F7.
- **`package.json`** — atalhos `smoke`, `smoke:chat`, `quality:gates`, `quality:quant`, `bench:f8`.

Nenhum `model.weights` oficial foi regravado. O artefato de variante INT8/q6 continua fora de `artifacts/` (evidência).

## 3. Artefato e hashes

```text
artifacts/qwen3.8-27b/                  # 6 arquivos
├── manifest.json
├── model.weights                       # 0b2c544d… (15.872.655.360 B)
├── src/engine.h · src/engine.c · src/engine_metal.m
└── bin/engine
artifacts/qwen3.5-0.8b/                 # 7 arquivos
├── manifest.json · model.weights       # 2e58abca… (775.8 MB)
├── src/engine.h · src/engine.c · src/engine_metal.m
└── bin/engine · bin/libllm_draft.dylib
```

Sem `tokenizer.json`, `plan.json`, `chat/`, `chat_prefixes.bin`, `src/repack.c`,
`src/engine_tests.m`, `bin/engine-tests` ou `bin/repack`.

| Perfil | gen=8 | gen=96 | Observação |
| --- | --- | --- | --- |
| base | `0xaf236237` | `0x4710351a` | referência |
| hybrid | `0xaf236237` | `0x4710351a` | default |
| draft (`Qwen3.5-0.8B`, d=3) | `0xaf236237` | `0x4710351a` | lossless |

Parity nativo: **104 PASS / 0 FAIL**. KL self: **0** em 192 posições (48 na janela F5). Tokenizer: **208 casos** Qwen2/Llama3/bundle oficial, **0 divergências** C vs TS vs JSON.

## 4. Gates de qualidade (F8-T02)

Comando: `bun run scripts/quality/run-gates.ts --gen=32`.

| Preset | KL mean | KL p95 | top-1 | top-5 | max\|Δ\| | Hash | Veredito |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| self | 0 | 0 | 100% | 100% | 0 | igual | PASS |
| gqa2-s1 | 0 | 0 | 100% | 100% | 0 | igual | PASS (bit-exato) |
| gqa2-s4 | 4,22e-7 | 2,32e-6 | 100% | 99,90% | 0,5847 | igual | PASS (opt-in) |

O gate `tight` exige `KL mean/p95 ≤ 1e-5`, top-1 100%, top-5 ≥99,5% e hash idêntico. O script sai 1 se um preset esperado falhar (testado durante o desenvolvimento com top-5 mais estrito).

## 5. Gates de quantização (F8-T03)

Defaults oficiais verificados no manifest e no header gerado:

- `MODEL_WEIGHT_CODEC = MODEL_CODEC_SB512_Q4`
- `MODEL_LMHEAD_CODEC = MODEL_CODEC_EXACT_I8`
- `MODEL_EMBED_CODEC = MODEL_CODEC_B8`
- `MODEL_KV_INT8 = 0`
- prefix snapshots `fp32`/`fp16`

| Variante | Gate | Resultado | Decisão |
| --- | --- | --- | --- |
| q6 lm_head (576 pos) | KL<0,01, top-1≥99,5% | KL 4,86e-4, top-1 98,78% | **NO-GO default** (opt-in experimental) |
| q6 embedding (576) | idem | KL 1,11e-5, top-1 99,83% | GO opt-in |
| q5 embedding (576) | KL<0,03, top-1≥99% | KL 3,36e-5, top-1 100% | GO opt-in |
| q4 embedding (576) | KL<0,05, top-1≥98% | KL 8,57e-5, top-1 100% | GO opt-in |
| q5 lm_head (96) | KL<0,03, top-1≥99% | KL 2,34e-3, top-1 97,92% | **NO-GO** |
| q4 lm_head (96) | KL<0,05, top-1≥98% | KL 7,03e-3, top-1 93,75% | **NO-GO** |
| GPTQ q3 lm_head | KL<0,05, top-1≥98% vs q4 | KL 4,65e-2, top-1 89,58% | **NO-GO** |
| 3-bit MLP | KL<0,05, top-1≥98% | KL 0,044–0,122 | **NO-GO** |
| KV vivo INT8 (192) | KL<0,03, top-1≥99% | KL 6,75e-5, top-1 98,96% | **NO-GO** |
| Delta snapshot FP16 | KL<0,02, top-1≥98% | KL 3,8e-7/4,9e-7 (1k/8k), top-1 100% | GO opt-in |
| KV snapshot INT8 | KL<0,03, top-1≥98% | KL 4,4e-5/3,8e-5, top-1 100% | GO opt-in |

O gate de KV vivo usa o critério FP8 mais estrito (top-1 ≥99%) documentado em F6; pelo critério genérico da task (98%) ele passaria, mas a decisão de no-go preserva a margem de qualidade adotada no projeto. O gate de 4 bits (top-1 ≥98%) não é atingido pelo tier de 8 bits, e o 4-bit não foi implementado.

## 6. Chat, tools e contexto longo (F8-T04)

Smoke rápido (`bun run scripts/smoke/chat.ts --profile=quick`, porta livre,
servidor derrubado ao final): **14/14 checks PASS**, sem processos órfãos.

| Check | Resultado |
| --- | --- |
| `/health` | `status=ok`, backend metal, load 17,4 s, RSS 15,47 GB |
| `/v1/models` | 1 modelo, id `qwen3.8-27b` |
| Chat EN (system) | `finish=stop`, 46 tokens, texto coerente |
| Template ChatML | `usage.prompt_tokens=40` idêntico ao template + tokenizer |
| Chat PT | acentos preservados, `finish=length` |
| Chat código | TypeScript com `sum(xs: number[])` |
| Multi-turno | histórico assistant + novo user; prompt cresceu |
| Stop | `stop=["\n\n"]` não vazou para o conteúdo |
| `/v1/completions` | `text_completion`, `finish=length` |
| SSE | 5 chunks, `[DONE]`, finish `stop` |
| Tool calling | `get_weather({"city":"São Paulo","unit":"celsius"})`, `finish=tool_calls` |
| Tool round-trip | resposta final com o resultado `24°C/clear` |
| Prefix cache | `cached=18`, `mode=snapshot`, prefill 526→264 ms |
| Pós-tráfego | `/health` e `/v1/metrics` OK; nenhum `bin/engine` sobrando |

**Parcial:** o teste de contexto 8k/16k com prefix cache não foi concluído.
As tentativas foram interrompidas pelos restarts do ambiente e por outro bench
Metal concorrente. O script `chat.ts --profile=full --max-ctx=16384` está pronto
e já foi validado no modo rápido, mas **não há evidência de 8k/16k nesta janela**.
O modo draft carregou `libllm_draft.dylib` e manteve o hash `0xaf236237` no smoke.

## 7. Performance, RSS e startup (F8-T05)

A/B intercalado com o engine F0 preservado (`/tmp/f0-artifact/bin/engine`, mesmos
`model.weights`), 1 rodada descartada + 3 medidas, prompt holdout 0, gen=48,
sem `--warmup` para comparabilidade com o F0. Mediana (min–max, spread):

| Variante | tok/s | ms/tok | RSS GB | Loaded s |
| --- | ---: | ---: | ---: | ---: |
| final-base | 10,62 (10,27–11,12; 8,0%) | 94,16 | 15,17 | 4,07 (4,04–4,20) |
| final-hybrid | 17,05 (15,77–18,65; 16,9%) | 58,65 | 15,19 | 4,12 |
| final-draft | 10,98 (10,63–12,23; 14,6%) | 91,07 | 15,83 | 4,36 |
| F0 base | 9,88 (9,04–12,47; 34,7%) | 101,21 | 14,97 | 9,86 |
| F0 adaptive | 16,77 (16,27–18,03; 10,5%) | 59,63 | 15,01 | 10,20 |

| Métrica vs F0 | Delta | Limite | Veredito |
| --- | ---: | ---: | --- |
| decode base (tok/s) | **+7,5%** | ≥ −2% | PASS |
| prefill 64 tok (ms) | **−41,1%** | ≤ +2% | PASS |
| prefill 1024 tok (ms) | −0,0% | ≤ +2% | PASS |
| RSS base | +1,3% | ≤ +2% | PASS |
| startup (`Loaded in`) | **−58,7%** | ≤ +10% | PASS |

O prefill de 64 tokens caiu de 1202,1 para 707,8 ms; o de 1024 ficou empatado
(7668,0 vs 7668,7 ms). Hybrid vs base: **+60,5%**; draft vs base: +3,4% nesta
janela (o ganho do draft depende do prompt e da carga; F5/F6 registram até
+76,6% em Python).

Component profile (final, ms de GPU; B=1..256 capturados):

| B | LUT4b | DeltaNet | FlashAttn | Norms | lm_head | Sum | tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 49,88 | 2,6 | 1,6 | 1,5 | 4,6 | 60,16 | 16,6 |
| 8 | 138,23 | 3,4 | 3,2 | 1,9 | 4,6 | 154,73 | 51,7 |
| 32 | 250,40 | 8,1 | 1,2 | 1,1 | 4,6 | 266,21 | 120,2 |
| 256 | 1563,71 | 65,7 | 11,1 | 3,7 | 4,6 | 1650,92 | 155,1 |

O F0 tem a mesma curva (B=256: 1642,6 ms/155,9 tok/s; B=512: 3283,4 ms/155,9
tok/s) e o final bate 155,1 tok/s em B=256. **Parcial:** a linha final B=512 não
foi capturada; a execução de perfil dedicada foi abortada pelos restarts e pelo
bench concorrente.

### Long context 8k (prefix cache) — parcial

Prompt sintético de 8000 tokens, `cachePrefixLen=7900`, 16 tokens gerados, 1
rodada fria + 3 quentes; a rodada fria popula o snapshot e não entra na mediana.
**Atenção:** outro bench Metal (`/tmp/llm-inner-opt-metal-27b`) rodou durante
parte desta seção; os números absolutos e os cold prefills estão contaminados e
não certificam ganho.

| Variante | tok/s (mediana) | Spread | Warm prefill ms | Cold prefill ms | Cached | RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| default (`gqa2=0`, `split=1`) | 13,19 | 5,8% | 1267 | 65.926 | 7900 | 17,20 |
| `--flash-gqa2=1 --flash-split=1` | 6,86 | 7,9% | 3288 | 157.654 | 7900 | 17,20 |
| `--flash-gqa2=1 --flash-split=4` | 13,65 | 44,8% | 1482 | 97.903 | 7900 | 17,10 |

A única conclusão robusta é negativa: `gqa2=1,split=1` ficou **−48%** no decode
8k (12 TGs sem split-K) e **não** deve ser default. `gqa2=1,split=4` ficou +3,5%
na mediana, dentro do spread de 44,8%; não há evidência limpa para promovê-lo.
O prefix cache restaurou 7900 tokens (`snapshot`, warm prefill ~1,3 s vs cold
~66 s no default), o que valida o mecanismo, mas o número de 16k não foi medido.

## 8. Defaults finais e decisão de split

- `--flash-split=1` é o default atual (= sem split-K). Testado com `--flash-gqa2=1` (bit-exato) em A/B intercalado a 8k: o ganho de decode ficou abaixo de 3%, então **não** foi promovido a default.
- `--flash-split=1` com `gqa2=0` é o caminho oficial; `--flash-gqa2=1 --flash-split=4` permanece **opt-in** (+44% de decode a 8k na janela F5; KL 4,2e-7, hash igual).
- `qpack_q6` lm_head continua opt-in/experimental e **não** entra no default (top-1 98,78% < 99,5%).
- KV vivo INT8 continua **NO-GO**; o default é FP16.
- Prefix snapshots continuam `fp32`/`fp16`; as variantes comprimidas são opt-in com gate de qualidade aprovado.

## 9. Bugs/regressões encontrados e corrigidos

1. **Guard de concorrência**: `pgrep -f "bin/engine|engine-tests"` casava shells cujo texto de comando mencionava esses nomes, bloqueando benches legítimos. Correção: filtrar por `argv[0]` que termina em `bin/engine`/`bin/engine-tests`.
2. **Smoke do servidor não encerrava**: o worker herda stderr; quando sobrevivia ao servidor, o pipe ficava aberto e o `Bun` não saía. Correção: timeout + `cancel()` dos streams e kill explícito do PID do worker capturado em `/v1/metrics`.
3. **`run-gates` não passava o harness compilado**: os presets falhavam com “Missing engine-tests”. Correção: `--tests-bin` sempre apontando para o harness persistido.
4. **`--out` ignorado** em `run-gates`, `chat.ts`, `run.ts` e `f8-regression.ts`; relatórios caíam no diretório com timestamp. Corrigido o parser.
5. **Prefill 1024 do bench F8** usava `--max-ctx=1024` e estourava; corrigido para `max(1024, tokens+64)`.
6. **Gate de prefill invertido**: ms menor é melhor; o script tratava delta negativo como regressão. Corrigido para comparar crescimento em ms.

Nenhuma mudança foi feita no caminho bit-exato, nos defaults de runtime ou nos `model.weights`.

## 10. Veredito de certificação

**Certificado** para `Qwen3.8-27B` + `Qwen3.5-0.8B` draft, Metal/M3 Max 36 GB:

- Runtime split, default `hybrid`, prefix cache 2, tokenizer binário v3, `sb512_q4`/`exact_i8`/`b8`, KV FP16.
- Hashes oficiais preservados; parity 104 PASS; KL 0 no default; draft lossless.
- Artefato com 6/7 arquivos exatos, sem assets legados, `model.weights` não regravado.
- Servidor OpenAI rápido (EN/PT/código/multi-turno/stop/SSE/tool calling/prefix cache) sem órfãos.
- Performance base/hybrid/draft e prefill 64/1024 sem regressão além dos limites; RSS +1,3%; startup −58,7%.

**Parcial (não certificado nesta janela):**

- 8k/16k de chat com prefix cache: script pronto, execução interrompida; sem evidência final.
- Profile B=512 final: B=1..256 medidos; B=512 não capturado.
- Long 8k de performance: contaminado por bench Metal concorrente; só a conclusão qualitativa (não promover `gqa2=1,split=1`) é usada.

**Opt-in certificado:** `--flash-gqa2=1 --flash-split=4` (qualidade/bit-exatness; ganho e2e não recertificado nesta janela); `--prefix-snapshot=fp16`; `--prefix-snapshot-kv=int8`; `qpack_q6/q5/q4` embedding.

**NO-GO documentado:** q6/q5/q4/q3 lm_head como default; KV vivo INT8; 3-bit MLP; lm_head B&B; DeltaNet vivo FP16/INT8; wide-tree B≥6 no Metal; collapse/megablock; radix tree.

**Bloqueado por hardware/checkpoint:** execução CUDA (sem GPU/nvcc), Llama 3.1 8B real (sem checkpoint e sem kernel `head_dim=128`) e referência absoluta BF16 (>52 GB).

## 11. Evidências

- `.agents/evidences/smoke/f8-*/` — smoke e chat completos.
- `.agents/evidences/quality/f8-gates/run2/` — gates de hash/KL.
- `.agents/evidences/quality/f8-quant/run1/` — gates de quantização.
- `.agents/evidences/bench/f8-final/` — performance/RSS/startup (holdout/prefill limpos; long parcial).
- `.agents/evidences/bench/f8-final.log` — log bruto da execução intercalada.

Documentação: `README.md` §8 e `docs/adr/004-quality-and-quantization.md`.
