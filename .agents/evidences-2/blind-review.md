# Blind review — 2026-11-27

Revisão recebida de um agente externo que analisou apenas `engine.h`, `engine.c`, `engine_metal.m` e `MEASUREMENTS.md`, sem histórico do projeto. O texto abaixo é preservado para rastreabilidade; a auditoria e o backlog ficam em `improvements.md`.

---

### 1. Code Map

The engine is a single-process C11 + Objective-C/Metal runtime for `qwen3.8-27b` (64 layers: 48 DeltaNet + 16 Full Attention in a 3:1 pattern, `HIDDEN=5120`, `INTER=17408`, `VOCAB=248320`, `ATTN_QH=24`, `ATTN_KVH=4`, `ATTN_GRP=6`, `ATTN_HD=256`, plus 1 MTP layer).

**Execution flow**

* **Startup (`engine.c:engine_state_init` → `engine_metal.m:metal_context_init / metal_load_weights / metal_alloc`)**: Loads `model.weights` via `mmap` + `F_RDADVISE` + optional `mlock`, compiles the embedded MSL string into 81 `MTLComputePipelineState` objects (cached via `MTLBinaryArchive`), builds 26 KB of AOT 0-ULP constants (`qNorm * 1/sqrt(256)` and `expf(aLog)`), allocates KV/Delta state and scratch buffers, and pins weights via `MTLResidencySet`.

* **Prefill (`engine.c:engine_generate` → `engine_metal.m:run_prefill_segment`)**: Chunks the prompt up to `prefillB` (default 256) and packs up to 4 chunks (≤512 tokens) into one `MTLCommandBuffer`. Each layer runs `rmsnorm_to_xt` (2-pass `rmsnorm_inv` + `scale_to_xt_tiled` for `B≥16`), `sb512_mma_b64_64r` (QKV/Z), DeltaNet (`gemv_f32_ab_fused_xt` + `deltanet_conv_tree` + `deltanet_qk_l2norm_batch` + `deltanet_chunkwise_wy_b16`) or Attention (`attn_prep_kv_tree` + `attn_flash_prefill_mma`), and fused epilogue MLP (`sb512_res_rm_b64`, `sb512_gate_up_swiglu_b64`). MTP KV is warmed inline per chunk from `bH`.

* **Decode (`engine.c:engine_generate` → `engine_metal.m:metal_forward_tree / metal_mtp_draft`)**:
  * **Base (`B=1`) / `mtp3` (`B=4`)**: Encodes pending DeltaNet commit + MTP drafts (if `mtp3`) + 64 main layers + `exact_lmhead_i8_mma_xt` + `exact_argmax_batch` into **1 command buffer**.
  * **Hybrid (`MODE_HYBRID`, MTP + PLD tree)**: Calls `metal_mtp_draft` (which first calls `flush_mtp_catchup` in its own CB, then runs MTP passes in a second CB), returns to CPU to merge PLD + MTP into a tree, then calls `metal_forward_tree` in a third CB.

**Where time and bytes go**

* **Short-context decode (2k, `B=1`)**: 84.1 ms/step total — `LUT4b` 50.9 ms (60.5%, ~281 GB/s over 14.3 GB weights), `FlashAttn` 24.3 ms (28.9%), `ExactLM8` 4.7 ms (5.6%), `DeltaNet` 2.6 ms (3.1%), `Norms/Swi` 1.7 ms (2.0%).
* **Long-context decode (8k–16k)**: `FlashAttn` dominates — 93.9 ms (60%) at 8k/`B=1`, 160.5 ms (68%) at 8k/`B=4`, 181.3 ms (75%) at 16k/`B=1`, and **643.6 ms (84%)** at 16k/`B=8`.
* **Prefill (`B=256/512`)**: SB512 GEMM runs at 7.45–8.11 TFLOPS (~53–58% of M3 Max peak).
* **Memory (RSS 15.0–15.8 GB)**: ~14.3 GB weights, 604 MB KV (at 8k), 373 MB DeltaNet state, ~105 MB scratch at `prefillCap=256`.

---

### 2. Top Opportunities

| Rank | Opportunity | Evidence | Expected Impact | Confidence | Effort | Risk / Exactness |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **GQA6 × B-batched MMA Decode Attention + Adaptive Split-K** | `attn_flash_tree_aot` reads KV **6×–48×** redundantly (643.6 ms at 16k/`B=8` vs 3.8 ms DRAM floor) | **3×–15×** on FlashAttn; **+1.8×–2.5×** e2e at 8k–16k | High | Medium | **Lossy (1–2 ULP)** vs scalar; bit-exact variant also possible (smaller gain) |
| 2 | **Fix `sb512_mma_b64_128r` Uncoalesced Epilogue & Load Order** | `EPI==1` writes `O[(b0+n)*rows+r]` with 20–68 KB stride; `load_x` precedes `decode_w` | **+15–35%** prefill GEMM (recovering the +88% microbench win) | High | Low | **Bit-exact (0 ULP)** |
| 3 | **Eliminate 2 Extra CBs + Redundant Syncs in `MODE_HYBRID`** | Hybrid runs 3 CBs/step (`flush_mtp_catchup` + `mtp_draft` + `forward_tree`) vs 1 in `mtp3` | **-1.5 to -4 ms/step** (+3–8% hybrid tok/s) | High | Low | **Bit-exact (0 ULP)** |
| 4 | **Prefix-Tile Fast Path & `half4` Vectorization in Scalar FlashAttn** | `attn_flash_tree_aot` checks `p >= basePos` & scalar `half` loads on every key in 16k loop | **+25–45%** on bit-exact scalar FlashAttn | Medium-High | Low | **Bit-exact (0 ULP)** |
| 5 | **Free Unused Epilogue/Rope/Split Scratch Buffers** | `bGate`/`bUp`/`bOout`/`bDown` (46–92 MB) unused when `useEpilogue=1`; `bufRopeTab` unused by default | **-52 to -98 MB** GPU/RSS memory | High | Low | **Bit-exact (0 ULP)** |
| 6 | **Lazy/Gated Pipeline Init + Dead Kernel Removal** | 81 pipelines compiled at boot; ~50 unused in default config; `gemm_f32_ab_mma` is dead | **-50–60%** cold shader compile; smaller binary/code | High | Low | **Bit-exact (0 ULP)** |
| 7 | **NEON-Vectorized Prefix Snapshot Save/Restore** | `metal_prefix.m` uses scalar loops for FP32↔FP16 and FP16↔INT8 over 150–600 MB | **4×–6×** faster compressed snapshot save/restore | High | Low | **Bit-exact** with existing compressed snapshot |

---

### 3. Detailed Proposals

#### Proposal 1: GQA6 × B-Batched MMA Decode Attention + Adaptive Split-K

* **Code pointers**: `engine_metal.m` — `attn_flash_tree_aot`, `attn_flash_tree_gqa2_split`, `attn_flash_merge_gqa2`, `encode_attn_flash`.
* **Mechanism**:
  1. At 16k context, all 16 full-attention layers hold only `16 * 4 * 16384 * 256 * 4 B = 1.07 GB` of FP16 K+V. At 280 GB/s, reading it once takes **3.8 ms**.
  2. `attn_flash_tree_aot` launches `(24, B, 1)` threadgroups, reading K+V **6×** at `B=1` and **48×** at `B=8` (51.5 GB of traffic → 643.6 ms).
  3. The `gqa2_split` prototype only fuses 2 of the 6 GQA heads and still launches separate TGs per `b` (still 24× redundant KV reads at `B=8`), always dispatches `attn_flash_merge_gqa2` even when `split == 1`, and doubles register/shmem pressure (`sQ0`, `sQ1`, `sQn`, `sSc0`, `sSc1`) — explaining why it regressed hybrid at 8k/`B≈3.5`.
* **Patch sketch**:
  * Launch `MTLSizeMake(ATTN_KVH, split, 1)` = `(4, split, 1)` threadgroups (128 threads = 4 SGs), where `split` is chosen dynamically: `split = clamp(totalSpan / 512, 1, 16)` so `4 * split >= 32` TGs fill the M3 Max cores.
  * Each TG owns **all `M_ATTN_GRP * B` queries** (6 for `B=1`, 24 for `B=4`, 48 for `B=8`) for one KV head `kh`, padded to multiples of 8 rows (`Q_ROWS = ((6*B + 7) & ~7)`).
  * Load `K[32, 256]` once into `threadgroup half sKV[32*256]` (16 KB) using coalesced `uint4` loads (identical to `attn_flash_prefill_mma`), compute `S = sQ @ sKV^T` via `simdgroup_half8x8` MMA, apply tree `ancMask` only on the final tile (`p0 + 32 > basePos`), run online softmax, load `V[32, 256]` into `sKV`, and accumulate `O += sP @ sKV` via MMA.
  * If `split == 1`, apply the output gate and write `Oxt` directly (skipping `bFlashPart` and the merge dispatch completely). If `split > 1`, write partials and run a single merge kernel.
* **Validation**:
  * Metric: `--profile --profile-ctx=8192 --profile-b-max=8` and `--profile-ctx=16384` (target: FlashAttn at 16k/`B=8` from 643.6 ms → <40 ms; 8k/`B=4` from 160.5 ms → <20 ms), plus e2e hybrid tok/s at 8k.
  * Quality gate (lossy 1–2 ULP due to FP16 MMA): verify top-1 token match ≥ 99.5% and max logit diff < 1e-2 against `attn_flash_tree_aot` on holdout prompts at 2k/8k.

#### Proposal 2: Fix `sb512_mma_b64_128r` Uncoalesced Epilogue & Weight Prefetch Order

* **Code pointers**: `engine_metal.m` — `sb512_tile_body` (`EPI == 1` branch), `sb512_mma_b64_128r`, `encode_sb512`.
* **Mechanism**:
  * In `sb512_tile_body`, the `EPI == 1` epilogue computes `uint m = t >> 3; uint n = t & 7u;` and writes `O[(b0 + sc + j*8 + n) * P.rows + (r0 + sr + i*8 + m)] = dst[t]`. Adjacent lanes (`t = 0..7`) vary `n` (batch index), striding by `P.rows * 4` bytes (20 KB–68 KB) per lane — completely uncoalesced global stores! (Notice `sb512_res_rm_b128e` already fixed this with `m = t & 7u; n = t >> 3;`.)
  * Furthermore, `sb512_tile_body` calls `sb512_load_x` **before** `sb512_decode_w`, so DRAM weight fetches are not issued before L2 `sX` loads (unlike `sb512_mma_b64_64r`, which explicitly issues `wPtr` loads first to overlap latency).
  * Finally, `sb512_res_rm_b128` and `sb512_gate_up_swiglu_b128` allocate 32 KB `sBuf[8192]` (1 TG/core) instead of using the 24 KB `EPI == 1` path.
* **Patch sketch**:
  1. In `sb512_tile_body` (`EPI == 1`), change `m = t & 7u; n = t >> 3;` and read `dst[m * 8u + n]` so 8 consecutive lanes write 8 contiguous floats along `r`.
  2. In `sb512_tile_body`, issue the `device const uint4 *` weight load into registers before `sb512_load_x`, then decode to `sW`.
  3. Apply the same coalesced per-SG epilogue to `sb512_gate_up_swiglu_b128` (cutting its shmem from 32 KB to 24 KB).
* **Validation**:
  * Metric: 1024-token prefill tok/s and `--profile` `B=256/512` TFLOPS with `--wide-prefill=15` vs `--wide-prefill=0`.
  * Guard: 0-ULP bit-exact hash match on holdout prompts (identical MMA accumulation order to `sb512_mma_b64_64r`).

#### Proposal 3: Fuse `MODE_HYBRID` Command Buffers & Avoid Redundant MTP Catchup Sync

* **Code pointers**: `engine.c:engine_generate` (lines around `MODE_HYBRID` and `mtp_catchup`), `engine_metal.m:metal_mtp_draft`, `engine_metal.m:flush_mtp_catchup`.
* **Mechanism**:
  * Every `MODE_HYBRID` step currently executes up to **3 separate command buffers with 3 CPU-GPU waits**:
    1. `metal_mtp_draft` calls `flush_mtp_catchup(ctx)` → `warmup_mtp_kv_range` → `[cb commit]; [cb waitUntilCompleted]`.
    2. `metal_mtp_draft` encodes `encode_commit_delta_path` + `encode_mtp_pass` (×3) → `[cb commit]; [cb waitUntilCompleted]`.
    3. `engine_generate` merges PLD + MTP on CPU, then calls `metal_forward_tree` → `[cb commit]; [cb waitUntilCompleted]`.
  * Even when `pldCnt == 0` (no PLD match, common on EN/PT prose), `MODE_HYBRID` still pays the `mtp_draft` → CPU → `forward_tree` round-trip instead of using the fused single-CB `TREE_SOURCE_MTP_LINEAR` path!
* **Patch sketch**:
  1. Inline `encode_warmup_mtp_slice` directly into the start of `metal_mtp_draft`'s command buffer (before `encode_mtp_pass`) instead of calling `warmup_mtp_kv_range` in a separate CB.
  2. In `engine_generate.c` (`MODE_HYBRID`), run `pld_lookup` **first**. If `pldCnt == 0`, dispatch `TREE_SOURCE_MTP_LINEAR` (single CB for catchup + commit + MTP + verify) instead of `mtp_draft` + `forward_tree`.
* **Validation**:
  * Metric: `--mode=hybrid --trace` on holdout prompts; check `commandBuffers` drop from ~3/step to 1–2/step and measure decode tok/s.
  * Guard: 0-ULP bit-exact token hash match vs current `--mode=hybrid`.

#### Proposal 4: Bit-Exact Scalar FlashAttn Fast Path (Hoist Branch + `half4` K-Loads)

* **Code pointers**: `engine_metal.m` — `attn_flash_tree_aot`.
* **Mechanism**:
  * Inside the `p0` tile loop (up to 256 iterations at 16k), both the QK loop and the V loop check `if (P.linearCausal == 0u && p >= P.basePos)` on every single key `j`, even though `p0 + tLen <= P.basePos` for >99% of tiles.
  * In the QK loop, `for (uint d = lane; d < 256u; d += 32u)` issues 8 scalar `half` loads instead of 2 `half4` loads (`uint2`), increasing instruction count and memory-op serialization.
* **Patch sketch**:
  * Hoist `bool isPrefixTile = (P.linearCausal != 0u) || (p0 + tLen <= P.basePos);` outside the `j` loops.
  * In the QK loop, load `half4` (2 iterations per lane instead of 8) and accumulate in the exact same lane order, or use `fma` on the 4 elements. (Check ULP diff; `simd_sum` is order-independent across lanes, and per-lane `d` order can be preserved by reading `half4` at `lane * 8u` and `lane * 8u + 4u` if needed, though changing per-lane `d` stride from 32 to 1 may shift 1 ULP — verify with `--trace` and token hash.)
* **Validation**:
  * Metric: `--profile --profile-ctx=8192 --profile-b-max=8` FlashAttn ms.
  * Guard: token hash match on holdout prompts.

---

### 4. Quick Wins / Simplifications

* **Fix latent bug in `mips_probe_qpack_xt` (`engine_metal.m`)**: `uint k = sb * 512u + g * 8u + j;` should be `sb * 512u + g * 64u + j;` (each group `g` is 64 weights, not 8).
* **Skip unused scratch allocations (`engine_metal.m:alloc_runtime_buffers`)**:
  * Only allocate `bGate`, `bUp`, `bOout`, `bDown` when `!ctx->cfg.useEpilogue` (saves **46 MB** at `prefillCap=256`, **92 MB** at `512`).
  * Only allocate `bufRopeTab` when `ctx->cfg.useRopeTable != 0` (saves **4 MB** at 16k + startup `cosf`/`sinf` loop).
  * Only allocate `bFlashPart` when `ctx->cfg.flashGqa2 != 0` (saves **1.6 MB**).
* **Remove dead code**:
  * `gemm_f32_ab_mma` / `P->pSmallAbMma` (`engine_metal.m`): compiled and initialized at boot, never dispatched.
  * `ngram_lookup()` (`engine.c`): superseded by `pld_lookup()`, never called.
  * `tiles256` (`engine_metal.m:encode_sb512`): computed, never used.
  * `MTP_DRAFT_PROBE`, `MTP_DRAFT_TREE6`, `MTP_DRAFT_TREE8` (`engine.h`): unused macros.
* **Deduplicate `attn_flash_tree` / `attn_flash_tree_aot` and `attn_flash_mtp2` / `attn_flash_mtp2_aot`**: ~200 lines of duplicated MSL differing by one `* scale`; replace with a Metal `function_constant(0)` `bool USE_AOT`.
* **Gate pipeline creation in `init_pipelines`**: Skip compiling QPack/FP16 embedding, QPack lm_head, non-WY DeltaNet, non-epilogue, and `wide-prefill` pipelines when disabled by config/compile-time macros (~50 fewer pipelines at cold boot).
* **NEON-vectorize `metal_prefix_save` / `metal_prefix_restore`**: Replace scalar FP32↔FP16 and FP16↔INT8 loops with `vcvt_f16_f32` / `vcvt_f32_f16` (4×–6× faster snapshot save/restore).

---

### 5. Experiments

1. **Validate `sb512_mma_b64_128r` epilogue fix (0-ULP)**: Patch `m = t & 7u; n = t >> 3;` in `sb512_tile_body` and run 1024-token prefill with `--wide-prefill=1` and `--wide-prefill=15`, comparing tok/s and holdout token hashes against `--wide-prefill=0`.
2. **Isolate `MODE_HYBRID` CB/sync overhead**: Run `--mode=hybrid --trace` vs `--mode=mtp3 --trace` on holdout prompts; compare `commandBuffers`, `waitMs - gpuMs`, and `mtpMs` to quantify the exact ms saved by fusing `flush_mtp_catchup` and taking `TREE_SOURCE_MTP_LINEAR` when `pldCnt == 0`.
3. **Prototype GQA6 × B-batched MMA Decode Attention**: Benchmark `--profile --profile-ctx=8192 --profile-b-max=8` and `--profile-ctx=16384` against `attn_flash_tree_aot`, and run holdout top-1 agreement + e2e 8k hybrid decode tok/s.
4. **Measure cold-boot shader savings**: Time `metal_context_init` with `--shader-cache=0` before and after gating unused pipelines in `init_pipelines`.

---

### 6. Risks / Unknowns

* **M3 Max GPU core count & register spill behavior**: `MEASUREMENTS.md` does not specify whether the M3 Max is the 30-core or 40-core bin. For Proposal 1 (GQA6 × B-batched MMA), `B=8` has 48 query rows (6 tiles of 8), which may require tiling over `Q` (e.g., 24 rows per TG, 2 TGs per KV head) to avoid register spills in `simdgroup_float8x8 oAcc`.
* **1–2 ULP sensitivity in long-context attention**: Switching decode attention from scalar FP32 accumulation to `simdgroup_half8x8` MMA (Proposal 1) will not be 0-ULP bit-exact with `attn_flash_tree_aot`, so it must pass the project's top-1/quality gate or be exposed as an opt-in/default-after-gate path.
* **Cold page-in (11–21 s)**: Driven by reading 15 GB from SSD into unified memory (`F_RDADVISE` + `mmap`); software changes beyond `F_RDADVISE` cannot beat SSD sequential read bandwidth.
