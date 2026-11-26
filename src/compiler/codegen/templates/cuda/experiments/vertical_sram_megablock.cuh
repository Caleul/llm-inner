/* Experiment 2 (Subagent 2): Vertical SRAM Megablock + PWL Activation CUDA kernels & hooks. */
#ifndef LLM_INNER_CUDA_EXP_MEGABLOCK_CUH
#define LLM_INNER_CUDA_EXP_MEGABLOCK_CUH

#include <mma.h>

#ifndef ENABLE_VERTICAL_SRAM_MEGABLOCK
#define ENABLE_VERTICAL_SRAM_MEGABLOCK 0
#endif

#ifndef MEGABLOCK_DEPTH
#define MEGABLOCK_DEPTH 2
#endif

#ifndef MEGABLOCK_SRAM_KB
#define MEGABLOCK_SRAM_KB 96
#endif

#ifndef MEGABLOCK_USE_TC
#define MEGABLOCK_USE_TC 1
#endif

#ifndef PWL_ACT_MODE
#define PWL_ACT_MODE 1
#endif

typedef struct {
    uint32_t basePos;
    uint64_t savedGlobalBytes;
    uint64_t fusedMlpCalls;
    uint64_t fallbackCount;
} CudaMegablockState;

static inline void cuda_exp_megablock_set_pos(CudaEngineContext *ctx, uint32_t basePos) {
    if (ctx != NULL && ctx->expMegablockState != NULL) {
        ((CudaMegablockState *)ctx->expMegablockState)->basePos = basePos;
    }
}

#if ENABLE_VERTICAL_SRAM_MEGABLOCK

/* Branch-direct piecewise-linear SiLU approximations (zero expf when PWL_ACT_MODE > 0).
 * Coefficients match src/compiler/passes/vertical-sram-megablock.planner.ts bit-for-bit. */
__device__ __forceinline__ float cuda_pwl_act(float x) {
#if PWL_ACT_MODE == 0
    return cuda_silu(x);
#elif PWL_ACT_MODE == 1
    if (x <= -5.5f) return 0.0f;
    if (x <= -1.1f) return fmaf(-0.082321f, x, -0.452767f);
    if (x <= 0.6f)  return fmaf(0.399475f, x, 0.077209f);
    if (x <= 3.75f) return fmaf(1.089875f, x, -0.337031f);
    return x;
#elif PWL_ACT_MODE == 2
    if (x <= -5.5f) return 0.0f;
    if (x <= -2.1f) return fmaf(-0.067383f, x, -0.370608f);
    if (x <= -0.9f) return fmaf(-0.059202f, x, -0.353427f);
    if (x <= 0.25f) return fmaf(0.348426f, x, 0.013438f);
    if (x <= 1.5f)  return fmaf(0.900654f, x, -0.124619f);
    if (x <= 4.5f)  return fmaf(1.091213f, x, -0.410457f);
    return x;
#elif PWL_ACT_MODE == 3
    if (x <= -3.0f) return 0.0f;
    if (x >= 3.0f)  return x;
    return x * (x + 3.0f) * (1.0f / 6.0f);
#else
    return (x > 0.0f) ? x : 0.0f;
#endif
}

static inline size_t cuda_megablock_mlp_smem_bytes(uint32_t B) {
    size_t offAct = ((size_t)B * (size_t)HIDDEN + 7u) & ~(size_t)7u;
    size_t offWmma = (offAct + (size_t)B * 512u + 7u) & ~(size_t)7u;
    return (offWmma + 2048u) * sizeof(__half);
}

/* Fused SRAM-resident MLP Megablock kernel:
 *   RMSNorm(resIn, postNorm) -> sH[B * HIDDEN] (shared mem, zero HBM dXnXT round-trip)
 *   -> Fused Gate/Up + cuda_pwl_act -> sAct[B * 512] (shared mem, zero HBM dActXT round-trip)
 *   -> Partial W_down SB512 slice -> atomicAdd into outH (pre-initialized with resIn).
 * Grid: (nDownSB, 1, 1), Block: 128 threads (4 warps). */
__global__ void cuda_sram_megablock_mlp_pwl_kernel(
    const float *__restrict__ resIn,
    const float *__restrict__ postNorm,
    const uint4 *__restrict__ SBGate,
    const __half *__restrict__ CBGate,
    const uint4 *__restrict__ SBUp,
    const __half *__restrict__ CBUp,
    const uint4 *__restrict__ SBDown,
    const __half *__restrict__ CBDown,
    float *__restrict__ outH,
    uint32_t nInSB,
    uint32_t nDownSB,
    uint32_t B
) {
    extern __shared__ __half sMem[];
    __half *sH = sMem;
    size_t offAct = ((size_t)B * (size_t)HIDDEN + 7u) & ~(size_t)7u;
    __half *sAct = sMem + offAct;
    size_t offWmma = (offAct + (size_t)B * 512u + 7u) & ~(size_t)7u;
    __half *sWmma = sMem + offWmma;

    __shared__ __half sCBG[16];
    __shared__ __half sCBU[16];
    __shared__ __half sCBD[16];
    __shared__ float sWarp[4];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t sbIdx = blockIdx.x;
    if (sbIdx >= nDownSB) return;

    if (tid < 16u) {
        sCBG[tid] = CBGate[tid];
        sCBU[tid] = CBUp[tid];
        sCBD[tid] = CBDown[tid];
    }
    __syncthreads();

    /* Phase 1: SRAM-resident RMSNorm -> sH[B * HIDDEN] FP16. */
    for (uint32_t b = 0u; b < B; b++) {
        const float *rb = resIn + (size_t)b * HIDDEN;
        float ss = 0.0f;
        for (uint32_t k = tid; k < HIDDEN; k += blockDim.x) {
            float v = rb[k];
            ss = fmaf(v, v, ss);
        }
        ss = cuda_warp_sum(ss);
        if (lane == 0u) sWarp[warp] = ss;
        __syncthreads();
        if (warp == 0u) {
            float tot = (lane < 4u) ? sWarp[lane] : 0.0f;
            tot = cuda_warp_sum(tot);
            if (lane == 0u) sWarp[0] = rsqrtf(tot / (float)HIDDEN + RMS_EPS);
        }
        __syncthreads();
        float inv = sWarp[0];
        __half *shb = sH + (size_t)b * HIDDEN;
        for (uint32_t k = tid; k < HIDDEN; k += blockDim.x) {
            shb[k] = __float2half(rb[k] * inv * postNorm[k]);
        }
        __syncthreads();
    }

    /* Phase 2: Fused Gate/Up + PWL Activation reading sH from SRAM -> sAct[B * 512] FP16. */
    uint32_t rowBase = sbIdx * 512u;
#if MEGABLOCK_USE_TC && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if (B >= 8u) {
        using namespace nvcuda;
        __half *sWarpBuf = sWmma + (size_t)warp * 512u;
        __half *sA = sWarpBuf;
        __half *sB = sWarpBuf + 256u;
        uint32_t mLane = lane >> 1;
        uint32_t hiLane = lane & 1u;

        for (uint32_t m0 = warp * 16u; m0 < 512u; m0 += 64u) {
            for (uint32_t b0 = 0u; b0 < B; b0 += 16u) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> accG;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> accU;
                wmma::fill_fragment(accG, 0.0f);
                wmma::fill_fragment(accU, 0.0f);

                for (uint32_t sbK = 0u; sbK < nInSB; sbK++) {
                    for (uint32_t sub = 0u; sub < 32u; sub++) {
                        uint32_t kBase = sbK * 512u + sub * 16u;
                        uint32_t grp = sub >> 2;
                        /* Load 16x16 col-major activation tile B from SRAM sH. */
                        #pragma unroll
                        for (uint32_t j = 0u; j < 8u; j++) {
                            uint32_t idx = lane + j * 32u;
                            uint32_t n = idx >> 4;
                            uint32_t k = idx & 15u;
                            uint32_t bIdx = b0 + n;
                            sB[idx] = (bIdx < B && (kBase + k) < HIDDEN)
                                ? sH[(size_t)bIdx * HIDDEN + kBase + k]
                                : __float2half(0.0f);
                        }
                        uint32_t row = rowBase + m0 + mLane;
                        /* Dequantize 16x16 Gate weight tile A. */
                        if (row < INTER) {
                            const uint4 *pG = SBGate + ((size_t)row * (size_t)nInSB + sbK) * 17u;
                            float scG = __half2float(((const __half *)pG)[grp]);
                            uint2 pkG = ((const uint2 *)(pG + 1u))[sub];
                            uint32_t word = hiLane ? pkG.y : pkG.x;
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; i++) {
                                float w = __half2float(sCBG[(word >> (i * 4u)) & 15u]) * scG;
                                sA[mLane * 16u + hiLane * 8u + i] = __float2half(w);
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; i++) {
                                sA[mLane * 16u + hiLane * 8u + i] = __float2half(0.0f);
                            }
                        }
                        __syncwarp();
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fragA;
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fragB;
                        wmma::load_matrix_sync(fragA, sA, 16);
                        wmma::load_matrix_sync(fragB, sB, 16);
                        wmma::mma_sync(accG, fragA, fragB, accG);

                        /* Dequantize 16x16 Up weight tile A, reusing fragB in registers. */
                        if (row < INTER) {
                            const uint4 *pU = SBUp + ((size_t)row * (size_t)nInSB + sbK) * 17u;
                            float scU = __half2float(((const __half *)pU)[grp]);
                            uint2 pkU = ((const uint2 *)(pU + 1u))[sub];
                            uint32_t word = hiLane ? pkU.y : pkU.x;
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; i++) {
                                float w = __half2float(sCBU[(word >> (i * 4u)) & 15u]) * scU;
                                sA[mLane * 16u + hiLane * 8u + i] = __float2half(w);
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t i = 0u; i < 8u; i++) {
                                sA[mLane * 16u + hiLane * 8u + i] = __float2half(0.0f);
                            }
                        }
                        __syncwarp();
                        wmma::load_matrix_sync(fragA, sA, 16);
                        wmma::mma_sync(accU, fragA, fragB, accU);
                    }
                }

                float *sC = (float *)sWarpBuf;
                wmma::store_matrix_sync(sC, accG, 16, wmma::mem_row_major);
                __syncwarp();
                float gReg[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; j++) {
                    gReg[j] = sC[lane + j * 32u];
                }
                __syncwarp();
                wmma::store_matrix_sync(sC, accU, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; j++) {
                    uint32_t idx = lane + j * 32u;
                    uint32_t m = idx >> 4;
                    uint32_t n = idx & 15u;
                    uint32_t bIdx = b0 + n;
                    if (bIdx < B && (rowBase + m0 + m) < INTER) {
                        float act = cuda_pwl_act(gReg[j]) * sC[idx];
                        sAct[(size_t)bIdx * 512u + (m0 + m)] = __float2half(act);
                    }
                }
                __syncwarp();
            }
        }
    } else
#endif
    {
        uint32_t grp = lane >> 2;
        for (uint32_t localR = warp; localR < 512u; localR += 4u) {
            uint32_t row = rowBase + localR;
            if (row >= INTER) continue;
            const uint4 *rowG = SBGate + (size_t)row * (size_t)nInSB * 17u;
            const uint4 *rowU = SBUp + (size_t)row * (size_t)nInSB * 17u;
            for (uint32_t b0 = 0u; b0 < B; b0 += 8u) {
                uint32_t bCnt = (B - b0 < 8u) ? (B - b0) : 8u;
                float accG[8];
                float accU[8];
                #pragma unroll
                for (uint32_t bi = 0u; bi < 8u; bi++) {
                    accG[bi] = 0.0f;
                    accU[bi] = 0.0f;
                }
                for (uint32_t sb = 0u; sb < nInSB; sb++) {
                    const uint4 *pG = rowG + sb * 17u;
                    const uint4 *pU = rowU + sb * 17u;
                    float scG = __half2float(((const __half *)pG)[grp]);
                    float scU = __half2float(((const __half *)pU)[grp]);
                    uint2 pkG = ((const uint2 *)(pG + 1u))[lane];
                    uint2 pkU = ((const uint2 *)(pU + 1u))[lane];
                    uint32_t baseK = sb * 512u + lane * 16u;
                    float wG[16];
                    float wU[16];
                    #pragma unroll
                    for (uint32_t i = 0u; i < 8u; i++) {
                        wG[i]      = __half2float(sCBG[(pkG.x >> (i * 4u)) & 15u]);
                        wG[8u + i] = __half2float(sCBG[(pkG.y >> (i * 4u)) & 15u]);
                        wU[i]      = __half2float(sCBU[(pkU.x >> (i * 4u)) & 15u]);
                        wU[8u + i] = __half2float(sCBU[(pkU.y >> (i * 4u)) & 15u]);
                    }
                    for (uint32_t bi = 0u; bi < bCnt; bi++) {
                        const __half *shb = sH + (size_t)(b0 + bi) * HIDDEN + baseK;
                        float hG = 0.0f, hU = 0.0f;
                        #pragma unroll
                        for (uint32_t i = 0u; i < 16u; i++) {
                            float x = __half2float(shb[i]);
                            hG = fmaf(wG[i], x, hG);
                            hU = fmaf(wU[i], x, hU);
                        }
                        accG[bi] = fmaf(hG, scG, accG[bi]);
                        accU[bi] = fmaf(hU, scU, accU[bi]);
                    }
                }
                for (uint32_t bi = 0u; bi < bCnt; bi++) {
                    float gSum = cuda_warp_sum(accG[bi]);
                    float uSum = cuda_warp_sum(accU[bi]);
                    if (lane == 0u) {
                        sAct[(size_t)(b0 + bi) * 512u + localR] =
                            __float2half(cuda_pwl_act(gSum) * uSum);
                    }
                }
            }
        }
    }
    __syncthreads();

    /* Phase 3: SRAM-resident W_down slice [sbIdx*512 .. +512) -> atomic residual update into outH. */
    uint32_t grpD = lane >> 2;
    for (uint32_t h = warp; h < HIDDEN; h += 4u) {
        const uint4 *pD = SBDown + ((size_t)h * (size_t)nDownSB + (size_t)sbIdx) * 17u;
        float scD = __half2float(((const __half *)pD)[grpD]);
        uint2 pkD = ((const uint2 *)(pD + 1u))[lane];
        float wD[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            wD[i]      = __half2float(sCBD[(pkD.x >> (i * 4u)) & 15u]);
            wD[8u + i] = __half2float(sCBD[(pkD.y >> (i * 4u)) & 15u]);
        }
        for (uint32_t b = 0u; b < B; b++) {
            const __half *ab = sAct + (size_t)b * 512u + lane * 16u;
            float hSum = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; i++) {
                hSum = fmaf(wD[i], __half2float(ab[i]), hSum);
            }
            float partial = cuda_warp_sum(hSum * scD);
            if (lane == 0u) {
                atomicAdd(&outH[(size_t)b * HIDDEN + h], partial);
            }
        }
    }
}

/* Dispatch a vertical SRAM megablock across consecutive homogeneous layers [startLayer .. endLayer].
 * Returns number of layers consumed, or 0 for safe fallback when SRAM budget or state precludes fusion. */
static inline int cuda_exp_dispatch_vertical_megablock(
    CudaEngineContext *ctx,
    int startLayer,
    uint32_t B,
    uint32_t stride
) {
    if (ctx == NULL || startLayer < 0 || startLayer >= NUM_LAYERS || B == 0u) {
        return 0;
    }
    CudaMegablockState *st = (CudaMegablockState *)ctx->expMegablockState;
    size_t smemBytes = cuda_megablock_mlp_smem_bytes(B);
    size_t budgetBytes = (size_t)MEGABLOCK_SRAM_KB * 1024u;
    if (smemBytes > budgetBytes) {
        if (st != NULL) st->fallbackCount++;
        return 0;
    }

    static size_t sConfiguredSmem = 48u * 1024u;
    if (smemBytes > sConfiguredSmem) {
        cudaError_t attrErr = cudaFuncSetAttribute(
            cuda_sram_megablock_mlp_pwl_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)smemBytes);
        if (attrErr != cudaSuccess) {
            (void)cudaGetLastError();
            if (st != NULL) st->fallbackCount++;
            return 0;
        }
        sConfiguredSmem = smemBytes;
    }

    uint32_t blockKind = ctx->layers[startLayer].kind;
    if (blockKind == 1u && st == NULL) {
        return 0;
    }
    int endLayer = startLayer;
    while (endLayer + 1 < NUM_LAYERS
           && (endLayer - startLayer + 1) < MEGABLOCK_DEPTH
           && ctx->layers[endLayer + 1].kind == blockKind) {
        endLayer++;
    }

    for (int l = startLayer; l <= endLayer; l++) {
        const CudaLayerPack *L = &ctx->layers[l];
        cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, L->inNorm, ctx->dXnXT, HIDDEN, B, stride);
        ctx->dispatchCount++;

        if (L->kind == 0u) {
#if HAS_DELTANET
            int di = ctx->deltaIdOf[l];
            cuda_sb512_gemm_exact<<<dim3((DELTA_QKV + 3u) / 4u, B), 128>>>(
                L->wQkv.dSB, L->wQkv.dCB16, ctx->dXnXT,
                ctx->dQkv, DELTA_QKV, L->wQkv.nSB, B, stride);
            cuda_sb512_gemm_exact<<<dim3((DELTA_VS + 3u) / 4u, B), 128>>>(
                L->wZ.dSB, L->wZ.dCB16, ctx->dXnXT,
                ctx->dZ, DELTA_VS, L->wZ.nSB, B, stride);
            cuda_deltanet_ab_fused<<<dim3(DELTA_VH, B), 32>>>(
                L->wA, L->wB, ctx->dXnXT, ctx->dA, ctx->dB, B, stride);
            cuda_deltanet_conv1d<<<(DELTA_QKV + 255u) / 256u, 256>>>(
                ctx->dQkv, L->convW, ctx->dDeltaC[di], ctx->dMixed, B);
            cuda_deltanet_qk_l2norm<<<dim3(DELTA_KH, B), 32>>>(
                ctx->dMixed, ctx->dQn, ctx->dKn, B);
            cuda_deltanet_chunkwise_wy<<<DELTA_VH, DELTA_HD>>>(
                ctx->dQn, ctx->dKn, ctx->dMixed, ctx->dZ, ctx->dA, ctx->dB,
                L->aotExpALog, L->dtBias, L->headNorm, ctx->dDeltaM[di], ctx->dMixXT, B, stride);
            ctx->dispatchCount += 6;
#endif
        } else {
            int ai = ctx->attnIdOf[l];
            uint32_t basePos = st->basePos;
            cuda_sb512_gemm_exact<<<dim3((ATTN_QPACK + 3u) / 4u, B), 128>>>(
                L->wQ.dSB, L->wQ.dCB16, ctx->dXnXT,
                ctx->dQkv, ATTN_QPACK, L->wQ.nSB, B, stride);
            cuda_sb512_gemm_exact<<<dim3((ATTN_KVS + 3u) / 4u, B), 128>>>(
                L->wK.dSB, L->wK.dCB16, ctx->dXnXT,
                ctx->dKraw, ATTN_KVS, L->wK.nSB, B, stride);
            cuda_sb512_gemm_exact<<<dim3((ATTN_KVS + 3u) / 4u, B), 128>>>(
                L->wV.dSB, L->wV.dCB16, ctx->dXnXT,
                ctx->dVraw, ATTN_KVS, L->wV.nSB, B, stride);
            cuda_attn_prep_kv<<<dim3(ATTN_KVH, B), ATTN_HD>>>(
                ctx->dKraw, ctx->dVraw, L->kNorm, ctx->dInvFreq,
                ctx->dKCache[ai], ctx->dVCache[ai], basePos, ctx->maxCtx, B);
            cuda_attn_flash_decode<<<dim3(ATTN_QH, B), ATTN_HD>>>(
                ctx->dQkv, L->aotQNorm, ctx->dInvFreq,
                ctx->dKCache[ai], ctx->dVCache[ai], ctx->dMixXT,
                basePos, ctx->maxCtx, B, stride);
            ctx->dispatchCount += 5;
        }

        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            L->wO.dSB, L->wO.dCB16, ctx->dMixXT, ctx->dH, ctx->dR,
            HIDDEN, L->wO.nSB, B, stride);
        CUDA_CHECK(cudaMemcpyAsync(
            ctx->dH, ctx->dR, (size_t)B * (size_t)HIDDEN * sizeof(float),
            cudaMemcpyDeviceToDevice));
        cuda_sram_megablock_mlp_pwl_kernel<<<L->wDown.nSB, 128, smemBytes>>>(
            ctx->dR, L->postNorm,
            L->wGate.dSB, L->wGate.dCB16,
            L->wUp.dSB, L->wUp.dCB16,
            L->wDown.dSB, L->wDown.dCB16,
            ctx->dH, L->wGate.nSB, L->wDown.nSB, B);
        ctx->dispatchCount += 2;

        if (st != NULL) {
            st->fusedMlpCalls++;
            st->savedGlobalBytes += (uint64_t)B * (uint64_t)(HIDDEN + INTER) * 4u;
        }
    }
    return endLayer - startLayer + 1;
}

#else

static inline int cuda_exp_dispatch_vertical_megablock(
    CudaEngineContext *ctx,
    int startLayer,
    uint32_t B,
    uint32_t stride
) {
    (void)ctx;
    (void)startLayer;
    (void)B;
    (void)stride;
    return 0;
}

#endif /* ENABLE_VERTICAL_SRAM_MEGABLOCK */
#endif /* LLM_INNER_CUDA_EXP_MEGABLOCK_CUH */
