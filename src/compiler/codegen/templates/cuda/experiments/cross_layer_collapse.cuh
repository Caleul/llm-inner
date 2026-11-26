/* Experiment 1 (Subagent 1): Cross-Layer Algebraic Collapse CUDA kernels & runtime hooks. */
#ifndef LLM_INNER_CUDA_EXP_COLLAPSE_CUH
#define LLM_INNER_CUDA_EXP_COLLAPSE_CUH

#ifndef ENABLE_CROSS_LAYER_COLLAPSE
#define ENABLE_CROSS_LAYER_COLLAPSE 0
#endif
#ifndef COLLAPSE_NUM_PAIRS
#define COLLAPSE_NUM_PAIRS 0
#endif
#ifndef COLLAPSE_STRATEGY_ID
#define COLLAPSE_STRATEGY_ID 0
#endif
#ifndef COLLAPSE_PAIR_MASK_LO
#define COLLAPSE_PAIR_MASK_LO 0u
#endif
#ifndef COLLAPSE_PAIR_MASK_HI
#define COLLAPSE_PAIR_MASK_HI 0u
#endif

#if ENABLE_CROSS_LAYER_COLLAPSE

#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CLW1_MAGIC 0x31574C43u /* "CLW1" */
#define CLW1_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t hidden;
    uint32_t numPairs;
} CudaCollapseFileHeader;

typedef struct {
    uint32_t firstLayer;
    uint32_t secondLayer;
    uint32_t rank;       /* 0 = dense HxH; >0 = factored U(Hxr) * Vt(rxH) */
    uint32_t strategyId; /* 0 = ridge_ls, 1 = affine_taylor, 2 = identity_residual */
    float relError;
    float cosSim;
} CudaCollapsePairHeader;

typedef struct {
    int firstLayer;
    int secondLayer;
    uint32_t rank;
    uint32_t strategyId;
    float relError;
    float cosSim;
    __half *dW;    /* [HIDDEN, HIDDEN] row-major when rank == 0 */
    __half *dVt;   /* [rank, HIDDEN] row-major when rank > 0 */
    __half *dU;    /* [HIDDEN, rank] row-major when rank > 0 */
    float *dBias;  /* [HIDDEN] optional bias (may be NULL) */
} CudaCollapsePairEntry;

typedef struct {
    uint32_t numPairs;
    uint32_t maxRank;
    int pairIndexOf[NUM_LAYERS];
    CudaCollapsePairEntry pairs[NUM_LAYERS];
    __half *dLowRankMid; /* [maxRank, MAX_PREFILL_B] scratch for U * (Vt * x) */
} CudaCollapseState;

static inline int cuda_exp_layer_is_collapsed(int layerIdx) {
    if (layerIdx < 0 || layerIdx >= 64) return 0;
    if (layerIdx < 32) {
        return (int)(((uint32_t)(COLLAPSE_PAIR_MASK_LO) >> (uint32_t)layerIdx) & 1u);
    }
    return (int)(((uint32_t)(COLLAPSE_PAIR_MASK_HI) >> (uint32_t)(layerIdx - 32)) & 1u);
}

/* Single-launch fused RMSNorm + Dense FP16 GEMV + bias + residual for decode B < 8.
 * Dynamic SMEM: HIDDEN * sizeof(__half). Grid: ((HIDDEN + 7) / 8, B), Block: 256 (8 warps). */
__global__ void cuda_collapsed_block_gemv(
    const float *__restrict__ hIn,
    const float *__restrict__ inNorm,
    const __half *__restrict__ wEff,
    const float *__restrict__ bEff,
    float *__restrict__ hOut,
    uint32_t B
) {
    extern __shared__ __half sNormX[];
    __shared__ float sWarp[8];

    uint32_t b = blockIdx.y;
    if (b >= B) return;

    const float *xb = hIn + (size_t)b * HIDDEN;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        float v = xb[i];
        ss += v * v;
    }
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    ss = cuda_warp_sum(ss);
    if (lane == 0u) sWarp[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < 8u) ? sWarp[lane] : 0.0f;
        tot = cuda_warp_sum(tot);
        if (lane == 0u) sWarp[0] = rsqrtf(tot / (float)HIDDEN + RMS_EPS);
    }
    __syncthreads();
    float invRms = sWarp[0];
    for (uint32_t i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        sNormX[i] = __float2half(xb[i] * invRms * inNorm[i]);
    }
    __syncthreads();

    uint32_t r = blockIdx.x * 8u + warp;
    if (r >= HIDDEN) return;
    const __half *wRow = wEff + (size_t)r * HIDDEN;
    float acc = 0.0f;
    uint32_t h2Count = HIDDEN >> 1;
    if ((HIDDEN & 1u) == 0u) {
        const __half2 *w2 = reinterpret_cast<const __half2 *>(wRow);
        const __half2 *x2 = reinterpret_cast<const __half2 *>(sNormX);
        for (uint32_t k = lane; k < h2Count; k += 32u) {
            float2 wf = __half22float2(w2[k]);
            float2 xf = __half22float2(x2[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    } else {
        for (uint32_t k = lane; k < HIDDEN; k += 32u) {
            acc = fmaf(__half2float(wRow[k]), __half2float(sNormX[k]), acc);
        }
    }
    acc = cuda_warp_sum(acc);
    if (lane == 0u) {
        float bias = (bEff != NULL) ? bEff[r] : 0.0f;
        hOut[(size_t)b * HIDDEN + r] = xb[r] + acc + bias;
    }
}

/* Warp-specialized FP16 GEMV from pre-normalized XT[K, stride] for low-rank U/Vt or large H. */
__global__ void cuda_collapsed_gemv_from_xt(
    const __half *__restrict__ W,
    const __half *__restrict__ XT,
    const float *__restrict__ resIn,
    const float *__restrict__ bias,
    float *__restrict__ outF32,
    __half *__restrict__ outXT,
    uint32_t M,
    uint32_t K,
    uint32_t B,
    uint32_t inStride,
    uint32_t outStride
) {
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (r >= M || b >= B) return;
    const __half *wRow = W + (size_t)r * K;
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        acc = fmaf(__half2float(wRow[k]), __half2float(XT[(size_t)k * inStride + b]), acc);
    }
    acc = cuda_warp_sum(acc);
    if (lane == 0u) {
        if (bias != NULL) acc += bias[r];
        if (resIn != NULL) acc += resIn[(size_t)b * M + r];
        if (outF32 != NULL) outF32[(size_t)b * M + r] = acc;
        if (outXT != NULL) outXT[(size_t)r * outStride + b] = __float2half(acc);
    }
}

/* Tensor Core WMMA (m16n16k16 FP16->FP32 accumulate) collapsed block kernel for B >= 8.
 * Supports both dense (M=HIDDEN, K=HIDDEN) and low-rank factored (Vt / U) stages.
 * Grid: ((M + 63) / 64, (B + 15) / 16), Block: 128 (4 warps, each owns a 16x16 output tile). */
__global__ void cuda_collapsed_block_wmma(
    const __half *__restrict__ W,
    const __half *__restrict__ XT,
    const float *__restrict__ resIn,
    const float *__restrict__ bias,
    float *__restrict__ outF32,
    __half *__restrict__ outXT,
    uint32_t M,
    uint32_t K,
    uint32_t B,
    uint32_t inStride,
    uint32_t outStride
) {
    __shared__ __align__(16) __half sA[4][256];
    __shared__ __align__(16) __half sB[256];
    __shared__ __align__(16) float sC[4][256];

    uint32_t warpId = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m0 = (blockIdx.x * 4u + warpId) * 16u;
    uint32_t n0 = blockIdx.y * 16u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> bFrag;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> cFrag;
    nvcuda::wmma::fill_fragment(cFrag, 0.0f);
#else
    for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        sC[warpId][idx] = 0.0f;
    }
#endif

    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        for (uint32_t idx = threadIdx.x; idx < 256u; idx += blockDim.x) {
            uint32_t kr = idx >> 4;
            uint32_t nc = idx & 15u;
            uint32_t gk = k0 + kr;
            uint32_t gn = n0 + nc;
            sB[idx] = (gk < K && gn < B) ? XT[(size_t)gk * inStride + gn] : __float2half(0.0f);
        }
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            uint32_t mr = idx >> 4;
            uint32_t kc = idx & 15u;
            uint32_t gm = m0 + mr;
            uint32_t gk = k0 + kc;
            sA[warpId][idx] = (gm < M && gk < K) ? W[(size_t)gm * K + gk] : __float2half(0.0f);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        nvcuda::wmma::load_matrix_sync(aFrag, sA[warpId], 16);
        nvcuda::wmma::load_matrix_sync(bFrag, sB, 16);
        nvcuda::wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
#else
        for (uint32_t idx = lane; idx < 256u; idx += 32u) {
            uint32_t mr = idx >> 4;
            uint32_t nc = idx & 15u;
            float acc = sC[warpId][idx];
            for (uint32_t kk = 0u; kk < 16u; kk++) {
                acc = fmaf(__half2float(sA[warpId][mr * 16u + kk]),
                           __half2float(sB[kk * 16u + nc]), acc);
            }
            sC[warpId][idx] = acc;
        }
#endif
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    nvcuda::wmma::store_matrix_sync(sC[warpId], cFrag, 16, nvcuda::wmma::mem_row_major);
    __syncwarp();
#endif

    for (uint32_t idx = lane; idx < 256u; idx += 32u) {
        uint32_t mr = idx >> 4;
        uint32_t nc = idx & 15u;
        uint32_t gm = m0 + mr;
        uint32_t gn = n0 + nc;
        if (gm < M && gn < B) {
            float v = sC[warpId][idx];
            if (bias != NULL) v += bias[gm];
            if (resIn != NULL) v += resIn[(size_t)gn * M + gm];
            if (outF32 != NULL) outF32[(size_t)gn * M + gm] = v;
            if (outXT != NULL) outXT[(size_t)gm * outStride + gn] = __float2half(v);
        }
    }
}

/* Optional bias-only kernel for identity_residual strategy (COLLAPSE_STRATEGY_ID == 2). */
__global__ void cuda_collapsed_identity_bias(
    float *__restrict__ hBuf,
    const float *__restrict__ bEff,
    uint32_t B
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (b < B && i < HIDDEN) {
        hBuf[(size_t)b * HIDDEN + i] += bEff[i];
    }
}

static inline void cuda_exp_collapse_free(CudaEngineContext *ctx) {
    if (!ctx || !ctx->expCollapseState) return;
    CudaCollapseState *st = (CudaCollapseState *)ctx->expCollapseState;
    for (uint32_t i = 0u; i < st->numPairs; i++) {
        if (st->pairs[i].dW) cudaFree(st->pairs[i].dW);
        if (st->pairs[i].dVt) cudaFree(st->pairs[i].dVt);
        if (st->pairs[i].dU) cudaFree(st->pairs[i].dU);
        if (st->pairs[i].dBias) cudaFree(st->pairs[i].dBias);
    }
    if (st->dLowRankMid) cudaFree(st->dLowRankMid);
    free(st);
    ctx->expCollapseState = NULL;
}

static inline int cuda_exp_collapse_load(CudaEngineContext *ctx, const char *path) {
    if (!ctx || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    CudaCollapseFileHeader fh;
    if (fread(&fh, sizeof(fh), 1, fp) != 1 || fh.magic != CLW1_MAGIC ||
        fh.version != CLW1_VERSION || fh.hidden != HIDDEN || fh.numPairs > NUM_LAYERS) {
        fclose(fp);
        return -1;
    }
    cuda_exp_collapse_free(ctx);
    CudaCollapseState *st = (CudaCollapseState *)calloc(1, sizeof(CudaCollapseState));
    if (!st) {
        fclose(fp);
        return -1;
    }
    for (int l = 0; l < NUM_LAYERS; l++) st->pairIndexOf[l] = -1;
    st->numPairs = fh.numPairs;

    for (uint32_t i = 0u; i < fh.numPairs; i++) {
        CudaCollapsePairHeader ph;
        if (fread(&ph, sizeof(ph), 1, fp) != 1 || ph.firstLayer >= NUM_LAYERS) {
            ctx->expCollapseState = st;
            cuda_exp_collapse_free(ctx);
            fclose(fp);
            return -1;
        }
        CudaCollapsePairEntry *e = &st->pairs[i];
        e->firstLayer = (int)ph.firstLayer;
        e->secondLayer = (int)ph.secondLayer;
        e->rank = ph.rank;
        e->strategyId = ph.strategyId;
        e->relError = ph.relError;
        e->cosSim = ph.cosSim;
        if (ph.rank > st->maxRank) st->maxRank = ph.rank;

        if (ph.strategyId != 2u) {
            if (ph.rank == 0u) {
                size_t bytes = (size_t)HIDDEN * HIDDEN * sizeof(__half);
                void *hBuf = malloc(bytes);
                if (!hBuf || fread(hBuf, 1, bytes, fp) != bytes) {
                    free(hBuf);
                    ctx->expCollapseState = st;
                    cuda_exp_collapse_free(ctx);
                    fclose(fp);
                    return -1;
                }
                CUDA_CHECK(cudaMalloc((void **)&e->dW, bytes));
                CUDA_CHECK(cudaMemcpy(e->dW, hBuf, bytes, cudaMemcpyHostToDevice));
                free(hBuf);
            } else {
                size_t vtBytes = (size_t)ph.rank * HIDDEN * sizeof(__half);
                size_t uBytes = (size_t)HIDDEN * ph.rank * sizeof(__half);
                void *hVt = malloc(vtBytes);
                void *hU = malloc(uBytes);
                if (!hVt || !hU || fread(hVt, 1, vtBytes, fp) != vtBytes ||
                    fread(hU, 1, uBytes, fp) != uBytes) {
                    free(hVt);
                    free(hU);
                    ctx->expCollapseState = st;
                    cuda_exp_collapse_free(ctx);
                    fclose(fp);
                    return -1;
                }
                CUDA_CHECK(cudaMalloc((void **)&e->dVt, vtBytes));
                CUDA_CHECK(cudaMalloc((void **)&e->dU, uBytes));
                CUDA_CHECK(cudaMemcpy(e->dVt, hVt, vtBytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(e->dU, hU, uBytes, cudaMemcpyHostToDevice));
                free(hVt);
                free(hU);
            }
        }
        size_t bBytes = (size_t)HIDDEN * sizeof(float);
        void *hBias = malloc(bBytes);
        if (!hBias || fread(hBias, 1, bBytes, fp) != bBytes) {
            free(hBias);
            ctx->expCollapseState = st;
            cuda_exp_collapse_free(ctx);
            fclose(fp);
            return -1;
        }
        CUDA_CHECK(cudaMalloc((void **)&e->dBias, bBytes));
        CUDA_CHECK(cudaMemcpy(e->dBias, hBias, bBytes, cudaMemcpyHostToDevice));
        free(hBias);
        st->pairIndexOf[e->firstLayer] = (int)i;
    }
    fclose(fp);
    if (st->maxRank > 0u) {
        size_t midBytes = (size_t)st->maxRank * MAX_PREFILL_B * sizeof(__half);
        CUDA_CHECK(cudaMalloc((void **)&st->dLowRankMid, midBytes));
    }
    ctx->expCollapseState = st;
    return 0;
}

static inline int cuda_exp_dispatch_collapsed_pair(
    CudaEngineContext *ctx,
    int layerIdx,
    uint32_t B,
    uint32_t stride
) {
    if (!ctx || !ctx->expCollapseState || layerIdx < 0 || layerIdx >= NUM_LAYERS) return 0;
    CudaCollapseState *st = (CudaCollapseState *)ctx->expCollapseState;
    int pi = st->pairIndexOf[layerIdx];
    if (pi < 0 || (uint32_t)pi >= st->numPairs) return 0;

    const CudaCollapsePairEntry *e = &st->pairs[pi];
    const CudaLayerPack *L = &ctx->layers[layerIdx];

    if (e->strategyId == 2u && e->dW == NULL && e->dU == NULL) {
        if (e->dBias != NULL) {
            dim3 gBias((HIDDEN + 255u) / 256u, B);
            cuda_collapsed_identity_bias<<<gBias, 256>>>(ctx->dH, e->dBias, B);
            ctx->dispatchCount += 1;
        }
        return 2;
    }

    if (e->rank == 0u) {
        if (e->dW == NULL) return 0;
        if (B < 8u && (size_t)HIDDEN * sizeof(__half) <= 48000u) {
            dim3 grid((HIDDEN + 7u) / 8u, B);
            size_t smem = (size_t)HIDDEN * sizeof(__half);
            cuda_collapsed_block_gemv<<<grid, 256, smem>>>(
                ctx->dH, L->inNorm, e->dW, e->dBias, ctx->dR, B);
            ctx->dispatchCount += 1;
        } else {
            cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, L->inNorm, ctx->dXnXT, HIDDEN, B, stride);
            if (B < 8u) {
                dim3 grid((HIDDEN + 3u) / 4u, B);
                cuda_collapsed_gemv_from_xt<<<grid, 128>>>(
                    e->dW, ctx->dXnXT, ctx->dH, e->dBias, ctx->dR, NULL,
                    HIDDEN, HIDDEN, B, stride, stride);
            } else {
                dim3 grid((HIDDEN + 63u) / 64u, (B + 15u) / 16u);
                cuda_collapsed_block_wmma<<<grid, 128>>>(
                    e->dW, ctx->dXnXT, ctx->dH, e->dBias, ctx->dR, NULL,
                    HIDDEN, HIDDEN, B, stride, stride);
            }
            ctx->dispatchCount += 2;
        }
    } else {
        if (e->dVt == NULL || e->dU == NULL || st->dLowRankMid == NULL) return 0;
        cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, L->inNorm, ctx->dXnXT, HIDDEN, B, stride);
        if (B < 8u) {
            dim3 gV((e->rank + 3u) / 4u, B);
            cuda_collapsed_gemv_from_xt<<<gV, 128>>>(
                e->dVt, ctx->dXnXT, NULL, NULL, NULL, st->dLowRankMid,
                e->rank, HIDDEN, B, stride, stride);
            dim3 gU((HIDDEN + 3u) / 4u, B);
            cuda_collapsed_gemv_from_xt<<<gU, 128>>>(
                e->dU, st->dLowRankMid, ctx->dH, e->dBias, ctx->dR, NULL,
                HIDDEN, e->rank, B, stride, stride);
        } else {
            dim3 gV((e->rank + 63u) / 64u, (B + 15u) / 16u);
            cuda_collapsed_block_wmma<<<gV, 128>>>(
                e->dVt, ctx->dXnXT, NULL, NULL, NULL, st->dLowRankMid,
                e->rank, HIDDEN, B, stride, stride);
            dim3 gU((HIDDEN + 63u) / 64u, (B + 15u) / 16u);
            cuda_collapsed_block_wmma<<<gU, 128>>>(
                e->dU, st->dLowRankMid, ctx->dH, e->dBias, ctx->dR, NULL,
                HIDDEN, e->rank, B, stride, stride);
        }
        ctx->dispatchCount += 3;
    }

    float *tmp = ctx->dH;
    ctx->dH = ctx->dR;
    ctx->dR = tmp;
    return 2;
}

#else /* !ENABLE_CROSS_LAYER_COLLAPSE */

static inline int cuda_exp_layer_is_collapsed(int layerIdx) {
    (void)layerIdx;
    return 0;
}

static inline int cuda_exp_dispatch_collapsed_pair(
    CudaEngineContext *ctx,
    int layerIdx,
    uint32_t B,
    uint32_t stride
) {
    (void)ctx;
    (void)layerIdx;
    (void)B;
    (void)stride;
    return 0;
}

#endif /* ENABLE_CROSS_LAYER_COLLAPSE */

#endif /* LLM_INNER_CUDA_EXP_COLLAPSE_CUH */
