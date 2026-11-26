/* Model-agnostic CUDA runtime types, LMW1 loader, and core elementwise/lm_head kernels. */
#ifndef LLM_INNER_CUDA_COMMON_CUH
#define LLM_INNER_CUDA_COMMON_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                    cudaGetErrorString(err__));                                          \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

#ifndef MAX_VERIFY_B
#define MAX_VERIFY_B MAX_B
#endif

#define SB_HEADER_BYTES 16u
#define SB_CODEBOOK_ENTRIES 16u
#define SB_PAYLOAD_OFF (SB_HEADER_BYTES + SB_CODEBOOK_ENTRIES * 2u)
#define EMB8_MAGIC 0x38424D45u

typedef struct {
    uint32_t magic, version, rows, cols, dataOff, scaleOff, groupSize;
} CudaEmbedI8Header;

typedef struct {
    uint32_t rows, cols, nSB;
    const uint4 *dSB;
    const __half *dCB16;
} CudaQMatSB;

typedef struct {
    uint32_t kind, layerIdx;
    uint8_t *dBuf;
    size_t bytes;
    const float *inNorm;
    const float *postNorm;
    const float *convW;
    const float *aLog;
    const float *aotExpALog;
    const float *dtBias;
    const float *headNorm;
    const float *wA;
    const float *wB;
    const float *qNorm;
    const float *aotQNorm;
    const float *kNorm;
    CudaQMatSB wQkv, wZ, wQ, wK, wV, wO, wGate, wUp, wDown;
} CudaLayerPack;

typedef struct {
    uint32_t maxCtx;
    uint32_t B;
    int doProfile;
    int doHoldout;
    int doPpl;
    const char *weightsPath;
    int embedI8;
    uint8_t *dEmbed;
    size_t embedDataOff, embedScaleOff;
    float *dFinalNorm;
    CudaLayerPack layers[NUM_LAYERS];
    int deltaIdOf[NUM_LAYERS];
    int attnIdOf[NUM_LAYERS];
    uint8_t *dLmPack;
    const int8_t *dLmW;
    const float *dLmSc;
    uint32_t lmTotalRows;
    float *dInvFreq;
    float *dDeltaM[NUM_DELTANET_LAYERS > 0 ? NUM_DELTANET_LAYERS : 1];
    float *dDeltaC[NUM_DELTANET_LAYERS > 0 ? NUM_DELTANET_LAYERS : 1];
    __half *dKCache[NUM_FULL_ATTN_LAYERS > 0 ? NUM_FULL_ATTN_LAYERS : 1];
    __half *dVCache[NUM_FULL_ATTN_LAYERS > 0 ? NUM_FULL_ATTN_LAYERS : 1];
    uint32_t *dInToks;
    float *dH, *dR, *dQkv, *dZ, *dA, *dB, *dKraw, *dVraw, *dMixed, *dQn, *dKn, *dOout;
    float *dGate, *dUp, *dDown, *dLogits;
    __half *dXnXT, *dMixXT, *dActXT;
    uint32_t *dBestTok;
    int32_t *dTreeParent;
    uint32_t *dTreeDepth;
    uint64_t *dTreeAncMask;
    void *expCollapseState;
    void *expMegablockState;
    void *expWideTreeState;
    uint64_t dispatchCount;
} CudaEngineContext;

__device__ __forceinline__ float cuda_warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float cuda_silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void cuda_embed_gather_f16(
    const __half *__restrict__ emb,
    const uint32_t *__restrict__ toks,
    float *__restrict__ outH,
    uint32_t B
) {
    uint32_t b = blockIdx.y;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= HIDDEN) return;
    uint32_t t = toks[b];
    outH[(size_t)b * HIDDEN + i] = __half2float(emb[(size_t)t * HIDDEN + i]);
}

__global__ void cuda_embed_gather_i8(
    const int8_t *__restrict__ data,
    const __half *__restrict__ scales,
    const uint32_t *__restrict__ toks,
    float *__restrict__ outH,
    uint32_t B,
    uint32_t groupSize
) {
    uint32_t b = blockIdx.y;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= HIDDEN) return;
    uint32_t t = toks[b];
    uint32_t g = i / groupSize;
    uint32_t nGroups = HIDDEN / groupSize;
    float sc = __half2float(scales[(size_t)t * nGroups + g]);
    outH[(size_t)b * HIDDEN + i] = (float)data[(size_t)t * HIDDEN + i] * sc;
}

__global__ void cuda_rmsnorm_to_xt(
    const float *__restrict__ X,
    const float *__restrict__ W,
    __half *__restrict__ XT,
    uint32_t H,
    uint32_t B,
    uint32_t stride
) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    const float *xb = X + (size_t)b * H;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        float v = xb[i];
        ss += v * v;
    }
    __shared__ float sWarp[8];
    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5;
    ss = cuda_warp_sum(ss);
    if (lane == 0u) sWarp[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float total = (lane < (blockDim.x >> 5)) ? sWarp[lane] : 0.0f;
        total = cuda_warp_sum(total);
        if (lane == 0u) sWarp[0] = rsqrtf(total / (float)H + RMS_EPS);
    }
    __syncthreads();
    float inv = sWarp[0];
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        XT[(size_t)i * stride + b] = __float2half(xb[i] * inv * W[i]);
    }
}

__global__ void cuda_vec_add(
    const float *__restrict__ A,
    const float *__restrict__ B,
    float *__restrict__ Out,
    uint32_t N
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) Out[i] = A[i] + B[i];
}

__global__ void cuda_swiglu_to_xt(
    const float *__restrict__ gate,
    const float *__restrict__ up,
    __half *__restrict__ outXT,
    uint32_t inter,
    uint32_t B,
    uint32_t stride
) {
    uint32_t b = blockIdx.y;
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= inter) return;
    float g = gate[(size_t)b * inter + i];
    float u = up[(size_t)b * inter + i];
    outXT[(size_t)i * stride + b] = __float2half(cuda_silu(g) * u);
}

__global__ void cuda_exact_lmhead_i8(
    const int8_t *__restrict__ W,
    const float *__restrict__ sc,
    const __half *__restrict__ XT,
    float *__restrict__ logits,
    uint32_t vocab,
    uint32_t B,
    uint32_t stride
) {
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (r >= vocab || b >= B) return;
    const int8_t *wr = W + (size_t)r * HIDDEN;
    float acc = 0.0f;
    for (uint32_t k = lane; k < HIDDEN; k += 32u) {
        acc += (float)wr[k] * __half2float(XT[(size_t)k * stride + b]);
    }
    acc = cuda_warp_sum(acc);
    if (lane == 0u) {
        logits[(size_t)b * vocab + r] = acc * sc[r];
    }
}

__global__ void cuda_argmax_batch(
    const float *__restrict__ logits,
    uint32_t *__restrict__ outTok,
    uint32_t vocab,
    uint32_t B
) {
    uint32_t b = blockIdx.x;
    if (b >= B) return;
    const float *row = logits + (size_t)b * vocab;
    float bestV = -1e30f;
    uint32_t bestI = 0u;
    for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > bestV) {
            bestV = v;
            bestI = i;
        }
    }
    __shared__ float sVal[256];
    __shared__ uint32_t sIdx[256];
    sVal[threadIdx.x] = bestV;
    sIdx[threadIdx.x] = bestI;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (threadIdx.x < s) {
            if (sVal[threadIdx.x + s] > sVal[threadIdx.x]) {
                sVal[threadIdx.x] = sVal[threadIdx.x + s];
                sIdx[threadIdx.x] = sIdx[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) outTok[b] = sIdx[0];
}

#endif /* LLM_INNER_CUDA_COMMON_CUH */
