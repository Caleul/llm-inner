/* Experiment 3 (Subagent 3): Wide Speculative Tree + Horizontal Super-Matrix Fusion CUDA kernels. */
#ifndef LLM_INNER_CUDA_EXP_WIDE_TREE_CUH
#define LLM_INNER_CUDA_EXP_WIDE_TREE_CUH

#ifndef ENABLE_WIDE_TREE_SUPERMATRIX
#define ENABLE_WIDE_TREE_SUPERMATRIX 0
#endif
#ifndef ENABLE_HORIZONTAL_FUSION
#define ENABLE_HORIZONTAL_FUSION 1
#endif
#ifndef WIDE_TREE_EXACT_ARITH
#define WIDE_TREE_EXACT_ARITH 1
#endif
#ifndef TREE_WIDTH
#define TREE_WIDTH 4
#endif
#ifndef TREE_DEPTH
#define TREE_DEPTH 4
#endif

#if ENABLE_WIDE_TREE_SUPERMATRIX

#include <mma.h>

#define WT_HSUPER_EXACT_BT 8u
#define WT_MAX_TREE_NODES 64u

/*
 * Exact deterministic horizontal super-matrix SB512 GEMM (2-way or 3-way fusion).
 * - Loads XT[sb*512 .. sb*512+511, bBase .. bBase+bCount-1] ONCE into __shared__ per K-superblock.
 * - Loads each 4-bit weight superblock ONCE and reuses it across up to BT=8 batch tokens.
 * - Preserves the EXACT lane mapping, FMA order, scale multiply, and warp shuffle reduction of
 *   cuda_sb512_gemm_exact -> guaranteed 0 ULP difference vs unfused B=1 baseline!
 */
__global__ void cuda_sb512_hsuper_exact_warp(
    const uint4 *__restrict__ SB0,
    const __half *__restrict__ CB0,
    float *__restrict__ O0,
    uint32_t rows0,
    const uint4 *__restrict__ SB1,
    const __half *__restrict__ CB1,
    float *__restrict__ O1,
    uint32_t rows1,
    const uint4 *__restrict__ SB2,
    const __half *__restrict__ CB2,
    float *__restrict__ O2,
    uint32_t rows2,
    const __half *__restrict__ XT,
    uint32_t nSB,
    uint32_t B,
    uint32_t stride
) {
    const uint32_t totalRows = rows0 + rows1 + rows2;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rGlobal = blockIdx.x * (blockDim.x >> 5) + warp;
    const uint32_t bBase = blockIdx.y * WT_HSUPER_EXACT_BT;
    const uint32_t bCount = (bBase < B) ? ((B - bBase < WT_HSUPER_EXACT_BT) ? (B - bBase) : WT_HSUPER_EXACT_BT) : 0u;
    if (bCount == 0u) return;

    __shared__ __half sCB[3][16];
    __shared__ alignas(16) __half sX[512u * WT_HSUPER_EXACT_BT];

    if (threadIdx.x < 16u) {
        sCB[0][threadIdx.x] = CB0[threadIdx.x];
        sCB[1][threadIdx.x] = CB1[threadIdx.x];
        sCB[2][threadIdx.x] = (CB2 != nullptr && rows2 > 0u) ? CB2[threadIdx.x] : __float2half(0.0f);
    }
    __syncthreads();

    const bool active = (rGlobal < totalRows);
    uint32_t matIdx = 0u;
    uint32_t localRow = rGlobal;
    uint32_t matRows = rows0;
    const uint4 *rowSB = nullptr;
    float *outBase = nullptr;

    if (active) {
        if (rGlobal < rows0) {
            matIdx = 0u;
            localRow = rGlobal;
            matRows = rows0;
            rowSB = SB0 + (size_t)localRow * (size_t)nSB * 17u;
            outBase = O0;
        } else if (rGlobal < rows0 + rows1) {
            matIdx = 1u;
            localRow = rGlobal - rows0;
            matRows = rows1;
            rowSB = SB1 + (size_t)localRow * (size_t)nSB * 17u;
            outBase = O1;
        } else {
            matIdx = 2u;
            localRow = rGlobal - (rows0 + rows1);
            matRows = rows2;
            rowSB = SB2 + (size_t)localRow * (size_t)nSB * 17u;
            outBase = O2;
        }
    }

    const uint32_t grp = lane >> 2;
    float acc[WT_HSUPER_EXACT_BT];
    #pragma unroll
    for (uint32_t bt = 0u; bt < WT_HSUPER_EXACT_BT; bt++) {
        acc[bt] = 0.0f;
    }

    const uint32_t totalTileElems = 512u * bCount;
    for (uint32_t sb = 0u; sb < nSB; sb++) {
        const uint32_t sbBaseK = sb * 512u;
        for (uint32_t idx = threadIdx.x; idx < totalTileElems; idx += blockDim.x) {
            const uint32_t kOff = idx / bCount;
            const uint32_t bt = idx - kOff * bCount;
            sX[kOff * WT_HSUPER_EXACT_BT + bt] = XT[(size_t)(sbBaseK + kOff) * stride + (bBase + bt)];
        }
        __syncthreads();

        if (active) {
            const uint4 *p = rowSB + (size_t)sb * 17u;
            const float sc = __half2float(((const __half *)p)[grp]);
            const uint2 pk = ((const uint2 *)(p + 1u))[lane];
            const __half *cb = sCB[matIdx];

            float wLo[8];
            float wHi[8];
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; i++) {
                wLo[i] = __half2float(cb[(pk.x >> (i * 4u)) & 15u]);
                wHi[i] = __half2float(cb[(pk.y >> (i * 4u)) & 15u]);
            }

            const uint32_t kLane = lane * 16u;
            for (uint32_t bt = 0u; bt < bCount; bt++) {
                float h = 0.0f;
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; i++) {
                    const float x = __half2float(sX[(kLane + i) * WT_HSUPER_EXACT_BT + bt]);
                    h = fmaf(wLo[i], x, h);
                }
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; i++) {
                    const float x = __half2float(sX[(kLane + 8u + i) * WT_HSUPER_EXACT_BT + bt]);
                    h = fmaf(wHi[i], x, h);
                }
                acc[bt] += h * sc;
            }
        }
        __syncthreads();
    }

    if (active) {
        for (uint32_t bt = 0u; bt < bCount; bt++) {
            const float sum = cuda_warp_sum(acc[bt]);
            if (lane == 0u) {
                outBase[(size_t)(bBase + bt) * matRows + localRow] = sum;
            }
        }
    }
}

/*
 * Tensor Core WMMA (m16n16k16, FP16 -> FP32 accumulate) horizontal super-matrix SB512 GEMM.
 * Designed for wide speculative verification (B >= 16) when WIDE_TREE_EXACT_ARITH == 0.
 * - 4 warps per CTA compute 64 output rows x 16 batch tokens.
 * - All 4 warps share ONE shared-memory tile sX[16][16] per K=16 subtile.
 */
__global__ void cuda_sb512_hsuper_wmma_tc(
    const uint4 *__restrict__ SB0,
    const __half *__restrict__ CB0,
    float *__restrict__ O0,
    uint32_t rows0,
    const uint4 *__restrict__ SB1,
    const __half *__restrict__ CB1,
    float *__restrict__ O1,
    uint32_t rows1,
    const uint4 *__restrict__ SB2,
    const __half *__restrict__ CB2,
    float *__restrict__ O2,
    uint32_t rows2,
    const __half *__restrict__ XT,
    uint32_t nSB,
    uint32_t B,
    uint32_t stride
) {
    const uint32_t totalRows = rows0 + rows1 + rows2;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t rWarpBase = blockIdx.x * 64u + warp * 16u;
    const uint32_t bBase = blockIdx.y * 16u;
    if (bBase >= B) return;

    __shared__ __half sCB[3][16];
    __shared__ alignas(16) __half sX[16u * 16u];
    __shared__ alignas(16) __half sW[4][16u * 16u];
    __shared__ alignas(16) float sC[4][16u * 16u];

    if (threadIdx.x < 16u) {
        sCB[0][threadIdx.x] = CB0[threadIdx.x];
        sCB[1][threadIdx.x] = CB1[threadIdx.x];
        sCB[2][threadIdx.x] = (CB2 != nullptr && rows2 > 0u) ? CB2[threadIdx.x] : __float2half(0.0f);
    }
    __syncthreads();

    const uint32_t rowLocal = lane & 15u;
    const uint32_t hiHalf = lane >> 4;
    const uint32_t rGlobal = rWarpBase + rowLocal;
    const bool rowActive = (rGlobal < totalRows);

    uint32_t matIdx = 0u;
    uint32_t localRow = rGlobal;
    uint32_t matRows = rows0;
    const uint4 *rowSB = nullptr;
    float *outBase = nullptr;

    if (rowActive) {
        if (rGlobal < rows0) {
            matIdx = 0u;
            localRow = rGlobal;
            matRows = rows0;
            rowSB = SB0 + (size_t)localRow * (size_t)nSB * 17u;
            outBase = O0;
        } else if (rGlobal < rows0 + rows1) {
            matIdx = 1u;
            localRow = rGlobal - rows0;
            matRows = rows1;
            rowSB = SB1 + (size_t)localRow * (size_t)nSB * 17u;
            outBase = O1;
        } else {
            matIdx = 2u;
            localRow = rGlobal - (rows0 + rows1);
            matRows = rows2;
            rowSB = SB2 + (size_t)localRow * (size_t)nSB * 17u;
            outBase = O2;
        }
    }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragA;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fragB;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fragC;
    wmma::fill_fragment(fragC, 0.0f);
#else
    float fallbackC[8];
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; i++) fallbackC[i] = 0.0f;
#endif

    for (uint32_t sb = 0u; sb < nSB; sb++) {
        const uint4 *p = rowActive ? (rowSB + (size_t)sb * 17u) : nullptr;
        for (uint32_t kt = 0u; kt < 32u; kt++) {
            const uint32_t kBase = sb * 512u + kt * 16u;
            for (uint32_t idx = threadIdx.x; idx < 256u; idx += blockDim.x) {
                const uint32_t kOff = idx >> 4;
                const uint32_t bn = idx & 15u;
                const uint32_t bIdx = bBase + bn;
                sX[idx] = (bIdx < B) ? XT[(size_t)(kBase + kOff) * stride + bIdx] : __float2half(0.0f);
            }

            if (rowActive) {
                const float sc = __half2float(((const __half *)p)[kt >> 2]);
                const uint2 pk = ((const uint2 *)(p + 1u))[kt];
                const uint32_t packed = hiHalf ? pk.y : pk.x;
                const __half *cb = sCB[matIdx];
                __half *wDst = &sW[warp][rowLocal * 16u + hiHalf * 8u];
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; i++) {
                    const float wVal = __half2float(cb[(packed >> (i * 4u)) & 15u]) * sc;
                    wDst[i] = __float2half(wVal);
                }
            } else {
                __half *wDst = &sW[warp][rowLocal * 16u + hiHalf * 8u];
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; i++) {
                    wDst[i] = __float2half(0.0f);
                }
            }
            __syncthreads();

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            wmma::load_matrix_sync(fragA, &sW[warp][0], 16);
            wmma::load_matrix_sync(fragB, &sX[0], 16);
            wmma::mma_sync(fragC, fragA, fragB, fragC);
#else
            for (uint32_t i = 0u; i < 8u; i++) {
                const uint32_t bn = hiHalf * 8u + i;
                float sum = 0.0f;
                for (uint32_t k = 0u; k < 16u; k++) {
                    sum = fmaf(__half2float(sW[warp][rowLocal * 16u + k]), __half2float(sX[k * 16u + bn]), sum);
                }
                fallbackC[i] += sum;
            }
#endif
            __syncthreads();
        }
    }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    wmma::store_matrix_sync(&sC[warp][0], fragC, 16, wmma::mem_row_major);
    __syncwarp();
    if (rowActive) {
        const uint32_t bnStart = hiHalf * 8u;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            const uint32_t bn = bnStart + i;
            if (bBase + bn < B) {
                outBase[(size_t)(bBase + bn) * matRows + localRow] = sC[warp][rowLocal * 16u + bn];
            }
        }
    }
#else
    if (rowActive) {
        const uint32_t bnStart = hiHalf * 8u;
        for (uint32_t i = 0u; i < 8u; i++) {
            const uint32_t bn = bnStart + i;
            if (bBase + bn < B) {
                outBase[(size_t)(bBase + bn) * matRows + localRow] = fallbackC[i];
            }
        }
    }
#endif
}

/* 1-register O(1) ancestor mask predicate for wide speculative tree attention (up to 64 nodes). */
__device__ __host__ __forceinline__ int cuda_wide_tree_is_ancestor(
    uint64_t ancMask,
    uint32_t candidateIdx
) {
    return (candidateIdx < WT_MAX_TREE_NODES) && (((ancMask >> candidateIdx) & 1ull) != 0ull);
}

/* Host BFS speculative tree builder matching buildSpeculativeTree() bit-for-bit up to 64 nodes. */
static inline uint32_t cuda_wide_tree_build_topology_host(
    uint32_t maxVerifyB,
    uint32_t width,
    uint32_t depthLim,
    int32_t *parent,
    uint32_t *nodeDepth,
    uint64_t *ancMask
) {
    uint32_t lim = (maxVerifyB > WT_MAX_TREE_NODES) ? WT_MAX_TREE_NODES : maxVerifyB;
    if (lim == 0u) return 0u;
    parent[0] = -1;
    nodeDepth[0] = 0u;
    ancMask[0] = 1ull;
    uint32_t count = 1u;
    for (uint32_t p = 0u; p < count && count < lim; p++) {
        uint32_t nextD = nodeDepth[p] + 1u;
        if (nextD >= depthLim) continue;
        for (uint32_t c = 0u; c < width && count < lim; c++) {
            parent[count] = (int32_t)p;
            nodeDepth[count] = nextD;
            ancMask[count] = ancMask[p] | (1ull << count);
            count++;
        }
    }
    return count;
}

/* Applies 64-bit causal speculative tree attention mask to [numNodes, basePos + numNodes] scores. */
__global__ void cuda_wide_tree_apply_attn_mask(
    float *__restrict__ scores,
    const uint64_t *__restrict__ ancMask,
    uint32_t basePos,
    uint32_t numNodes
) {
    const uint32_t qNode = blockIdx.y;
    const uint32_t kNode = blockIdx.x * blockDim.x + threadIdx.x;
    if (qNode >= numNodes || kNode >= numNodes) return;
    if (!cuda_wide_tree_is_ancestor(ancMask[qNode], kNode)) {
        const uint32_t totalLen = basePos + numNodes;
        scores[(size_t)qNode * totalLen + (basePos + kNode)] = -1e30f;
    }
}

/* Device-side deterministic greedy tree verifier for up to MAX_VERIFY_B <= 64 nodes. */
__global__ void cuda_wide_tree_verify_accept(
    const uint32_t *__restrict__ draftToks,
    const uint32_t *__restrict__ targetArgmax,
    const int32_t *__restrict__ parent,
    const uint64_t *__restrict__ ancMask,
    uint32_t numNodes,
    uint32_t *__restrict__ outAcceptedToks,
    uint32_t *__restrict__ outAcceptedNodes,
    uint32_t *__restrict__ outAcceptedCount,
    uint32_t *__restrict__ outFinalNode,
    uint64_t *__restrict__ outFinalAncMask
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    const uint32_t n = (numNodes > WT_MAX_TREE_NODES) ? WT_MAX_TREE_NODES : numNodes;
    if (n == 0u) {
        *outAcceptedCount = 0u;
        *outFinalNode = 0u;
        *outFinalAncMask = 0ull;
        return;
    }
    uint32_t cur = 0u;
    uint32_t accepted = 0u;
    while (accepted < WT_MAX_TREE_NODES) {
        const uint32_t want = targetArgmax[cur];
        uint32_t nextNode = n;
        for (uint32_t c = cur + 1u; c < n; c++) {
            if (parent[c] == (int32_t)cur && draftToks[c] == want) {
                nextNode = c;
                break;
            }
        }
        outAcceptedToks[accepted] = want;
        outAcceptedNodes[accepted] = (nextNode < n) ? nextNode : cur;
        accepted++;
        if (nextNode >= n) break;
        cur = nextNode;
    }
    *outAcceptedCount = accepted;
    *outFinalNode = cur;
    *outFinalAncMask = ancMask[cur];
}

/* Host-side deterministic greedy tree verifier matching cuda_wide_tree_verify_accept bit-for-bit. */
static inline uint32_t cuda_wide_tree_verify_accept_host(
    const uint32_t *draftToks,
    const uint32_t *targetArgmax,
    const int32_t *parent,
    uint32_t numNodes,
    uint32_t *outAcceptedToks,
    uint32_t *outAcceptedNodes,
    uint32_t *outFinalNode
) {
    const uint32_t n = (numNodes > WT_MAX_TREE_NODES) ? WT_MAX_TREE_NODES : numNodes;
    if (n == 0u) return 0u;
    uint32_t cur = 0u;
    uint32_t accepted = 0u;
    while (accepted < WT_MAX_TREE_NODES) {
        const uint32_t want = targetArgmax[cur];
        uint32_t nextNode = n;
        for (uint32_t c = cur + 1u; c < n; c++) {
            if (parent[c] == (int32_t)cur && draftToks[c] == want) {
                nextNode = c;
                break;
            }
        }
        outAcceptedToks[accepted] = want;
        if (outAcceptedNodes != nullptr) outAcceptedNodes[accepted] = (nextNode < n) ? nextNode : cur;
        accepted++;
        if (nextNode >= n) break;
        cur = nextNode;
    }
    if (outFinalNode != nullptr) *outFinalNode = cur;
    return accepted;
}

/*
 * Horizontal Super-Matrix dispatcher invoked from cuda_forward_step():
 * - DeltaNet layer (L->kind == 0): fuses [wQkv, wZ] into 1 kernel launch (saves 1 launch/layer).
 * - Full Attention layer (L->kind == 1): fuses [wQ, wK, wV] into 1 kernel launch (saves 2 launches/layer).
 */
static inline int cuda_exp_dispatch_horizontal_supermatrix(
    CudaEngineContext *ctx,
    const CudaLayerPack *L,
    uint32_t B,
    uint32_t stride
) {
#if !ENABLE_HORIZONTAL_FUSION
    (void)ctx;
    (void)L;
    (void)B;
    (void)stride;
    return 0;
#else
    if (B == 0u) return 0;
    const int useWmma = (!WIDE_TREE_EXACT_ARITH && B >= 16u);
    if (L->kind == 0u) {
#if HAS_DELTANET
        const uint32_t totalRows = DELTA_QKV + DELTA_VS;
        if (useWmma) {
            dim3 grid((totalRows + 63u) / 64u, (B + 15u) / 16u);
            cuda_sb512_hsuper_wmma_tc<<<grid, 128>>>(
                L->wQkv.dSB, L->wQkv.dCB16, ctx->dQkv, DELTA_QKV,
                L->wZ.dSB, L->wZ.dCB16, ctx->dZ, DELTA_VS,
                nullptr, nullptr, nullptr, 0u,
                ctx->dXnXT, L->wQkv.nSB, B, stride);
        } else {
            dim3 grid((totalRows + 3u) / 4u, (B + WT_HSUPER_EXACT_BT - 1u) / WT_HSUPER_EXACT_BT);
            cuda_sb512_hsuper_exact_warp<<<grid, 128>>>(
                L->wQkv.dSB, L->wQkv.dCB16, ctx->dQkv, DELTA_QKV,
                L->wZ.dSB, L->wZ.dCB16, ctx->dZ, DELTA_VS,
                nullptr, nullptr, nullptr, 0u,
                ctx->dXnXT, L->wQkv.nSB, B, stride);
        }
        ctx->dispatchCount += 1u;
        return 1;
#else
        return 0;
#endif
    } else {
        const uint32_t totalRows = ATTN_QPACK + 2u * ATTN_KVS;
        if (useWmma) {
            dim3 grid((totalRows + 63u) / 64u, (B + 15u) / 16u);
            cuda_sb512_hsuper_wmma_tc<<<grid, 128>>>(
                L->wQ.dSB, L->wQ.dCB16, ctx->dQkv, ATTN_QPACK,
                L->wK.dSB, L->wK.dCB16, ctx->dKraw, ATTN_KVS,
                L->wV.dSB, L->wV.dCB16, ctx->dVraw, ATTN_KVS,
                ctx->dXnXT, L->wQ.nSB, B, stride);
        } else {
            dim3 grid((totalRows + 3u) / 4u, (B + WT_HSUPER_EXACT_BT - 1u) / WT_HSUPER_EXACT_BT);
            cuda_sb512_hsuper_exact_warp<<<grid, 128>>>(
                L->wQ.dSB, L->wQ.dCB16, ctx->dQkv, ATTN_QPACK,
                L->wK.dSB, L->wK.dCB16, ctx->dKraw, ATTN_KVS,
                L->wV.dSB, L->wV.dCB16, ctx->dVraw, ATTN_KVS,
                ctx->dXnXT, L->wQ.nSB, B, stride);
        }
        ctx->dispatchCount += 1u;
        return 1;
    }
#endif
}

#else /* !ENABLE_WIDE_TREE_SUPERMATRIX */

static inline int cuda_exp_dispatch_horizontal_supermatrix(
    CudaEngineContext *ctx,
    const CudaLayerPack *L,
    uint32_t B,
    uint32_t stride
) {
    (void)ctx;
    (void)L;
    (void)B;
    (void)stride;
    return 0;
}

#endif /* ENABLE_WIDE_TREE_SUPERMATRIX */

#endif /* LLM_INNER_CUDA_EXP_WIDE_TREE_CUH */
