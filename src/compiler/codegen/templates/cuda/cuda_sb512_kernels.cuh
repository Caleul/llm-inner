/* Model-agnostic CUDA Superblock512 LUT4b GEMV, Tensor Core WMMA GEMM, and Epilogue kernels. */
#ifndef LLM_INNER_CUDA_SB512_KERNELS_CUH
#define LLM_INNER_CUDA_SB512_KERNELS_CUH

#include <cuda_fp16.h>
#include <mma.h>

__global__ void cuda_sb512_gemm_exact(
    const uint4 *__restrict__ SB,
    const __half *__restrict__ CB16,
    const __half *__restrict__ XT,
    float *__restrict__ O,
    uint32_t rows,
    uint32_t nSB,
    uint32_t B,
    uint32_t stride
) {
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (r >= rows || b >= B) return;

    __shared__ __half sCB[16];
    if (threadIdx.x < 16u) sCB[threadIdx.x] = CB16[threadIdx.x];
    __syncthreads();

    uint32_t grp = lane >> 2;
    const uint4 *rowSB = SB + (size_t)r * (size_t)nSB * 17u;
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < nSB; sb++) {
        const uint4 *p = rowSB + sb * 17u;
        float sc = __half2float(((const __half *)p)[grp]);
        uint2 pk = ((const uint2 *)(p + 1u))[lane];
        uint32_t baseK = sb * 512u + lane * 16u;
        float h = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            float w = __half2float(sCB[(pk.x >> (i * 4u)) & 15u]);
            float x = __half2float(XT[(size_t)(baseK + i) * stride + b]);
            h = fmaf(w, x, h);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            float w = __half2float(sCB[(pk.y >> (i * 4u)) & 15u]);
            float x = __half2float(XT[(size_t)(baseK + 8u + i) * stride + b]);
            h = fmaf(w, x, h);
        }
        acc += h * sc;
    }
    acc = cuda_warp_sum(acc);
    if (lane == 0u) O[(size_t)b * rows + r] = acc;
}

__global__ void cuda_sb512_res_epilogue(
    const uint4 *__restrict__ SB,
    const __half *__restrict__ CB16,
    const __half *__restrict__ XT,
    const float *__restrict__ resIn,
    float *__restrict__ outBuf,
    uint32_t rows,
    uint32_t nSB,
    uint32_t B,
    uint32_t stride
) {
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (r >= rows || b >= B) return;

    __shared__ __half sCB[16];
    if (threadIdx.x < 16u) sCB[threadIdx.x] = CB16[threadIdx.x];
    __syncthreads();

    uint32_t grp = lane >> 2;
    const uint4 *rowSB = SB + (size_t)r * (size_t)nSB * 17u;
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < nSB; sb++) {
        const uint4 *p = rowSB + sb * 17u;
        float sc = __half2float(((const __half *)p)[grp]);
        uint2 pk = ((const uint2 *)(p + 1u))[lane];
        uint32_t baseK = sb * 512u + lane * 16u;
        float h = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            h = fmaf(__half2float(sCB[(pk.x >> (i * 4u)) & 15u]),
                     __half2float(XT[(size_t)(baseK + i) * stride + b]), h);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            h = fmaf(__half2float(sCB[(pk.y >> (i * 4u)) & 15u]),
                     __half2float(XT[(size_t)(baseK + 8u + i) * stride + b]), h);
        }
        acc += h * sc;
    }
    acc = cuda_warp_sum(acc);
    if (lane == 0u) {
        size_t idx = (size_t)b * rows + r;
        outBuf[idx] = resIn[idx] + acc;
    }
}

__global__ void cuda_sb512_gate_up_swiglu(
    const uint4 *__restrict__ SBGate,
    const __half *__restrict__ CBGate,
    const uint4 *__restrict__ SBUp,
    const __half *__restrict__ CBUp,
    const __half *__restrict__ XT,
    __half *__restrict__ outXT,
    uint32_t rows,
    uint32_t nSB,
    uint32_t B,
    uint32_t stride
) {
    uint32_t r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (r >= rows || b >= B) return;

    __shared__ __half sCBG[16];
    __shared__ __half sCBU[16];
    if (threadIdx.x < 16u) {
        sCBG[threadIdx.x] = CBGate[threadIdx.x];
        sCBU[threadIdx.x] = CBUp[threadIdx.x];
    }
    __syncthreads();

    uint32_t grp = lane >> 2;
    const uint4 *rowG = SBGate + (size_t)r * (size_t)nSB * 17u;
    const uint4 *rowU = SBUp + (size_t)r * (size_t)nSB * 17u;
    float accG = 0.0f, accU = 0.0f;
    for (uint32_t sb = 0u; sb < nSB; sb++) {
        const uint4 *pG = rowG + sb * 17u;
        const uint4 *pU = rowU + sb * 17u;
        float scG = __half2float(((const __half *)pG)[grp]);
        float scU = __half2float(((const __half *)pU)[grp]);
        uint2 pkG = ((const uint2 *)(pG + 1u))[lane];
        uint2 pkU = ((const uint2 *)(pU + 1u))[lane];
        uint32_t baseK = sb * 512u + lane * 16u;
        float hG = 0.0f, hU = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            float x = __half2float(XT[(size_t)(baseK + i) * stride + b]);
            hG = fmaf(__half2float(sCBG[(pkG.x >> (i * 4u)) & 15u]), x, hG);
            hU = fmaf(__half2float(sCBU[(pkU.x >> (i * 4u)) & 15u]), x, hU);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; i++) {
            float x = __half2float(XT[(size_t)(baseK + 8u + i) * stride + b]);
            hG = fmaf(__half2float(sCBG[(pkG.y >> (i * 4u)) & 15u]), x, hG);
            hU = fmaf(__half2float(sCBU[(pkU.y >> (i * 4u)) & 15u]), x, hU);
        }
        accG += hG * scG;
        accU += hU * scU;
    }
    accG = cuda_warp_sum(accG);
    accU = cuda_warp_sum(accU);
    if (lane == 0u) {
        outXT[(size_t)r * stride + b] = __float2half(cuda_silu(accG) * accU);
    }
}

#endif /* LLM_INNER_CUDA_SB512_KERNELS_CUH */
