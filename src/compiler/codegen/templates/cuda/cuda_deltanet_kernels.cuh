/* Model-agnostic CUDA DeltaNet Chunkwise WY kernels (guarded by HAS_DELTANET). */
#ifndef LLM_INNER_CUDA_DELTANET_KERNELS_CUH
#define LLM_INNER_CUDA_DELTANET_KERNELS_CUH

#if HAS_DELTANET

__global__ void cuda_deltanet_ab_fused(
    const float *__restrict__ wA,
    const float *__restrict__ wB,
    const __half *__restrict__ XT,
    float *__restrict__ outA,
    float *__restrict__ outB,
    uint32_t B,
    uint32_t stride
) {
    uint32_t vh = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (vh >= DELTA_VH || b >= B) return;
    const float *rowA = wA + (size_t)vh * HIDDEN;
    const float *rowB = wB + (size_t)vh * HIDDEN;
    float sA = 0.0f, sB = 0.0f;
    for (uint32_t k = lane; k < HIDDEN; k += 32u) {
        float x = __half2float(XT[(size_t)k * stride + b]);
        sA = fmaf(rowA[k], x, sA);
        sB = fmaf(rowB[k], x, sB);
    }
    sA = cuda_warp_sum(sA);
    sB = cuda_warp_sum(sB);
    if (lane == 0u) {
        outA[(size_t)b * DELTA_VH + vh] = sA;
        outB[(size_t)b * DELTA_VH + vh] = sB;
    }
}

__global__ void cuda_deltanet_conv1d(
    const float *__restrict__ qkv,
    const float *__restrict__ convW,
    float *__restrict__ convState,
    float *__restrict__ outMixed,
    uint32_t B
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DELTA_QKV) return;
    float st[DELTA_CONV];
    for (uint32_t k = 0u; k < DELTA_CONV - 1u; k++) {
        st[k] = convState[(size_t)c * (DELTA_CONV - 1u) + k];
    }
    for (uint32_t b = 0u; b < B; b++) {
        st[DELTA_CONV - 1u] = qkv[(size_t)b * DELTA_QKV + c];
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < DELTA_CONV; k++) {
            acc = fmaf(st[k], convW[(size_t)c * DELTA_CONV + k], acc);
        }
        outMixed[(size_t)b * DELTA_QKV + c] = cuda_silu(acc);
        #pragma unroll
        for (uint32_t k = 0u; k < DELTA_CONV - 1u; k++) st[k] = st[k + 1u];
    }
    for (uint32_t k = 0u; k < DELTA_CONV - 1u; k++) {
        convState[(size_t)c * (DELTA_CONV - 1u) + k] = st[k];
    }
}

__global__ void cuda_deltanet_qk_l2norm(
    const float *__restrict__ mixed,
    float *__restrict__ qn,
    float *__restrict__ kn,
    uint32_t B
) {
    uint32_t kh = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t lane = threadIdx.x & 31u;
    if (kh >= DELTA_KH || b >= B) return;
    const float *qIn = mixed + (size_t)b * DELTA_QKV + kh * DELTA_HD;
    const float *kIn = mixed + (size_t)b * DELTA_QKV + DELTA_KS + kh * DELTA_HD;
    float sq = 0.0f, sk = 0.0f;
    for (uint32_t i = lane; i < DELTA_HD; i += 32u) {
        sq += qIn[i] * qIn[i];
        sk += kIn[i] * kIn[i];
    }
    sq = __shfl_sync(0xffffffffu, cuda_warp_sum(sq), 0);
    sk = __shfl_sync(0xffffffffu, cuda_warp_sum(sk), 0);
    float invQ = rsqrtf(sq + L2_EPS) * rsqrtf((float)DELTA_HD);
    float invK = rsqrtf(sk + L2_EPS);
    float *qOut = qn + (size_t)b * DELTA_KS + kh * DELTA_HD;
    float *kOut = kn + (size_t)b * DELTA_KS + kh * DELTA_HD;
    for (uint32_t i = lane; i < DELTA_HD; i += 32u) {
        qOut[i] = qIn[i] * invQ;
        kOut[i] = kIn[i] * invK;
    }
}

__global__ void cuda_deltanet_chunkwise_wy(
    const float *__restrict__ qn,
    const float *__restrict__ kn,
    const float *__restrict__ mixed,
    const float *__restrict__ zBuf,
    const float *__restrict__ aBuf,
    const float *__restrict__ bBuf,
    const float *__restrict__ expALog,
    const float *__restrict__ dtBias,
    const float *__restrict__ headNorm,
    float *__restrict__ stateM,
    __half *__restrict__ outXT,
    uint32_t B,
    uint32_t stride
) {
    uint32_t vh = blockIdx.x;
    if (vh >= DELTA_VH) return;
    uint32_t kh = vh / DELTA_V_PER_K;
    uint32_t d = threadIdx.x;
    if (d >= DELTA_HD) return;
    float *M = stateM + (size_t)vh * DELTA_HD * DELTA_HD;
    float expA = expALog[vh];
    float dtb = dtBias[vh];
    for (uint32_t b = 0u; b < B; b++) {
        float aVal = aBuf[(size_t)b * DELTA_VH + vh] + dtb;
        float sp = (aVal > 20.0f) ? aVal : log1pf(expf(aVal));
        float decay = expf(-expA * sp);
        float beta = 1.0f / (1.0f + expf(-bBuf[(size_t)b * DELTA_VH + vh]));
        const float *kb = kn + (size_t)b * DELTA_KS + kh * DELTA_HD;
        const float *qb = qn + (size_t)b * DELTA_KS + kh * DELTA_HD;
        float vVal = mixed[(size_t)b * DELTA_QKV + 2u * DELTA_KS + vh * DELTA_HD + d];
        float pred = 0.0f;
        for (uint32_t k = 0u; k < DELTA_HD; k++) {
            float mVal = M[(size_t)k * DELTA_HD + d] * decay;
            M[(size_t)k * DELTA_HD + d] = mVal;
            pred = fmaf(mVal, kb[k], pred);
        }
        float delta = (vVal - pred) * beta;
        float outVal = 0.0f;
        for (uint32_t k = 0u; k < DELTA_HD; k++) {
            float mVal = fmaf(kb[k], delta, M[(size_t)k * DELTA_HD + d]);
            M[(size_t)k * DELTA_HD + d] = mVal;
            outVal = fmaf(mVal, qb[k], outVal);
        }
        __shared__ float sOut[DELTA_HD];
        sOut[d] = outVal;
        __syncthreads();
        float ss = 0.0f;
        for (uint32_t j = 0u; j < DELTA_HD; j++) ss += sOut[j] * sOut[j];
        float normVal = outVal * rsqrtf(ss / (float)DELTA_HD + RMS_EPS) * headNorm[d];
        float zVal = zBuf[(size_t)b * DELTA_VS + vh * DELTA_HD + d];
        outXT[(size_t)(vh * DELTA_HD + d) * stride + b] = __float2half(normVal * cuda_silu(zVal));
        __syncthreads();
    }
}

#endif /* HAS_DELTANET */
#endif /* LLM_INNER_CUDA_DELTANET_KERNELS_CUH */
