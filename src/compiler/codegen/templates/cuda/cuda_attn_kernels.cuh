/* Model-agnostic CUDA Full Attention (GQA + RoPE + optional output gate) kernels. */
#ifndef LLM_INNER_CUDA_ATTN_KERNELS_CUH
#define LLM_INNER_CUDA_ATTN_KERNELS_CUH

__global__ void cuda_attn_prep_kv(
    const float *__restrict__ kRaw,
    const float *__restrict__ vRaw,
    const float *__restrict__ kNorm,
    const float *__restrict__ invFreq,
    __half *__restrict__ kCache,
    __half *__restrict__ vCache,
    uint32_t basePos,
    uint32_t maxCtx,
    uint32_t B
) {
    uint32_t kvh = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (kvh >= ATTN_KVH || b >= B || d >= ATTN_HD) return;
    const float *kSrc = kRaw + (size_t)b * ATTN_KVS + kvh * ATTN_HD;
    const float *vSrc = vRaw + (size_t)b * ATTN_KVS + kvh * ATTN_HD;
    __shared__ float sK[ATTN_HD];
    float kv = kSrc[d];
    sK[d] = kv;
    __syncthreads();
    float ss = 0.0f;
    for (uint32_t i = 0u; i < ATTN_HD; i++) ss += sK[i] * sK[i];
    float kn = kv * rsqrtf(ss / (float)ATTN_HD + RMS_EPS) * kNorm[d];
    sK[d] = kn;
    __syncthreads();
    uint32_t pos = basePos + b;
    float rotK = kn;
    if (d < ROPE_DIM) {
        uint32_t pair = (d < ROPE_HALF) ? (d + ROPE_HALF) : (d - ROPE_HALF);
        float ang = (float)pos * invFreq[d % ROPE_HALF];
        float c = cosf(ang), s = sinf(ang);
        rotK = (d < ROPE_HALF) ? (kn * c - sK[pair] * s) : (kn * c + sK[pair] * s);
    }
    size_t cacheIdx = ((size_t)kvh * maxCtx + pos) * ATTN_HD + d;
    kCache[cacheIdx] = __float2half(rotK);
    vCache[cacheIdx] = __float2half(vSrc[d]);
}

__global__ void cuda_attn_flash_decode(
    const float *__restrict__ qPack,
    const float *__restrict__ aotQNorm,
    const float *__restrict__ invFreq,
    const __half *__restrict__ kCache,
    const __half *__restrict__ vCache,
    __half *__restrict__ outXT,
    uint32_t basePos,
    uint32_t maxCtx,
    uint32_t B,
    uint32_t stride
) {
    uint32_t qh = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (qh >= ATTN_QH || b >= B || d >= ATTN_HD) return;
    uint32_t kvh = qh / ATTN_GRP;
    uint32_t qStride = HAS_ATTN_OUTPUT_GATE ? (2u * ATTN_HD) : ATTN_HD;
    const float *qSrc = qPack + (size_t)b * ATTN_QPACK + (size_t)qh * qStride;

    __shared__ float sQ[ATTN_HD];
    float qv = qSrc[d];
    sQ[d] = qv;
    __syncthreads();
    float ss = 0.0f;
    for (uint32_t i = 0u; i < ATTN_HD; i++) ss += sQ[i] * sQ[i];
    float qn = qv * rsqrtf(ss / (float)ATTN_HD + RMS_EPS) * aotQNorm[d];
    sQ[d] = qn;
    __syncthreads();

    uint32_t pos = basePos + b;
    float rotQ = qn;
    if (d < ROPE_DIM) {
        uint32_t pair = (d < ROPE_HALF) ? (d + ROPE_HALF) : (d - ROPE_HALF);
        float ang = (float)pos * invFreq[d % ROPE_HALF];
        float c = cosf(ang), s = sinf(ang);
        rotQ = (d < ROPE_HALF) ? (qn * c - sQ[pair] * s) : (qn * c + sQ[pair] * s);
    }
    sQ[d] = rotQ;
    __syncthreads();

    float mMax = -1e30f;
    float lSum = 0.0f;
    float acc = 0.0f;
    uint32_t seqLen = pos + 1u;
    for (uint32_t t = 0u; t < seqLen; t++) {
        size_t kvOff = ((size_t)kvh * maxCtx + t) * ATTN_HD;
        float score = 0.0f;
        for (uint32_t i = 0u; i < ATTN_HD; i++) {
            score = fmaf(sQ[i], __half2float(kCache[kvOff + i]), score);
        }
        float mNew = fmaxf(mMax, score);
        float alpha = expf(mMax - mNew);
        float p = expf(score - mNew);
        lSum = lSum * alpha + p;
        acc = acc * alpha + p * __half2float(vCache[kvOff + d]);
        mMax = mNew;
    }
    float outVal = acc / lSum;
#if HAS_ATTN_OUTPUT_GATE
    float gVal = qSrc[ATTN_HD + d];
    outVal *= 1.0f / (1.0f + expf(-gVal));
#endif
    outXT[(size_t)(qh * ATTN_HD + d) * stride + b] = __float2half(outVal);
}

#endif /* LLM_INNER_CUDA_ATTN_KERNELS_CUH */
