// =========================================================================
// 10. FUSED BATCH & TREE FLASH-ATTENTION (2 dispatches per layer for ALL B=1..8!)
// =========================================================================
struct AttnTreeP {
    uint basePos;
    uint maxCtx;
    uint B;
    uint stride;
    uint useM4;
    uint splitPos;     // for MTP alt-branch KV (0 = single cache)
    uint linearCausal; // 1 = linear causal prefill (depth=b, allowed p<=basePos+b, B up to 512!)
    uint pad0;
    uint depth[8];     // RoPE pos = basePos + depth[b]
    uint ancMask[8];   // bit j (0..7) set iff node j is ancestor of b or j == b!
};

kernel void attn_prep_kv_tree(
    device const float *Kraw [[buffer(0)]],   // [B, 1024]
    device const float *Vraw [[buffer(1)]],   // [B, 1024]
    device const float *kNorm [[buffer(2)]],
    constant float     *invFreq [[buffer(3)]],
    device half        *Kcache [[buffer(4)]],
    device half        *Vcache [[buffer(5)]],
    constant AttnTreeP &P [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = kh (0..3), y = b
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sBuf[256], sSum[8];
    uint kh = gid.x, b = gid.y;
    device const float *ks = Kraw + (ulong)b * M_ATTN_KVS + kh * 256u;
    device const float *vs = Vraw + (ulong)b * M_ATTN_KVS + kh * 256u;
    float v = ks[tid];
    float ss = simd_sum(v * v);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);
    sBuf[tid] = v * inv * kNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);
    uint kvSlot  = P.basePos + b;
    ulong dstOff = ((ulong)kh * P.maxCtx + kvSlot) * 256u;
    if (tid < 32u) {
        float ang = float(ropePos) * invFreq[tid];
        float c = cos(ang), sn = sin(ang);
        float L = sBuf[tid], R = sBuf[tid + 32u];
        Kcache[dstOff + tid]       = half(L * c - R * sn);
        Kcache[dstOff + tid + 32u] = half(R * c + L * sn);
    } else if (tid >= 64u) {
        Kcache[dstOff + tid] = half(sBuf[tid]);
    }
    Vcache[dstOff + tid] = half(vs[tid]);
}

kernel void attn_flash_tree(
    device const float *Qpacked [[buffer(0)]], // [B, 12288]
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const half  *Kcache [[buffer(3)]],
    device const half  *Vcache [[buffer(4)]],
    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]
    constant AttnTreeP &P [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = b
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * 512u;
    device const float *gSrc = qSrc + 256u;

    float qv = qSrc[tid];
    float ss = simd_sum(qv * qv);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);
    sQ[tid] = qv * inv * qNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);
    if (tid < 32u) {
        float ang = float(ropePos) * invFreq[tid];
        float c = cos(ang), sn = sin(ang);
        float L = sQ[tid], R = sQ[tid + 32u];
        sQ[tid] = L * c - R * sn;
        sQ[tid + 32u] = R * c + L * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Iterate the node's logical sequence (prefix, then its ancestors by depth) so the
    // tiling, and therefore the summation order, matches a B=1 step at the same position.
    uint nodeDepth = P.linearCausal ? b : P.depth[b];
    uint totalSpan = P.basePos + nodeDepth + 1u;
    uint physOf[8];
    for (uint k = 0u; k < 8u; k++) physOf[k] = k;
    if (P.linearCausal == 0u) {
        uint mask = P.ancMask[b];
        for (uint j = 0u; j < P.B; j++) {
            if (((mask >> j) & 1u) != 0u) physOf[P.depth[j] & 7u] = j;
        }
    }
    ulong kvBase = (ulong)kh * P.maxCtx * 256u;
    const float scale = M_ATTN_INV_SQRT_HD;

    float runMax = -1e30f;
    float runSum = 0.0f;
    float acc = 0.0f;

    for (uint p0 = 0u; p0 < totalSpan; p0 += 64u) {
        uint tLen = min(64u, totalSpan - p0);
        float localMax = -1e30f;
        for (uint j = sg; j < tLen; j += 8u) {
            uint p = p0 + j;
            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];
            device const half *kp = Kcache + kvBase + (ulong)p * 256u;
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * float(kp[d]);
            dotv = simd_sum(dotv) * scale;
            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }
        }
        if (lane == 0u) sMax[sg] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tileMax = -1e30f;
        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];

        float newMax = max(runMax, tileMax);
        // fast_exp_m4(0) != 1, so an unchanged max must not rescale.
        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;
        acc *= rescale;
        runSum *= rescale;
        runMax = newMax;

        if (tid < tLen) {
            float sc = sTileScores[tid];
            sTileScores[tid] = (sc > -1e20f) ? fast_exp_m4(sc - runMax, P.useM4) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tileSum = 0.0f;
        for (uint j = 0u; j < tLen; j++) {
            float w = sTileScores[j];
            uint p = p0 + j;
            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];
            tileSum += w;
            if (w > 0.0f) acc += w * float(Vcache[kvBase + (ulong)p * 256u + tid]);
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
}

kernel void attn_flash_tree_aot(
    device const float *Qpacked [[buffer(0)]], // [B, 12288]
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const half  *Kcache [[buffer(3)]],
    device const half  *Vcache [[buffer(4)]],
    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]
    constant AttnTreeP &P [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = b
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * 512u;
    device const float *gSrc = qSrc + 256u;

    float qv = qSrc[tid];
    float ss = simd_sum(qv * qv);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);
    sQ[tid] = qv * inv * qNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);
    if (tid < 32u) {
        float ang = float(ropePos) * invFreq[tid];
        float c = cos(ang), sn = sin(ang);
        float L = sQ[tid], R = sQ[tid + 32u];
        sQ[tid] = L * c - R * sn;
        sQ[tid + 32u] = R * c + L * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Iterate the node's logical sequence (prefix, then its ancestors by depth) so the
    // tiling, and therefore the summation order, matches a B=1 step at the same position.
    uint nodeDepth = P.linearCausal ? b : P.depth[b];
    uint totalSpan = P.basePos + nodeDepth + 1u;
    uint physOf[8];
    for (uint k = 0u; k < 8u; k++) physOf[k] = k;
    if (P.linearCausal == 0u) {
        uint mask = P.ancMask[b];
        for (uint j = 0u; j < P.B; j++) {
            if (((mask >> j) & 1u) != 0u) physOf[P.depth[j] & 7u] = j;
        }
    }
    ulong kvBase = (ulong)kh * P.maxCtx * 256u;

    float runMax = -1e30f;
    float runSum = 0.0f;
    float acc = 0.0f;

    for (uint p0 = 0u; p0 < totalSpan; p0 += 64u) {
        uint tLen = min(64u, totalSpan - p0);
        float localMax = -1e30f;
        for (uint j = sg; j < tLen; j += 8u) {
            uint p = p0 + j;
            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];
            device const half *kp = Kcache + kvBase + (ulong)p * 256u;
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * float(kp[d]);
            dotv = simd_sum(dotv); // AOT 0-ULP: qNorm pre-scaled by inv_sqrt(headDim)
            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }
        }
        if (lane == 0u) sMax[sg] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tileMax = -1e30f;
        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];

        float newMax = max(runMax, tileMax);
        // fast_exp_m4(0) != 1, so an unchanged max must not rescale.
        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;
        acc *= rescale;
        runSum *= rescale;
        runMax = newMax;

        if (tid < tLen) {
            float sc = sTileScores[tid];
            sTileScores[tid] = (sc > -1e20f) ? fast_exp_m4(sc - runMax, P.useM4) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tileSum = 0.0f;
        for (uint j = 0u; j < tLen; j++) {
            float w = sTileScores[j];
            uint p = p0 + j;
            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];
            tileSum += w;
            if (w > 0.0f) acc += w * float(Vcache[kvBase + (ulong)p * 256u + tid]);
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
}


// 10a. Hardware MMA-Tiled Causal FlashAttention Prefill (BM=16, BN=32, D=256, 128 threads = 4 SGs)!
//      Dispatched ONLY for linearCausal prefill with B >= 16; decode B <= 8 keeps attn_flash_tree untouched!
kernel void attn_flash_prefill_mma(
    device const float *Qpacked [[buffer(0)]], // [B, 12288]
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const half  *Kcache [[buffer(3)]],
    device const half  *Vcache [[buffer(4)]],
    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]
    constant AttnTreeP &P [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = qTile (0..ceil(B/16)-1)
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half  sQ[16 * 256];      //  8,192 B (RMSNorm + RoPE + *0.0625f)
    threadgroup float sKVf[16 * 256];    // 16,384 B (sKV[32*256] half during loop, sO[16*256] float in epilogue)
    threadgroup float sS[16 * 32];       //  2,048 B
    threadgroup half  sP[16 * 32];       //  1,024 B
    threadgroup float sD[2][64];         //    512 B (diagonal 8x8 rescale matrices)
    threadgroup float sInvSum[16];       //     64 B

    threadgroup half  *sKV  = (threadgroup half *)sKVf;
    threadgroup uint4 *sKV4 = (threadgroup uint4 *)sKVf;

    uint qh = gid.x;
    uint q0 = gid.y * 16u;
    uint kh = qh / M_ATTN_GRP;
    ulong kvBase = (ulong)kh * P.maxCtx * 256u;

    // Zero diagonal rescale buffers once (128 threads -> 128 floats)
    ((threadgroup float *)sD)[tid] = 0.0f;

    // Prepare 16 query rows: 4 rows per SG, 0 threadgroup barriers!
    float qn[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; k++) qn[k] = qNorm[lane + k * 32u];
    float invF = invFreq[lane];

    for (uint r = 0u; r < 4u; r++) {
        uint m = sg * 4u + r;
        uint b = q0 + m;
        if (b < P.B) {
            device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * 512u;
            float v[8];
            float ss = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; k++) {
                float x = qSrc[lane + k * 32u];
                v[k] = x;
                ss += x * x;
            }
            ss = simd_sum(ss);
            float inv = rsqrt(ss / 256.0f + M_RMS_EPS);
            float L = v[0] * inv * qn[0];
            float R = v[1] * inv * qn[1];
            float ang = float(P.basePos + b) * invF;
            float c = cos(ang), sn = sin(ang);
            sQ[m * 256u + lane]       = half((L * c - R * sn) * M_ATTN_INV_SQRT_HD);
            sQ[m * 256u + lane + 32u] = half((R * c + L * sn) * M_ATTN_INV_SQRT_HD);
            #pragma unroll
            for (uint k = 2u; k < 8u; k++) {
                sQ[m * 256u + lane + k * 32u] = half(v[k] * inv * qn[k] * M_ATTN_INV_SQRT_HD);
            }
        } else {
            #pragma unroll
            for (uint k = 0u; k < 8u; k++) sQ[m * 256u + lane + k * 32u] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 oAcc0[8], oAcc1[8];
    #pragma unroll
    for (uint c = 0u; c < 8u; c++) {
        oAcc0[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        oAcc1[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float runMax[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    float runSum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    uint maxB = (q0 + 15u < P.B) ? (q0 + 15u) : (P.B - 1u);
    uint totalSpan = P.basePos + maxB + 1u;
    uint nOff = sg * 8u;
    uint dOff = sg * 64u;

    for (uint p0 = 0u; p0 < totalSpan; p0 += 32u) {
        uint tLen = min(32u, totalSpan - p0);

        // Phase A1: Coalesced load K[p0..p0+31, 0..255] -> sKV (8 uint4s/thread)
        #pragma unroll
        for (uint t = 0u; t < 8u; t++) {
            uint idx = tid + t * 128u;
            uint j = idx >> 5;
            uint d8 = idx & 31u;
            sKV4[idx] = (j < tLen)
                ? ((device const uint4 *)(Kcache + kvBase + (ulong)(p0 + j) * 256u))[d8]
                : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase A2: S[16, 32] = sQ[16, 256] @ sKV[32, 256]^T via hardware MMA
        simdgroup_float8x8 sAcc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 sAcc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint d = 0u; d < 256u; d += 8u) {
            simdgroup_half8x8 q0m, q1m, km;
            simdgroup_load(q0m, sQ + d, 256);
            simdgroup_load(q1m, sQ + 8u * 256u + d, 256);
            simdgroup_load(km,  sKV + nOff * 256u + d, 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(sAcc0, q0m, km, sAcc0);
            simdgroup_multiply_accumulate(sAcc1, q1m, km, sAcc1);
        }
        simdgroup_store(sAcc0, sS + nOff, 32);
        simdgroup_store(sAcc1, sS + 8u * 32u + nOff, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: Causal mask + online softmax (4 rows/SG, 32 lanes = 32 keys)
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            uint m = sg * 4u + r;
            uint b = q0 + m;
            bool valid = (b < P.B) && (lane < tLen) && ((p0 + lane) <= (P.basePos + b));
            float sc = valid ? sS[m * 32u + lane] : -1e30f;
            float tileMax = simd_max(sc);
            float newMax = max(runMax[r], tileMax);
            float rescale = (runSum[r] > 0.0f)
                ? ((newMax == runMax[r]) ? 1.0f : fast_exp_m4(runMax[r] - newMax, P.useM4))
                : 0.0f;
            float w = (valid && sc > -1e20f) ? fast_exp_m4(sc - newMax, P.useM4) : 0.0f;
            float tileSum = simd_sum(w);
            runSum[r] = runSum[r] * rescale + tileSum;
            runMax[r] = newMax;
            sP[m * 32u + lane] = half(w);
            if (lane == 0u) {
                uint hIdx = m >> 3;
                uint lRow = m & 7u;
                sD[hIdx][lRow * 8u + lRow] = rescale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase C: Load V[p0..p0+31, 0..255] -> sKV while rescaling oAcc
        #pragma unroll
        for (uint t = 0u; t < 8u; t++) {
            uint idx = tid + t * 128u;
            uint j = idx >> 5;
            uint d8 = idx & 31u;
            sKV4[idx] = (j < tLen)
                ? ((device const uint4 *)(Vcache + kvBase + (ulong)(p0 + j) * 256u))[d8]
                : uint4(0u);
        }
        if (p0 > 0u) {
            simdgroup_float8x8 d0, d1;
            simdgroup_load(d0, sD[0], 8);
            simdgroup_load(d1, sD[1], 8);
            #pragma unroll
            for (uint c = 0u; c < 8u; c++) {
                simdgroup_multiply(oAcc0[c], d0, oAcc0[c]);
                simdgroup_multiply(oAcc1[c], d1, oAcc1[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // oAcc += sP[16, 32] @ sKV[32, 256] via hardware MMA
        #pragma unroll
        for (uint j = 0u; j < 32u; j += 8u) {
            simdgroup_half8x8 p0m, p1m;
            simdgroup_load(p0m, sP + j, 32);
            simdgroup_load(p1m, sP + 8u * 32u + j, 32);
            #pragma unroll
            for (uint c = 0u; c < 8u; c++) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, sKV + j * 256u + dOff + c * 8u, 256);
                simdgroup_multiply_accumulate(oAcc0[c], p0m, vm, oAcc0[c]);
                simdgroup_multiply_accumulate(oAcc1[c], p1m, vm, oAcc1[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: store sInvSum + oAcc -> sKVf (float sO[16*256]) and apply SiLU-sigmoid gate
    if (lane == 0u) {
        #pragma unroll
        for (uint r = 0u; r < 4u; r++) {
            uint m = sg * 4u + r;
            sInvSum[m] = (runSum[r] > 0.0f) ? (1.0f / runSum[r]) : 0.0f;
        }
    }
    #pragma unroll
    for (uint c = 0u; c < 8u; c++) {
        simdgroup_store(oAcc0[c], sKVf + dOff + c * 8u, 256);
        simdgroup_store(oAcc1[c], sKVf + 8u * 256u + dOff + c * 8u, 256);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced write to Oxt[(qh * 256 + d) * stride + b]
    uint m = tid & 15u;
    uint dStep = tid >> 4;
    uint b = q0 + m;
    if (b < P.B) {
        float invS = sInvSum[m];
        device const float *gSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * 512u + 256u;
        for (uint dBase = 0u; dBase < 256u; dBase += 8u) {
            uint d = dBase + dStep;
            Oxt[(ulong)(qh * 256u + d) * P.stride + b] =
                half((sKVf[m * 256u + d] * invS) * fast_sig(gSrc[d], P.useM4));
        }
    }
}

// 10b. MTP Dual-Track KV Prep & Flash (b=0 -> KcacheMain, b=1 -> KcacheAlt reading prefix < splitPos from Main!)
kernel void attn_prep_kv_mtp2(
    device const float *Kraw [[buffer(0)]],
    device const float *Vraw [[buffer(1)]],
    device const float *kNorm [[buffer(2)]],
    constant float     *invFreq [[buffer(3)]],
    device half        *Kmain [[buffer(4)]],
    device half        *Vmain [[buffer(5)]],
    device half        *Kalt [[buffer(6)]],
    device half        *Valt [[buffer(7)]],
    constant AttnTreeP &P [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sBuf[256], sSum[8];
    uint kh = gid.x, b = gid.y;
    device const float *ks = Kraw + (ulong)b * M_ATTN_KVS + kh * 256u;
    device const float *vs = Vraw + (ulong)b * M_ATTN_KVS + kh * 256u;
    float v = ks[tid];
    float ss = simd_sum(v * v);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);
    sBuf[tid] = v * inv * kNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = P.basePos;
    device half *Kc = (b == 0u) ? Kmain : Kalt;
    device half *Vc = (b == 0u) ? Vmain : Valt;
    ulong dstOff = ((ulong)kh * P.maxCtx + pos) * 256u;
    if (tid < 32u) {
        float ang = float(pos) * invFreq[tid];
        float c = cos(ang), sn = sin(ang);
        float L = sBuf[tid], R = sBuf[tid + 32u];
        Kc[dstOff + tid]       = half(L * c - R * sn);
        Kc[dstOff + tid + 32u] = half(R * c + L * sn);
    } else if (tid >= 64u) {
        Kc[dstOff + tid] = half(sBuf[tid]);
    }
    Vc[dstOff + tid] = half(vs[tid]);
}

kernel void attn_flash_mtp2(
    device const float *Qpacked [[buffer(0)]],
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const half  *Kmain [[buffer(3)]],
    device const half  *Vmain [[buffer(4)]],
    device const half  *Kalt [[buffer(5)]],
    device const half  *Valt [[buffer(6)]],
    device half        *Oxt [[buffer(7)]],
    constant AttnTreeP &P [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * 512u;
    device const float *gSrc = qSrc + 256u;

    float qv = qSrc[tid];
    float ss = simd_sum(qv * qv);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);
    sQ[tid] = qv * inv * qNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = P.basePos;
    if (tid < 32u) {
        float ang = float(pos) * invFreq[tid];
        float c = cos(ang), sn = sin(ang);
        float L = sQ[tid], R = sQ[tid + 32u];
        sQ[tid] = L * c - R * sn;
        sQ[tid + 32u] = R * c + L * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint seqLen = pos + 1u;
    ulong kvBase = (ulong)kh * P.maxCtx * 256u;
    const float scale = M_ATTN_INV_SQRT_HD;

    float runMax = -1e30f;
    float runSum = 0.0f;
    float acc = 0.0f;

    for (uint p0 = 0u; p0 < seqLen; p0 += 64u) {
        uint tLen = min(64u, seqLen - p0);
        float localMax = -1e30f;
        for (uint j = sg; j < tLen; j += 8u) {
            uint p = p0 + j;
            device const half *Kc = (b == 1u && p >= P.splitPos) ? Kalt : Kmain;
            device const half *kp = Kc + kvBase + (ulong)p * 256u;
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * float(kp[d]);
            dotv = simd_sum(dotv) * scale;
            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }
        }
        if (lane == 0u) sMax[sg] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tileMax = -1e30f;
        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];

        float newMax = max(runMax, tileMax);
        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;
        acc *= rescale;
        runSum *= rescale;
        runMax = newMax;

        if (tid < tLen) {
            sTileScores[tid] = fast_exp_m4(sTileScores[tid] - runMax, P.useM4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tileSum = 0.0f;
        for (uint j = 0u; j < tLen; j++) {
            uint p = p0 + j;
            float w = sTileScores[j];
            tileSum += w;
            device const half *Vc = (b == 1u && p >= P.splitPos) ? Valt : Vmain;
            acc += w * float(Vc[kvBase + (ulong)p * 256u + tid]);
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
}

kernel void attn_flash_mtp2_aot(
    device const float *Qpacked [[buffer(0)]],
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const half  *Kmain [[buffer(3)]],
    device const half  *Vmain [[buffer(4)]],
    device const half  *Kalt [[buffer(5)]],
    device const half  *Valt [[buffer(6)]],
    device half        *Oxt [[buffer(7)]],
    constant AttnTreeP &P [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * 512u;
    device const float *gSrc = qSrc + 256u;

    float qv = qSrc[tid];
    float ss = simd_sum(qv * qv);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float inv = rsqrt(tot / 256.0f + M_RMS_EPS);
    sQ[tid] = qv * inv * qNorm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = P.basePos;
    if (tid < 32u) {
        float ang = float(pos) * invFreq[tid];
        float c = cos(ang), sn = sin(ang);
        float L = sQ[tid], R = sQ[tid + 32u];
        sQ[tid] = L * c - R * sn;
        sQ[tid + 32u] = R * c + L * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint seqLen = pos + 1u;
    ulong kvBase = (ulong)kh * P.maxCtx * 256u;

    float runMax = -1e30f;
    float runSum = 0.0f;
    float acc = 0.0f;

    for (uint p0 = 0u; p0 < seqLen; p0 += 64u) {
        uint tLen = min(64u, seqLen - p0);
        float localMax = -1e30f;
        for (uint j = sg; j < tLen; j += 8u) {
            uint p = p0 + j;
            device const half *Kc = (b == 1u && p >= P.splitPos) ? Kalt : Kmain;
            device const half *kp = Kc + kvBase + (ulong)p * 256u;
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * float(kp[d]);
            dotv = simd_sum(dotv); // AOT 0-ULP: qNorm pre-scaled by inv_sqrt(headDim)
            if (lane == 0u) { sTileScores[j] = dotv; if (dotv > localMax) localMax = dotv; }
        }
        if (lane == 0u) sMax[sg] = localMax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tileMax = -1e30f;
        for (uint k = 0u; k < 8u; k++) if (sMax[k] > tileMax) tileMax = sMax[k];

        float newMax = max(runMax, tileMax);
        float rescale = (runSum > 0.0f) ? ((newMax == runMax) ? 1.0f : fast_exp_m4(runMax - newMax, P.useM4)) : 0.0f;
        acc *= rescale;
        runSum *= rescale;
        runMax = newMax;

        if (tid < tLen) {
            sTileScores[tid] = fast_exp_m4(sTileScores[tid] - runMax, P.useM4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tileSum = 0.0f;
        for (uint j = 0u; j < tLen; j++) {
            uint p = p0 + j;
            float w = sTileScores[j];
            tileSum += w;
            device const half *Vc = (b == 1u && p >= P.splitPos) ? Valt : Vmain;
            acc += w * float(Vc[kvBase + (ulong)p * 256u + tid]);
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
}
