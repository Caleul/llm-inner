// =========================================================================
// 10. FUSED BATCH & TREE FLASH-ATTENTION (2 dispatches per layer for ALL B=1..8!)
// =========================================================================
/* Qwen packs the attention output gate next to each head; Llama has Q only. */
#if M_ATTN_OUTPUT_GATE
#define ATTN_Q_HEAD_STRIDE 512u
#else
#define ATTN_Q_HEAD_STRIDE 256u
#endif

/* F6-T05: live KV element type. INT8 builds store one byte plus a per-(kv head, position)
 * float scale in KScale/VScale; FP16 builds ignore the scale pointers. */
#if M_KV_INT8
typedef char kv_t;
#define KV_LD(base, off, sc) (float((base)[off]) * (sc))
#define KV_SC(scale, khv, pv, maxc) ((scale)[(ulong)(khv) * (maxc) + (pv)])
#define KV_ST(base, off, sc, val) ((base)[off] = (kv_t)max(-127.0f, min(127.0f, rint((val) / (sc)))))
#else
typedef half kv_t;
#define KV_LD(base, off, sc) float((base)[off])
#define KV_SC(scale, khv, pv, maxc) 1.0f
#define KV_ST(base, off, sc, val) ((base)[off] = half(val))
#endif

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
    device kv_t        *Kcache [[buffer(4)]],
    device kv_t        *Vcache [[buffer(5)]],
    constant AttnTreeP &P [[buffer(6)]],
    device const float *ropeTab [[buffer(7)]],
    device float       *KScale [[buffer(8)]],
    device float       *VScale [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = kh (0..3), y = b
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sBuf[256], sSum[8];
    threadgroup float sAmaxK[8], sAmaxV[8], sScale[2];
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
#if M_KV_INT8
    float kf;
    if (tid < 32u) {
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = ropePos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(ropePos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
        kf = sBuf[tid] * c - sBuf[tid + 32u] * sn;
    } else if (tid < 64u) {
        uint d = tid - 32u;
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = ropePos * 32u + d;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(ropePos) * invFreq[d];
            c = cos(ang); sn = sin(ang);
        }
        kf = sBuf[tid] * c + sBuf[tid - 32u] * sn;
    } else {
        kf = sBuf[tid];
    }
    float vf = vs[tid];
    float ak = simd_max(fabs(kf));
    float av = simd_max(fabs(vf));
    if (lane == 0u) { sAmaxK[sg] = ak; sAmaxV[sg] = av; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mk = 0.0f, mv = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            if (sAmaxK[k] > mk) mk = sAmaxK[k];
            if (sAmaxV[k] > mv) mv = sAmaxV[k];
        }
        sScale[0] = max(mk / 127.0f, 1e-9f);
        sScale[1] = max(mv / 127.0f, 1e-9f);
        KScale[(ulong)kh * P.maxCtx + kvSlot] = sScale[0];
        VScale[(ulong)kh * P.maxCtx + kvSlot] = sScale[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    KV_ST(Kcache, dstOff + tid, sScale[0], kf);
    KV_ST(Vcache, dstOff + tid, sScale[1], vf);
#else
    if (tid < 32u) {
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = ropePos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(ropePos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
        float L = sBuf[tid], R = sBuf[tid + 32u];
        Kcache[dstOff + tid]       = half(L * c - R * sn);
        Kcache[dstOff + tid + 32u] = half(R * c + L * sn);
    } else if (tid >= 64u) {
        Kcache[dstOff + tid] = half(sBuf[tid]);
    }
    Vcache[dstOff + tid] = half(vs[tid]);
    (void)sAmaxK; (void)sAmaxV; (void)sScale;
#endif
}

kernel void attn_flash_tree(
    device const float *Qpacked [[buffer(0)]], // [B, 12288]
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const kv_t  *Kcache [[buffer(3)]],
    device const kv_t  *Vcache [[buffer(4)]],
    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]
    constant AttnTreeP &P [[buffer(6)]],
    device const float *ropeTab [[buffer(7)]],
    device const float *KScale [[buffer(8)]],
    device const float *VScale [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = b
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;
#if M_ATTN_OUTPUT_GATE
    device const float *gSrc = qSrc + 256u;
#endif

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
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = ropePos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(ropePos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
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
            device const kv_t *kp = Kcache + kvBase + (ulong)p * 256u;
            float ksc = KV_SC(KScale, kh, p, P.maxCtx);
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);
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
            if (w > 0.0f) acc += w * KV_LD(Vcache, kvBase + (ulong)p * 256u + tid, KV_SC(VScale, kh, p, P.maxCtx));
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
#if M_ATTN_OUTPUT_GATE
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
#else
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);
#endif
}

kernel void attn_flash_tree_aot(
    device const float *Qpacked [[buffer(0)]], // [B, 12288]
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const kv_t  *Kcache [[buffer(3)]],
    device const kv_t  *Vcache [[buffer(4)]],
    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]
    constant AttnTreeP &P [[buffer(6)]],
    device const float *ropeTab [[buffer(7)]],
    device const float *KScale [[buffer(8)]],
    device const float *VScale [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = qh (0..23), y = b
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;
#if M_ATTN_OUTPUT_GATE
    device const float *gSrc = qSrc + 256u;
#endif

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
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = ropePos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(ropePos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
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
            device const kv_t *kp = Kcache + kvBase + (ulong)p * 256u;
            float ksc = KV_SC(KScale, kh, p, P.maxCtx);
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);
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
            if (w > 0.0f) acc += w * KV_LD(Vcache, kvBase + (ulong)p * 256u + tid, KV_SC(VScale, kh, p, P.maxCtx));
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
#if M_ATTN_OUTPUT_GATE
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
#else
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);
#endif
}


// 10a. Hardware MMA-Tiled Causal FlashAttention Prefill (BM=16, BN=32, D=256, 128 threads = 4 SGs)!
//      Dispatched ONLY for linearCausal prefill with B >= 16; decode B <= 8 keeps attn_flash_tree untouched!
kernel void attn_flash_prefill_mma(
    device const float *Qpacked [[buffer(0)]], // [B, 12288]
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const kv_t  *Kcache [[buffer(3)]],
    device const kv_t  *Vcache [[buffer(4)]],
    device half        *Oxt [[buffer(5)]],     // XT[6144, stride]
    constant AttnTreeP &P [[buffer(6)]],
    device const float *ropeTab [[buffer(7)]],
    device const float *KScale [[buffer(8)]],
    device const float *VScale [[buffer(9)]],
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
            device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;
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
            float c, sn;
            if (P.pad0 != 0u) {
                uint to = (P.basePos + b) * 32u + lane;
                c = ropeTab[to];
                sn = ropeTab[P.maxCtx * 32u + to];
            } else {
                float ang = float(P.basePos + b) * invF;
                c = cos(ang); sn = sin(ang);
            }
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
#if M_KV_INT8
        #pragma unroll
        for (uint t = 0u; t < 4u; t++) {
            uint idx = tid + t * 128u;
            uint j = idx >> 4;
            uint d16 = idx & 15u;
            uint4 pk = (j < tLen)
                ? ((device const uint4 *)(Kcache + kvBase + (ulong)(p0 + j) * 256u))[d16]
                : uint4(0u);
            half hsc = half((j < tLen) ? KV_SC(KScale, kh, p0 + j, P.maxCtx) : 0.0f);
            threadgroup half4 *dst = (threadgroup half4 *)(sKV + (ulong)j * 256u + d16 * 16u);
            dst[0] = half4(as_type<char4>(pk.x)) * hsc;
            dst[1] = half4(as_type<char4>(pk.y)) * hsc;
            dst[2] = half4(as_type<char4>(pk.z)) * hsc;
            dst[3] = half4(as_type<char4>(pk.w)) * hsc;
        }
#else
        #pragma unroll
        for (uint t = 0u; t < 8u; t++) {
            uint idx = tid + t * 128u;
            uint j = idx >> 5;
            uint d8 = idx & 31u;
            sKV4[idx] = (j < tLen)
                ? ((device const uint4 *)(Kcache + kvBase + (ulong)(p0 + j) * 256u))[d8]
                : uint4(0u);
        }
#endif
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
#if M_KV_INT8
        #pragma unroll
        for (uint t = 0u; t < 4u; t++) {
            uint idx = tid + t * 128u;
            uint j = idx >> 4;
            uint d16 = idx & 15u;
            uint4 pv = (j < tLen)
                ? ((device const uint4 *)(Vcache + kvBase + (ulong)(p0 + j) * 256u))[d16]
                : uint4(0u);
            half hsc = half((j < tLen) ? KV_SC(VScale, kh, p0 + j, P.maxCtx) : 0.0f);
            threadgroup half4 *dst = (threadgroup half4 *)(sKV + (ulong)j * 256u + d16 * 16u);
            dst[0] = half4(as_type<char4>(pv.x)) * hsc;
            dst[1] = half4(as_type<char4>(pv.y)) * hsc;
            dst[2] = half4(as_type<char4>(pv.z)) * hsc;
            dst[3] = half4(as_type<char4>(pv.w)) * hsc;
        }
#else
        #pragma unroll
        for (uint t = 0u; t < 8u; t++) {
            uint idx = tid + t * 128u;
            uint j = idx >> 5;
            uint d8 = idx & 31u;
            sKV4[idx] = (j < tLen)
                ? ((device const uint4 *)(Vcache + kvBase + (ulong)(p0 + j) * 256u))[d8]
                : uint4(0u);
        }
#endif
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
#if M_ATTN_OUTPUT_GATE
        device const float *gSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE + 256u;
#endif
        for (uint dBase = 0u; dBase < 256u; dBase += 8u) {
            uint d = dBase + dStep;
#if M_ATTN_OUTPUT_GATE
            Oxt[(ulong)(qh * 256u + d) * P.stride + b] =
                half((sKVf[m * 256u + d] * invS) * fast_sig(gSrc[d], P.useM4));
#else
            Oxt[(ulong)(qh * 256u + d) * P.stride + b] = half(sKVf[m * 256u + d] * invS);
#endif
        }
    }
}

// 10c. GQA-fused + FlashDecoding split-K decode attention (F5-T03 prototype).
//      One TG handles two query heads that share a KV head, plus one contiguous slice of the
//      logical key span. Partial online-softmax states go to Partials and are merged by
//      attn_flash_merge_gqa2. Requires M_ATTN_GRP even (checked on the host).
struct AttnSplitP {
    uint basePos, maxCtx, B, stride;
    uint useM4, splitPos, linearCausal, pad0;
    uint depth[8];
    uint ancMask[8];
    uint split;   // number of splits (1..8)
    uint flags;   // bit0 = AOT qNorm (pre-scaled by inv_sqrt(headDim))
};

#define ATTN_SPLIT_STRIDE 516u /* m0, l0, m1, l1, o0[256], o1[256] */

kernel void attn_flash_tree_gqa2_split(
    device const float *Qpacked [[buffer(0)]],
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const kv_t  *Kcache [[buffer(3)]],
    device const kv_t  *Vcache [[buffer(4)]],
    device float       *Partials [[buffer(5)]],
    constant AttnSplitP &P [[buffer(6)]],
    device const float *ropeTab [[buffer(7)]],
    device const float *KScale [[buffer(8)]],
    device const float *VScale [[buffer(9)]],
    uint3 gid [[threadgroup_position_in_grid]], // x = pair, y = b, z = split
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ0[256], sQ1[256], sQn[256];
    threadgroup float sSum[16], sMax0[8], sMax1[8];
    threadgroup float sSc0[64], sSc1[64];
    uint pair = gid.x, b = gid.y, sp = gid.z;
    uint qh0 = pair * 2u;
    uint kh = qh0 / M_ATTN_GRP;
    device const float *qSrc0 = Qpacked + (ulong)b * M_ATTN_QPACK + qh0 * ATTN_Q_HEAD_STRIDE;
    device const float *qSrc1 = qSrc0 + ATTN_Q_HEAD_STRIDE;

    sQn[tid] = qNorm[tid];
    float qv0 = qSrc0[tid], qv1 = qSrc1[tid];
    float ss0 = simd_sum(qv0 * qv0), ss1 = simd_sum(qv1 * qv1);
    if (lane == 0u) { sSum[sg] = ss0; sSum[8u + sg] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot0 = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
    float tot1 = sSum[8]+sSum[9]+sSum[10]+sSum[11]+sSum[12]+sSum[13]+sSum[14]+sSum[15];
    float inv0 = rsqrt(tot0 / 256.0f + M_RMS_EPS);
    float inv1 = rsqrt(tot1 / 256.0f + M_RMS_EPS);
    sQ0[tid] = qv0 * inv0 * sQn[tid];
    sQ1[tid] = qv1 * inv1 * sQn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ropePos = P.basePos + (P.linearCausal ? b : P.depth[b]);
    if (tid < 32u) {
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = ropePos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(ropePos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
        float L0 = sQ0[tid], R0 = sQ0[tid + 32u];
        sQ0[tid] = L0 * c - R0 * sn;
        sQ0[tid + 32u] = R0 * c + L0 * sn;
        float L1 = sQ1[tid], R1 = sQ1[tid + 32u];
        sQ1[tid] = L1 * c - R1 * sn;
        sQ1[tid + 32u] = R1 * c + L1 * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    const bool aot = (P.flags & 1u) != 0u;

    // Split the tile range; empty splits still publish a neutral state for the merge.
    uint tileCount = (totalSpan + 63u) / 64u;
    uint tilesPer = (tileCount + P.split - 1u) / P.split;
    uint t0 = sp * tilesPer;
    uint t1 = min(tileCount, t0 + tilesPer);

    float runMax0 = -1e30f, runMax1 = -1e30f;
    float runSum0 = 0.0f, runSum1 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint t = t0; t < t1; t++) {
        uint p0 = t * 64u;
        uint tLen = min(64u, totalSpan - p0);
        float localMax0 = -1e30f, localMax1 = -1e30f;
        for (uint j = sg; j < tLen; j += 8u) {
            uint p = p0 + j;
            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];
            device const kv_t *kp = Kcache + kvBase + (ulong)p * 256u;
            float ksc = KV_SC(KScale, kh, p, P.maxCtx);
            float d0 = 0.0f, d1 = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) {
                float kv = KV_LD(kp, d, ksc);
                d0 += sQ0[d] * kv;
                d1 += sQ1[d] * kv;
            }
            d0 = simd_sum(d0);
            d1 = simd_sum(d1);
            if (!aot) { d0 *= M_ATTN_INV_SQRT_HD; d1 *= M_ATTN_INV_SQRT_HD; }
            if (lane == 0u) {
                sSc0[j] = d0; sSc1[j] = d1;
                if (d0 > localMax0) localMax0 = d0;
                if (d1 > localMax1) localMax1 = d1;
            }
        }
        if (lane == 0u) { sMax0[sg] = localMax0; sMax1[sg] = localMax1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tileMax0 = -1e30f, tileMax1 = -1e30f;
        for (uint k = 0u; k < 8u; k++) {
            if (sMax0[k] > tileMax0) tileMax0 = sMax0[k];
            if (sMax1[k] > tileMax1) tileMax1 = sMax1[k];
        }

        float newMax0 = max(runMax0, tileMax0);
        float newMax1 = max(runMax1, tileMax1);
        float rescale0 = (runSum0 > 0.0f) ? ((newMax0 == runMax0) ? 1.0f : fast_exp_m4(runMax0 - newMax0, P.useM4)) : 0.0f;
        float rescale1 = (runSum1 > 0.0f) ? ((newMax1 == runMax1) ? 1.0f : fast_exp_m4(runMax1 - newMax1, P.useM4)) : 0.0f;
        acc0 *= rescale0; runSum0 *= rescale0; runMax0 = newMax0;
        acc1 *= rescale1; runSum1 *= rescale1; runMax1 = newMax1;

        if (tid < tLen) {
            float sc0 = sSc0[tid], sc1 = sSc1[tid];
            sSc0[tid] = (sc0 > -1e20f) ? fast_exp_m4(sc0 - runMax0, P.useM4) : 0.0f;
            sSc1[tid] = (sc1 > -1e20f) ? fast_exp_m4(sc1 - runMax1, P.useM4) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tileSum0 = 0.0f, tileSum1 = 0.0f;
        for (uint j = 0u; j < tLen; j++) {
            float w0 = sSc0[j], w1 = sSc1[j];
            uint p = p0 + j;
            if (P.linearCausal == 0u && p >= P.basePos) p = P.basePos + physOf[p - P.basePos];
            tileSum0 += w0; tileSum1 += w1;
            if (w0 > 0.0f || w1 > 0.0f) {
                float v = KV_LD(Vcache, kvBase + (ulong)p * 256u + tid, KV_SC(VScale, kh, p, P.maxCtx));
                if (w0 > 0.0f) acc0 += w0 * v;
                if (w1 > 0.0f) acc1 += w1 * v;
            }
        }
        runSum0 += tileSum0;
        runSum1 += tileSum1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst = Partials + (((ulong)pair * P.B + b) * P.split + sp) * ATTN_SPLIT_STRIDE;
    if (tid == 0u) { dst[0] = runMax0; dst[1] = runSum0; dst[2] = runMax1; dst[3] = runSum1; }
    dst[4u + tid] = acc0;
    dst[4u + 256u + tid] = acc1;
}

kernel void attn_flash_merge_gqa2(
    device const float *Qpacked [[buffer(0)]],
    device const float *Partials [[buffer(1)]],
    device half        *Oxt [[buffer(2)]],
    constant AttnSplitP &P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = pair, y = b
    uint tid [[thread_index_in_threadgroup]]
) {
    uint pair = gid.x, b = gid.y;
    uint qh0 = pair * 2u;
    device const float *base = Partials + (((ulong)pair * P.B + b) * P.split) * ATTN_SPLIT_STRIDE;
    uint best0 = 0u, best1 = 0u;
    float m0 = -1e30f, m1 = -1e30f;
    for (uint s = 0u; s < P.split; s++) {
        device const float *p = base + s * ATTN_SPLIT_STRIDE;
        if (p[0] > m0) { m0 = p[0]; best0 = s; }
        if (p[2] > m1) { m1 = p[2]; best1 = s; }
    }
    float l0 = 0.0f, l1 = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (uint s = 0u; s < P.split; s++) {
        device const float *p = base + s * ATTN_SPLIT_STRIDE;
        float w0 = (s == best0) ? 1.0f : fast_exp_m4(p[0] - m0, P.useM4);
        float w1 = (s == best1) ? 1.0f : fast_exp_m4(p[2] - m1, P.useM4);
        if (p[1] > 0.0f) { l0 += p[1] * w0; o0 += p[4u + tid] * w0; }
        if (p[3] > 0.0f) { l1 += p[3] * w1; o1 += p[4u + 256u + tid] * w1; }
    }
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
#if M_ATTN_OUTPUT_GATE
    device const float *g0 = Qpacked + (ulong)b * M_ATTN_QPACK + qh0 * ATTN_Q_HEAD_STRIDE + 256u;
    device const float *g1 = g0 + ATTN_Q_HEAD_STRIDE;
    Oxt[(ulong)(qh0 * 256u + tid) * P.stride + b] = half((o0 * inv0) * fast_sig(g0[tid], P.useM4));
    Oxt[(ulong)((qh0 + 1u) * 256u + tid) * P.stride + b] = half((o1 * inv1) * fast_sig(g1[tid], P.useM4));
#else
    Oxt[(ulong)(qh0 * 256u + tid) * P.stride + b] = half(o0 * inv0);
    Oxt[(ulong)((qh0 + 1u) * 256u + tid) * P.stride + b] = half(o1 * inv1);
#endif
}


// 10b. MTP Dual-Track KV Prep & Flash (b=0 -> KcacheMain, b=1 -> KcacheAlt reading prefix < splitPos from Main!)
kernel void attn_prep_kv_mtp2(
    device const float *Kraw [[buffer(0)]],
    device const float *Vraw [[buffer(1)]],
    device const float *kNorm [[buffer(2)]],
    constant float     *invFreq [[buffer(3)]],
    device kv_t        *Kmain [[buffer(4)]],
    device kv_t        *Vmain [[buffer(5)]],
    device kv_t        *Kalt [[buffer(6)]],
    device kv_t        *Valt [[buffer(7)]],
    constant AttnTreeP &P [[buffer(8)]],
    device const float *ropeTab [[buffer(9)]],
    device float       *KScaleMain [[buffer(10)]],
    device float       *VScaleMain [[buffer(11)]],
    device float       *KScaleAlt [[buffer(12)]],
    device float       *VScaleAlt [[buffer(13)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sBuf[256], sSum[8];
    threadgroup float sAmaxK[8], sAmaxV[8], sScale[2];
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
    device kv_t *Kc = (b == 0u) ? Kmain : Kalt;
    device kv_t *Vc = (b == 0u) ? Vmain : Valt;
    ulong dstOff = ((ulong)kh * P.maxCtx + pos) * 256u;
#if M_KV_INT8
    float kf;
    if (tid < 32u) {
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = pos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(pos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
        kf = sBuf[tid] * c - sBuf[tid + 32u] * sn;
    } else if (tid < 64u) {
        uint d = tid - 32u;
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = pos * 32u + d;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(pos) * invFreq[d];
            c = cos(ang); sn = sin(ang);
        }
        kf = sBuf[tid] * c + sBuf[tid - 32u] * sn;
    } else {
        kf = sBuf[tid];
    }
    float vf = vs[tid];
    float ak = simd_max(fabs(kf));
    float av = simd_max(fabs(vf));
    if (lane == 0u) { sAmaxK[sg] = ak; sAmaxV[sg] = av; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mk = 0.0f, mv = 0.0f;
        for (uint k = 0u; k < 8u; k++) {
            if (sAmaxK[k] > mk) mk = sAmaxK[k];
            if (sAmaxV[k] > mv) mv = sAmaxV[k];
        }
        sScale[0] = max(mk / 127.0f, 1e-9f);
        sScale[1] = max(mv / 127.0f, 1e-9f);
        device float *ksc = (b == 0u) ? KScaleMain : KScaleAlt;
        device float *vsc = (b == 0u) ? VScaleMain : VScaleAlt;
        ksc[(ulong)kh * P.maxCtx + pos] = sScale[0];
        vsc[(ulong)kh * P.maxCtx + pos] = sScale[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    KV_ST(Kc, dstOff + tid, sScale[0], kf);
    KV_ST(Vc, dstOff + tid, sScale[1], vf);
#else
    if (tid < 32u) {
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = pos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(pos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
        float L = sBuf[tid], R = sBuf[tid + 32u];
        Kc[dstOff + tid]       = half(L * c - R * sn);
        Kc[dstOff + tid + 32u] = half(R * c + L * sn);
    } else if (tid >= 64u) {
        Kc[dstOff + tid] = half(sBuf[tid]);
    }
    Vc[dstOff + tid] = half(vs[tid]);
    (void)sAmaxK; (void)sAmaxV; (void)sScale;
#endif
}

kernel void attn_flash_mtp2(
    device const float *Qpacked [[buffer(0)]],
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const kv_t  *Kmain [[buffer(3)]],
    device const kv_t  *Vmain [[buffer(4)]],
    device const kv_t  *Kalt [[buffer(5)]],
    device const kv_t  *Valt [[buffer(6)]],
    device half        *Oxt [[buffer(7)]],
    constant AttnTreeP &P [[buffer(8)]],
    device const float *ropeTab [[buffer(9)]],
    device const float *KScaleMain [[buffer(10)]],
    device const float *VScaleMain [[buffer(11)]],
    device const float *KScaleAlt [[buffer(12)]],
    device const float *VScaleAlt [[buffer(13)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;
#if M_ATTN_OUTPUT_GATE
    device const float *gSrc = qSrc + 256u;
#endif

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
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = pos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(pos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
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
            bool alt = (b == 1u && p >= P.splitPos);
            device const kv_t *Kc = alt ? Kalt : Kmain;
            device const kv_t *kp = Kc + kvBase + (ulong)p * 256u;
            float ksc = alt ? KV_SC(KScaleAlt, kh, p, P.maxCtx) : KV_SC(KScaleMain, kh, p, P.maxCtx);
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);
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
            bool altv = (b == 1u && p >= P.splitPos);
            device const kv_t *Vc = altv ? Valt : Vmain;
            acc += w * KV_LD(Vc, kvBase + (ulong)p * 256u + tid,
                             altv ? KV_SC(VScaleAlt, kh, p, P.maxCtx) : KV_SC(VScaleMain, kh, p, P.maxCtx));
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
#if M_ATTN_OUTPUT_GATE
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
#else
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);
#endif
}

kernel void attn_flash_mtp2_aot(
    device const float *Qpacked [[buffer(0)]],
    device const float *qNorm [[buffer(1)]],
    constant float     *invFreq [[buffer(2)]],
    device const kv_t  *Kmain [[buffer(3)]],
    device const kv_t  *Vmain [[buffer(4)]],
    device const kv_t  *Kalt [[buffer(5)]],
    device const kv_t  *Valt [[buffer(6)]],
    device half        *Oxt [[buffer(7)]],
    constant AttnTreeP &P [[buffer(8)]],
    device const float *ropeTab [[buffer(9)]],
    device const float *KScaleMain [[buffer(10)]],
    device const float *VScaleMain [[buffer(11)]],
    device const float *KScaleAlt [[buffer(12)]],
    device const float *VScaleAlt [[buffer(13)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sQ[256], sSum[8], sMax[8];
    threadgroup float sTileScores[64];
    uint qh = gid.x, b = gid.y;
    uint kh = qh / M_ATTN_GRP;
    device const float *qSrc = Qpacked + (ulong)b * M_ATTN_QPACK + qh * ATTN_Q_HEAD_STRIDE;
#if M_ATTN_OUTPUT_GATE
    device const float *gSrc = qSrc + 256u;
#endif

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
        float c, sn;
        if (P.pad0 != 0u) {
            uint to = pos * 32u + tid;
            c = ropeTab[to];
            sn = ropeTab[P.maxCtx * 32u + to];
        } else {
            float ang = float(pos) * invFreq[tid];
            c = cos(ang); sn = sin(ang);
        }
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
            bool alt = (b == 1u && p >= P.splitPos);
            device const kv_t *Kc = alt ? Kalt : Kmain;
            device const kv_t *kp = Kc + kvBase + (ulong)p * 256u;
            float ksc = alt ? KV_SC(KScaleAlt, kh, p, P.maxCtx) : KV_SC(KScaleMain, kh, p, P.maxCtx);
            float dotv = 0.0f;
            for (uint d = lane; d < 256u; d += 32u) dotv += sQ[d] * KV_LD(kp, d, ksc);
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
            bool altv = (b == 1u && p >= P.splitPos);
            device const kv_t *Vc = altv ? Valt : Vmain;
            acc += w * KV_LD(Vc, kvBase + (ulong)p * 256u + tid,
                             altv ? KV_SC(VScaleAlt, kh, p, P.maxCtx) : KV_SC(VScaleMain, kh, p, P.maxCtx));
        }
        runSum += tileSum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invSum = (runSum > 0.0f) ? (1.0f / runSum) : 0.0f;
#if M_ATTN_OUTPUT_GATE
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half((acc * invSum) * fast_sig(gSrc[tid], P.useM4));
#else
    Oxt[(ulong)(qh * 256u + tid) * P.stride + b] = half(acc * invSum);
#endif
}
