// =========================================================================
// 11. EXACT INT8 lm_head (1.27 GB, ZERO cluster miss!) + SHARED MIPS K=16..64!
// =========================================================================
// Ordering used by every reduction below: higher score first, ties go to the lower index
// (or token id), so the winner does not depend on thread layout or batch size.
inline bool ranks_before(float v, uint i, float bv, uint bi) {
    return v > bv || (v == bv && i < bi);
}

// 11a. Exact INT8 lm_head, 8x8 MMA, for B=1..8 reading XT[5120, stride]. B=1 uses this kernel too, so
//      every batch size shares one accumulation order.
struct LmP { uint B; uint stride; };
kernel void exact_lmhead_i8_mma_xt(
    device const uint4 *W   [[buffer(0)]],
    device const float *Sc  [[buffer(1)]],
    device const half  *XT  [[buffer(2)]], // [M_HIDDEN, stride]
    device float       *Out [[buffer(3)]], // [B, M_VOCAB]
    constant LmP       &P   [[buffer(4)]],
    uint tg  [[threadgroup_position_in_grid]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // 9 KB shmem (3 TGs/core): sW[64*64]=8KB + sX[64*8]=1KB; sW reused as sO[64*8]=2KB
    threadgroup float sBuf[2304];
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint rBase = tg * 64u;
    uint wr = tid >> 1;
    uint wc = tid & 1u;
    bool validR = (rBase + wr) < M_VOCAB;
    device const uint4 *rowW = W + (ulong)(rBase + wr) * (M_HIDDEN / 16u) + wc * 2u;
    uint st = P.stride;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pk0 = validR ? rowW[0] : uint4(0u);
    uint4 pk1 = validR ? rowW[1] : uint4(0u);

    for (uint k0 = 0u; k0 < M_HIDDEN; k0 += 64u) {
        threadgroup half4 *dst = (threadgroup half4 *)(sW + wr * 64u + wc * 32u);
        dst[0] = half4(as_type<char4>(pk0.x));
        dst[1] = half4(as_type<char4>(pk0.y));
        dst[2] = half4(as_type<char4>(pk0.z));
        dst[3] = half4(as_type<char4>(pk0.w));
        dst[4] = half4(as_type<char4>(pk1.x));
        dst[5] = half4(as_type<char4>(pk1.y));
        dst[6] = half4(as_type<char4>(pk1.z));
        dst[7] = half4(as_type<char4>(pk1.w));

        if (st == 4u) {
            uint kLocal = tid >> 1;
            uint halfSide = tid & 1u;
            half4 xv = (halfSide == 0u)
                ? ((device const half4 *)XT)[(ulong)(k0 + kLocal)]
                : half4(0.0h);
            if (halfSide == 0u && P.B < 4u) {
                if (P.B <= 1u) xv.y = half(0.0h);
                if (P.B <= 2u) xv.z = half(0.0h);
                if (P.B <= 3u) xv.w = half(0.0h);
            }
            ((threadgroup half4 *)sX)[tid] = xv;
        } else if (st == 8u && P.B == 8u) {
            uint kLocal = tid >> 1;
            uint halfSide = tid & 1u;
            ((threadgroup half4 *)sX)[tid] = ((device const half4 *)XT)[(ulong)(k0 + kLocal) * 2u + halfSide];
        } else {
            #pragma unroll
            for (uint t = 0u; t < 4u; t++) {
                uint idx = tid + t * 128u;
                uint kLocal = idx >> 3;
                uint bIdx   = idx & 7u;
                sX[idx] = (bIdx < P.B) ? XT[(ulong)(k0 + kLocal) * st + bIdx] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint nextK = k0 + 64u;
        if (nextK < M_HIDDEN && validR) {
            device const uint4 *nRow = rowW + (nextK >> 4);
            pk0 = nRow[0];
            pk1 = nRow[1];
        }

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bMat;
            simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);
            simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);
            simdgroup_load(bMat, sX + kk * 8u, 8);
            simdgroup_multiply_accumulate(acc0, a0, bMat, acc0);
            simdgroup_multiply_accumulate(acc1, a1, bMat, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc0, sO + (sg * 16u) * 8u, 8);
    simdgroup_store(acc1, sO + (sg * 16u + 8u) * 8u, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * 8u; idx += 128u) {
        uint bIdx = idx >> 6;
        uint lr   = idx & 63u;
        if (bIdx < P.B && (rBase + lr) < M_VOCAB) {
            Out[(ulong)bIdx * M_VOCAB + rBase + lr] = sO[lr * 8u + bIdx] * Sc[rBase + lr];
        }
    }
}

// 11c. Batched Exact Argmax over 248320 logits (grid = (B, 1, 1), tg = 256)
kernel void exact_argmax_batch(
    device const float *scores [[buffer(0)]], // [B, 248320]
    device uint        *outTok [[buffer(1)]], // [B]
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sV[256];
    threadgroup uint  sI[256];
    device const float *sb = scores + (ulong)b * M_VOCAB;
    float bv = -1e30f; uint bi = 0u;
    uint v4End = M_VOCAB & ~3u;
    device const float4 *sb4 = (device const float4 *)sb;
    for (uint i4 = tid; i4 < (v4End >> 2); i4 += 256u) {
        float4 v = sb4[i4];
        uint base = i4 << 2;
        if (ranks_before(v.x, base,      bv, bi)) { bv = v.x; bi = base; }
        if (ranks_before(v.y, base + 1u, bv, bi)) { bv = v.y; bi = base + 1u; }
        if (ranks_before(v.z, base + 2u, bv, bi)) { bv = v.z; bi = base + 2u; }
        if (ranks_before(v.w, base + 3u, bv, bi)) { bv = v.w; bi = base + 3u; }
    }
    for (uint i = v4End + tid; i < M_VOCAB; i += 256u) {
        float v = sb[i];
        if (ranks_before(v, i, bv, bi)) { bv = v; bi = i; }
    }
    sV[tid] = bv; sI[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s && ranks_before(sV[tid + s], sI[tid + s], sV[tid], sI[tid])) {
            sV[tid] = sV[tid + s]; sI[tid] = sI[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) outTok[b] = sI[0];
}

// 11d. Shared-Index MIPS K=16..64 reading XT[5120, stride] + indexing directly into ExactW_INT8!
//      ZERO extra memory! Fixed chosen[64], cStart[65]!
struct MipsXTP { uint bIdx; uint stride; uint K; uint pad; };

kernel void mips_score_fine_xt(
    device const half4 *fineC [[buffer(0)]],
    device const half  *XT [[buffer(1)]],
    device float       *fScores [[buffer(2)]],
    constant MipsXTP   &P [[buffer(3)]],
    uint idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const half4 *wr = fineC + (ulong)idx * (M_HIDDEN / 4u);
    uint st = P.stride, bi = P.bIdx;
    float acc = 0.0f;
    if (st == 1u) {
        device const half4 *xh = (device const half4 *)XT;
        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {
            acc += dot(float4(wr[c]), float4(xh[c]));
        }
    } else {
        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {
            uint k0 = c * 4u;
            float4 xv = float4(
                float(XT[(ulong)k0 * st + bi]),
                float(XT[(ulong)(k0 + 1u) * st + bi]),
                float(XT[(ulong)(k0 + 2u) * st + bi]),
                float(XT[(ulong)(k0 + 3u) * st + bi])
            );
            acc += dot(float4(wr[c]), xv);
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) fScores[idx] = acc;
}

kernel void select_top_k_64(
    device const float *fScores [[buffer(0)]],
    device const uint  *fineRowOffsets [[buffer(1)]],
    device uint        *rowMap [[buffer(2)]],
    device uint        *outRowCount [[buffer(3)]],
    device uint        *dispatchArgs [[buffer(4)]],
    constant uint      &K [[buffer(5)]],
    constant uint      &rowCap [[buffer(6)]],   // rowMap capacity
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sVal[256], localSc[M_C_FINE];
    threadgroup uint  sIdx[256], chosen[64], cStart[65];
    for (uint i = tid; i < M_C_FINE; i += 256u) localSc[i] = fScores[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < K; k++) {
        float bv = -1e30f; uint bi = 0u;
        for (uint i = tid; i < M_C_FINE; i += 256u) {
            float v = localSc[i];
            if (v > bv) { bv = v; bi = i; }
        }
        sVal[tid] = bv; sIdx[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off && ranks_before(sVal[tid + off], sIdx[tid + off], sVal[tid], sIdx[tid])) {
                sVal[tid] = sVal[tid + off]; sIdx[tid] = sIdx[tid + off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) { uint win = sIdx[0]; chosen[k] = win; localSc[win] = -1e30f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint cur = 0u;
        for (uint k = 0; k < K; k++) {
            cStart[k] = cur;
            cur = min(cur + (fineRowOffsets[chosen[k] + 1u] - fineRowOffsets[chosen[k]]), rowCap);
        }
        cStart[K] = cur;
        outRowCount[0] = cur;
        dispatchArgs[0] = cur; dispatchArgs[1] = 1u; dispatchArgs[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < K; k++) {
        uint r0 = fineRowOffsets[chosen[k]], len = fineRowOffsets[chosen[k] + 1u] - r0;
        uint dst0 = cStart[k];
        len = min(len, cStart[k + 1u] - dst0);
        for (uint j = tid; j < len; j += 256u) rowMap[dst0 + j] = r0 + j;
    }
}

// Probes unique vocab rows directly inside ExactW_INT8 via tid = tokIds[rowMap[idx]]!
kernel void mips_probe_exact_i8_xt(
    device const char4 *ExactW [[buffer(0)]],
    device const float *ExactSc [[buffer(1)]],
    device const half  *XT [[buffer(2)]],
    device const uint  *rowMap [[buffer(3)]],
    device const uint  *tokIds [[buffer(4)]],
    device float       *outScores [[buffer(5)]],
    device const uint  *nRowsBuf [[buffer(6)]],
    constant MipsXTP   &P [[buffer(7)]],
    uint idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (idx >= nRowsBuf[0]) return;
    uint tok = tokIds[rowMap[idx]];
    device const char4 *wr = ExactW + (ulong)tok * (M_HIDDEN / 4u);
    uint st = P.stride, bi = P.bIdx;
    float acc = 0.0f;
    if (st == 1u) {
        device const half4 *xh = (device const half4 *)XT;
        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {
            acc += dot(float4(wr[c]), float4(xh[c]));
        }
    } else {
        for (uint c = lane; c < (M_HIDDEN / 4u); c += 32u) {
            uint k0 = c * 4u;
            float4 xv = float4(
                float(XT[(ulong)k0 * st + bi]),
                float(XT[(ulong)(k0 + 1u) * st + bi]),
                float(XT[(ulong)(k0 + 2u) * st + bi]),
                float(XT[(ulong)(k0 + 3u) * st + bi])
            );
            acc += dot(float4(wr[c]), xv);
        }
    }
    acc = simd_sum(acc) * ExactSc[tok];
    if (lane == 0u) outScores[idx] = acc;
}

// Top-2 distinct-token reduction! Outputs top1Tok, top2Tok, and margin = top1 - top2!
struct Top2Out { uint tok1; uint tok2; float val1; float val2; };
kernel void reduce_top2_distinct(
    device const float *scores [[buffer(0)]],
    device const uint  *rowMap [[buffer(1)]],
    device const uint  *tokIds [[buffer(2)]],
    device const uint  *nRowsBuf [[buffer(3)]],
    device Top2Out     *outTop2 [[buffer(4)]],
    device uint        *outTok1 [[buffer(5)]], // optional convenience write to tok slot!
    device uint        *outTok2 [[buffer(6)]], // optional convenience write to alt slot!
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sV1[256], sV2[256];
    threadgroup uint  sT1[256], sT2[256];
    uint n = nRowsBuf[0];
    float v1 = -1e30f, v2 = -1e30f;
    uint  t1 = 0u, t2 = 1u;
    for (uint i = tid; i < n; i += 256u) {
        float s = scores[i];
        uint tok = tokIds[rowMap[i]];
        if (tok == t1) {
            if (s > v1) v1 = s;
        } else if (ranks_before(s, tok, v1, t1)) {
            v2 = v1; t2 = t1;
            v1 = s;  t1 = tok;
        } else if (tok == t2) {
            if (s > v2) v2 = s;
        } else if (ranks_before(s, tok, v2, t2)) {
            v2 = s; t2 = tok;
        }
    }
    sV1[tid] = v1; sT1[tid] = t1;
    sV2[tid] = v2; sT2[tid] = t2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            float av1 = sV1[tid], av2 = sV2[tid]; uint at1 = sT1[tid], at2 = sT2[tid];
            float bv1 = sV1[tid + off], bv2 = sV2[tid + off]; uint bt1 = sT1[tid + off], bt2 = sT2[tid + off];
            // Merge (bv1, bt1)
            if (bt1 == at1) { if (bv1 > av1) av1 = bv1; }
            else if (ranks_before(bv1, bt1, av1, at1)) { av2 = av1; at2 = at1; av1 = bv1; at1 = bt1; }
            else if (bt1 == at2) { if (bv1 > av2) av2 = bv1; }
            else if (ranks_before(bv1, bt1, av2, at2)) { av2 = bv1; at2 = bt1; }
            // Merge (bv2, bt2)
            if (bt2 == at1) { if (bv2 > av1) av1 = bv2; }
            else if (ranks_before(bv2, bt2, av1, at1)) { av2 = av1; at2 = at1; av1 = bv2; at1 = bt2; }
            else if (bt2 == at2) { if (bv2 > av2) av2 = bv2; }
            else if (ranks_before(bv2, bt2, av2, at2)) { av2 = bv2; at2 = bt2; }
            sV1[tid] = av1; sT1[tid] = at1; sV2[tid] = av2; sT2[tid] = at2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        outTop2[0].tok1 = sT1[0]; outTop2[0].tok2 = sT2[0];
        outTop2[0].val1 = sV1[0]; outTop2[0].val2 = sV2[0];
        outTok1[0] = sT1[0];
        outTok2[0] = sT2[0];
    }
}
