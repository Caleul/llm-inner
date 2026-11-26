// =========================================================================
// 9e. CHUNKWISE / WY (UT) DELTANET RECURRENCE (B <= 8: Linear + Arbitrary Trees!)
//     Exact algebraic equivalence to deltanet_recurrence_tree:
//       - Direct DP computes G_root[i] and G_rel[i,j] (exact product of d_u along tree path,
//         zero log/exp/div, zero underflow NaN even when d_t == 0!).
//       - Hardware FP32 MMA (simdgroup_float8x8) computes KK^T, QK^T, R_K = K*M_init,
//         R_Q = Q*M_init, C = T*Y, ctx = diag(G_root)*R_Q + P*C, and M_target update!
//       - Reads M[mActiveSlot] ONCE into registers and writes M[mScratchSlot] ONCE!
//       - ZERO reload of M[node 0] on tree6/tree8 branch splits!
// =========================================================================
kernel void deltanet_chunkwise_wy_b8(
    device const float *qNormed  [[buffer(0)]],  // [B, 2048]
    device const float *kNormed  [[buffer(1)]],  // [B, 2048]
    device const float *mixed    [[buffer(2)]],  // [B, 10240]
    device const float *zAll     [[buffer(3)]],  // [B, 6144]
    device const float *aAll     [[buffer(4)]],  // [B, 48]
    device const float *bAll     [[buffer(5)]],  // [B, 48]
    device const float *aLog     [[buffer(6)]],  // [48]
    device const float *dtBias   [[buffer(7)]],  // [48]
    device const float *headNorm [[buffer(8)]],  // [128]
    device float       *MSlots   [[buffer(9)]],  // [2, 48, 128, 128]
    device half        *outXT    [[buffer(10)]], // XT[6144, stride]
    constant TreeMeta  &T        [[buffer(11)]],
    device float       *repK     [[buffer(12)]], // [8, 2048]
    device float       *repV     [[buffer(13)]], // [8, 6144]
    device float       *repA     [[buffer(14)]], // [8, 48]
    device float       *repB     [[buffer(15)]], // [8, 48]
    uint hd   [[threadgroup_position_in_grid]],  // 0..47
    uint tid  [[thread_index_in_threadgroup]],   // 0..511
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]] // 0..15
) {
    threadgroup float sK[8 * 128];
    threadgroup float sQ[8 * 128];
    threadgroup float sKup[128 * 8];
    threadgroup float sScratch[16 * 64];
    threadgroup float sA[64], sT[64], sP[64], sGrel[64];
    threadgroup float sDiagGroot[64], sDiagTarget[64];
    threadgroup float sDecay[8], sBeta[8], sGroot[8];
    threadgroup float sCss[8][16];

    uint B  = T.B;
    uint kh = hd / M_DELTA_V_PER_K;
    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;
    ulong hdOff  = (ulong)hd * 16384ul;
    float aLogV = aLog[hd]; // AOT 0-ULP precomputed exp(aLog)
    float dtB   = dtBias[hd];

    for (uint idx = tid; idx < 1024u; idx += 512u) {
        uint b = idx >> 7;
        uint r = idx & 127u;
        if (b < B) {
            float kv = kNormed[(ulong)b * M_DELTA_KS + kh * 128u + r];
            float qv = qNormed[(ulong)b * M_DELTA_KS + kh * 128u + r];
            sK[idx] = kv;
            sQ[idx] = qv;
            if (T.isPrefill == 0u && B > 1u) {
                repV[(ulong)b * M_DELTA_VS + hd * 128u + r] = mixed[(ulong)b * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + r];
                if (hd == kh * M_DELTA_V_PER_K) repK[(ulong)b * M_DELTA_KS + kh * 128u + r] = kv;
            }
        } else {
            sK[idx] = 0.0f; sQ[idx] = 0.0f;
        }
    }
    if (tid < 64u) {
        sGrel[tid] = 0.0f; sDiagGroot[tid] = 0.0f; sDiagTarget[tid] = 0.0f;
    }
    if (tid < 8u) {
        if (tid < B) {
            float aV = aAll[tid * M_DELTA_VH + hd];
            float bV = bAll[tid * M_DELTA_VH + hd];
            sDecay[tid] = deltanet_decay(aLogV, aV + dtB);
            sBeta[tid]  = precise_sigmoid(bV);
            if (T.isPrefill == 0u && B > 1u) { repA[tid * M_DELTA_VH + hd] = aV; repB[tid * M_DELTA_VH + hd] = bV; }
        } else {
            sDecay[tid] = 0.0f; sBeta[tid] = 0.0f; sGroot[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel setup: sg 0 -> KK^T (MMA), sg 1 -> QK^T (MMA), sg 2 -> tree G_root/G_rel DP
    if (sg == 0u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint rr = 0u; rr < 16u; rr++) {
            simdgroup_float8x8 aT, bT;
            simdgroup_load(aT, sK + rr * 8u, 128u);
            simdgroup_load(bT, sK + rr * 8u, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, aT, bT, acc);
        }
        simdgroup_store(acc, sA, 8u);
    } else if (sg == 1u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint rr = 0u; rr < 16u; rr++) {
            simdgroup_float8x8 aT, bT;
            simdgroup_load(aT, sQ + rr * 8u, 128u);
            simdgroup_load(bT, sK + rr * 8u, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, aT, bT, acc);
        }
        simdgroup_store(acc, sP, 8u);
    } else if (sg == 2u && lane == 0u) {
        for (uint i = 0u; i < B; i++) {
            int p = (i == 0u) ? -1 : ((T.isPrefill != 0u) ? int(i - 1u) : T.parent[i]);
            sGrel[i * 8u + i] = 1.0f;
            if (p < 0) sGroot[i] = sDecay[i];
            else {
                float di = sDecay[i];
                sGroot[i] = di * sGroot[p];
                for (uint j = 0u; j < i; j++) sGrel[i * 8u + j] = di * sGrel[(uint)p * 8u + j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint i = tid >> 3, j = tid & 7u;
        float gr = (i < B && j <= i) ? sGrel[tid] : 0.0f;
        sP[tid] = gr * sP[tid];
        sA[tid] = (j < i) ? (sBeta[i] * gr * sA[tid]) : 0.0f;
    }
    uint target = (T.mSaveTargetPlus1 > 0u && T.mSaveTargetPlus1 <= B) ? (T.mSaveTargetPlus1 - 1u) : ((T.mSaveNode0 != 0u) ? 0u : (B - 1u));
    for (uint idx = tid; idx < 1024u; idx += 512u) {
        uint r = idx >> 3, j = idx & 7u;
        float gr = (j <= target) ? sGrel[target * 8u + j] : 0.0f;
        sKup[idx] = (gr != 0.0f) ? (gr * sK[j * 128u + r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel column-wise unit lower-triangular inverse T = (I + A)^{-1}
    if (sg == 0u && lane < 8u) {
        uint j = lane;
        for (uint i = 0u; i < 8u; i++) sT[i * 8u + j] = (i == j) ? 1.0f : 0.0f;
        if (j < B) {
            for (uint i = j + 1u; i < B; i++) {
                float acc = 0.0f;
                for (uint m = j; m < i; m++) acc += sA[i * 8u + m] * sT[m * 8u + j];
                sT[i * 8u + j] = -acc;
            }
        }
        sDiagGroot[j * 8u + j]  = sGroot[j];
        sDiagTarget[j * 8u + j] = sGroot[target];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Stream M_init ONCE into 16 MMA tiles & compute R_K = K*M_init, R_Q = Q*M_init
    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;
    device float       *mScr = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;
    uint c0 = sg * 8u;

    simdgroup_float8x8 mTile[16];
    simdgroup_float8x8 accRK = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accRQ = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint rr = 0u; rr < 16u; rr++) {
        simdgroup_load(mTile[rr], mSrc + (rr * 8u) * 128u + c0, 128u);
        simdgroup_float8x8 kT, qT;
        simdgroup_load(kT, sK + rr * 8u, 128u);
        simdgroup_load(qT, sQ + rr * 8u, 128u);
        simdgroup_multiply_accumulate(accRK, kT, mTile[rr], accRK);
        simdgroup_multiply_accumulate(accRQ, qT, mTile[rr], accRQ);
    }

    // Phase 2: Y = diag(beta)*(V - diag(G_root)*R_K), C = T*Y, ctx = diag(G_root)*R_Q + P*C
    threadgroup float *sSg = sScratch + sg * 64u;
    simdgroup_store(accRK, sSg, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = lane >> 3, b1 = b0 + 4u, lc = lane & 7u, c = c0 + lc;
    if (b0 < B) {
        float v0 = mixed[(ulong)b0 * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];
        sSg[b0 * 8u + lc] = sBeta[b0] * (v0 - sGroot[b0] * sSg[b0 * 8u + lc]);
    } else sSg[b0 * 8u + lc] = 0.0f;
    if (b1 < B) {
        float v1 = mixed[(ulong)b1 * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];
        sSg[b1 * 8u + lc] = sBeta[b1] * (v1 - sGroot[b1] * sSg[b1 * 8u + lc]);
    } else sSg[b1 * 8u + lc] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 yTile, tTile, cTile, gTile, pTile, ctxTile;
    simdgroup_load(yTile, sSg, 8u);
    simdgroup_load(tTile, sT, 8u);
    simdgroup_multiply(cTile, tTile, yTile);

    simdgroup_load(gTile, sDiagGroot, 8u);
    simdgroup_load(pTile, sP, 8u);
    simdgroup_multiply(ctxTile, gTile, accRQ);
    simdgroup_multiply_accumulate(ctxTile, pTile, cTile, ctxTile);

    simdgroup_store(ctxTile, sSg, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Fused RMSNorm + SiLU gate -> outXT
    float ctx0 = (b0 < B) ? sSg[b0 * 8u + lc] : 0.0f;
    float ctx1 = (b1 < B) ? sSg[b1 * 8u + lc] : 0.0f;
    float ss0 = ctx0 * ctx0;
    ss0 += simd_shuffle_xor(ss0, 1u); ss0 += simd_shuffle_xor(ss0, 2u); ss0 += simd_shuffle_xor(ss0, 4u);
    float ss1 = ctx1 * ctx1;
    ss1 += simd_shuffle_xor(ss1, 1u); ss1 += simd_shuffle_xor(ss1, 2u); ss1 += simd_shuffle_xor(ss1, 4u);
    if (lc == 0u) { sCss[b0][sg] = ss0; sCss[b1][sg] = ss1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float hnC = headNorm[c];
    uint st = T.stride;
    if (b0 < B) {
        float tot0 = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) tot0 += sCss[b0][s];
        float cInv0 = rsqrt(tot0 / 128.0f + M_L2_EPS);
        float z0 = zAll[(ulong)b0 * M_DELTA_VS + hd * 128u + c];
        outXT[(ulong)(hd * 128u + c) * st + b0] = half(ctx0 * cInv0 * hnC * fast_silu(z0, T.useM4));
    }
    if (b1 < B) {
        float tot1 = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 16u; s++) tot1 += sCss[b1][s];
        float cInv1 = rsqrt(tot1 / 128.0f + M_L2_EPS);
        float z1 = zAll[(ulong)b1 * M_DELTA_VS + hd * 128u + c];
        outXT[(ulong)(hd * 128u + c) * st + b1] = half(ctx1 * cInv1 * hnC * fast_silu(z1, T.useM4));
    }

    // Phase 3: Update M_target = G_root[target]*M_init + Kup^T*C and write mScr ONCE!
    if (T.mSaveNode0 != 0u || T.mSaveLast != 0u) {
        simdgroup_float8x8 dTarget;
        simdgroup_load(dTarget, sDiagTarget, 8u);
        #pragma unroll
        for (uint rr = 0u; rr < 16u; rr++) {
            simdgroup_float8x8 mOut, kuT;
            simdgroup_load(kuT, sKup + (rr * 8u) * 8u, 8u);
            simdgroup_multiply(mOut, dTarget, mTile[rr]);
            simdgroup_multiply_accumulate(mOut, kuT, cTile, mOut);
            simdgroup_store(mOut, mScr + (rr * 8u) * 128u + c0, 128u);
        }
    }
}

// =========================================================================
// 9f. CHUNKWISE / WY (UT) DELTANET RECURRENCE (B <= 16: Batched Prefill!)
//     - Hardware MMA for 3 lower-tri tiles of KK^T (sg 0..2) & QK^T (sg 3..5)
//     - Block 2x2 Schur/MMA inversion of 16x16 (I+A)^{-1}
//     - Streaming M tiles (low register pressure -> zero spills!)
// =========================================================================
kernel void deltanet_chunkwise_wy_b16(
    device const float *qNormed  [[buffer(0)]],
    device const float *kNormed  [[buffer(1)]],
    device const float *mixed    [[buffer(2)]],
    device const float *zAll     [[buffer(3)]],
    device const float *aAll     [[buffer(4)]],
    device const float *bAll     [[buffer(5)]],
    device const float *aLog     [[buffer(6)]],
    device const float *dtBias   [[buffer(7)]],
    device const float *headNorm [[buffer(8)]],
    device float       *MSlots   [[buffer(9)]],
    device half        *outXT    [[buffer(10)]],
    constant TreeMeta  &T        [[buffer(11)]],
    device float       *repK     [[buffer(12)]],
    device float       *repV     [[buffer(13)]],
    device float       *repA     [[buffer(14)]],
    device float       *repB     [[buffer(15)]],
    uint hd   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sK[16 * 128];
    threadgroup float sQ[16 * 128]; // Reused as sKup[128, 16] after Phase 1!
    threadgroup float sScratch[16 * 128];
    threadgroup float sA[256], sT[256], sP[256], sGrel[256];
    threadgroup float sDiagG0[64], sDiagG1[64], sDiagTarget[64];
    threadgroup float sDecay[16], sBeta[16], sGroot[16];
    threadgroup float sCss[16][16];

    uint totalB = T.B;
    uint kh = hd / M_DELTA_V_PER_K;
    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;
    ulong hdOff  = (ulong)hd * 16384ul;
    float aLogV = aLog[hd]; // AOT 0-ULP precomputed exp(aLog)
    float dtB   = dtBias[hd];
    float hnC   = headNorm[sg * 8u + (lane & 7u)];
    uint st     = T.stride;
    uint c0     = sg * 8u;
    uint lc     = lane & 7u;
    uint c      = c0 + lc;
    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;
    device float       *mScr = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;

    for (uint bOff = 0u; bOff < totalB; bOff += 16u) {
        uint cB = min(16u, totalB - bOff);
        bool isFirst = (bOff == 0u);
        bool isLast  = (bOff + 16u >= totalB);
        device const float *mIn = isFirst ? mSrc : mScr;

        for (uint idx = tid; idx < 2048u; idx += 512u) {
            uint b = idx >> 7, r = idx & 127u;
            if (b < cB) {
                uint gb = bOff + b;
                float kv = kNormed[(ulong)gb * M_DELTA_KS + kh * 128u + r];
                float qv = qNormed[(ulong)gb * M_DELTA_KS + kh * 128u + r];
                sK[idx] = kv; sQ[idx] = qv;
                if (T.isPrefill == 0u && totalB > 1u) {
                    repV[(ulong)gb * M_DELTA_VS + hd * 128u + r] = mixed[(ulong)gb * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + r];
                    if (hd == kh * M_DELTA_V_PER_K) repK[(ulong)gb * M_DELTA_KS + kh * 128u + r] = kv;
                }
            } else { sK[idx] = 0.0f; sQ[idx] = 0.0f; }
        }
        if (tid < 256u) { sA[tid] = 0.0f; sP[tid] = 0.0f; sT[tid] = 0.0f; sGrel[tid] = 0.0f; }
        if (tid < 64u)  { sDiagG0[tid] = 0.0f; sDiagG1[tid] = 0.0f; sDiagTarget[tid] = 0.0f; }
        if (tid < 16u) {
            if (tid < cB) {
                uint gb = bOff + tid;
                float aV = aAll[(ulong)gb * M_DELTA_VH + hd];
                float bV = bAll[(ulong)gb * M_DELTA_VH + hd];
                sDecay[tid] = deltanet_decay(aLogV, aV + dtB);
                sBeta[tid]  = precise_sigmoid(bV);
                if (T.isPrefill == 0u && totalB > 1u) { repA[(ulong)gb * M_DELTA_VH + hd] = aV; repB[(ulong)gb * M_DELTA_VH + hd] = bV; }
            } else { sDecay[tid] = 0.0f; sBeta[tid] = 0.0f; sGroot[tid] = 0.0f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < 6u) {
            uint isQ = (sg >= 3u) ? 1u : 0u;
            uint blk = isQ ? (sg - 3u) : sg;
            uint rBlk = (blk == 0u) ? 0u : 8u;
            uint cBlk = (blk == 2u) ? 8u : 0u;
            threadgroup float *srcA = isQ ? (sQ + rBlk * 128u) : (sK + rBlk * 128u);
            threadgroup float *srcB = sK + cBlk * 128u;
            threadgroup float *dstM = (isQ ? sP : sA) + rBlk * 16u + cBlk;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint rr = 0u; rr < 16u; rr++) {
                simdgroup_float8x8 aT, bT;
                simdgroup_load(aT, srcA + rr * 8u, 128u);
                simdgroup_load(bT, srcB + rr * 8u, 128u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, aT, bT, acc);
            }
            simdgroup_store(acc, dstM, 16u);
        } else if (sg == 6u && lane == 0u) {
            for (uint i = 0u; i < cB; i++) {
                int p = (i == 0u) ? -1 : ((T.isPrefill != 0u) ? int(i - 1u) : T.parent[i]);
                sGrel[i * 16u + i] = 1.0f;
                if (p < 0) sGroot[i] = sDecay[i];
                else {
                    float di = sDecay[i];
                    sGroot[i] = di * sGroot[p];
                    for (uint j = 0u; j < i; j++) sGrel[i * 16u + j] = di * sGrel[(uint)p * 16u + j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 256u) {
            uint i = tid >> 4, j = tid & 15u;
            float gr = (i < cB && j <= i) ? sGrel[tid] : 0.0f;
            sP[tid] = gr * sP[tid];
            sA[tid] = (j < i) ? (sBeta[i] * gr * sA[tid]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint target = (isFirst && totalB <= 16u && T.mSaveTargetPlus1 > 0u && T.mSaveTargetPlus1 <= cB) ? (T.mSaveTargetPlus1 - 1u) : ((isFirst && T.mSaveNode0 != 0u) ? 0u : (cB - 1u));
        if (sg == 0u && lane < 8u) {
            uint j = lane;
            for (uint i = 0u; i < 8u; i++) sT[i * 16u + j] = (i == j) ? 1.0f : 0.0f;
            for (uint i = j + 1u; i < 8u; i++) {
                float acc = 0.0f;
                for (uint m = j; m < i; m++) acc += sA[i * 16u + m] * sT[m * 16u + j];
                sT[i * 16u + j] = -acc;
            }
            sDiagG0[j * 8u + j]     = sGroot[j];
            sDiagG1[j * 8u + j]     = sGroot[j + 8u];
            sDiagTarget[j * 8u + j] = sGroot[target];
        } else if (sg == 1u && lane < 8u) {
            uint j = lane;
            for (uint i = 0u; i < 8u; i++) sT[(i + 8u) * 16u + (j + 8u)] = (i == j) ? 1.0f : 0.0f;
            for (uint i = j + 1u; i < 8u; i++) {
                float acc = 0.0f;
                for (uint m = j; m < i; m++) acc += sA[(i + 8u) * 16u + (m + 8u)] * sT[(m + 8u) * 16u + (j + 8u)];
                sT[(i + 8u) * 16u + (j + 8u)] = -acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Block 2x2 Schur complement: T10 = -T11 * A10 * T00 in 2 hardware MMAs!
        if (sg == 0u) {
            uint r0 = lane >> 3, r1 = r0 + 4u, cL = lane & 7u;
            sScratch[r0 * 8u + cL] = -sA[(r0 + 8u) * 16u + cL];
            sScratch[r1 * 8u + cL] = -sA[(r1 + 8u) * 16u + cL];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 mA10, mT00, mT11, tmp, mT10;
            simdgroup_load(mA10, sScratch, 8u);
            simdgroup_load(mT00, sT, 16u);
            simdgroup_load(mT11, sT + 8u * 16u + 8u, 16u);
            simdgroup_multiply(tmp, mA10, mT00);
            simdgroup_multiply(mT10, mT11, tmp);
            simdgroup_store(mT10, sT + 8u * 16u, 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 accRK0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 accRK1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 accRQ0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 accRQ1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint rr = 0u; rr < 16u; rr++) {
            simdgroup_float8x8 mT, tmp;
            simdgroup_load(mT, mIn + (rr * 8u) * 128u + c0, 128u);
            simdgroup_load(tmp, sK + rr * 8u, 128u);
            simdgroup_multiply_accumulate(accRK0, tmp, mT, accRK0);
            simdgroup_load(tmp, sK + 8u * 128u + rr * 8u, 128u);
            simdgroup_multiply_accumulate(accRK1, tmp, mT, accRK1);
            simdgroup_load(tmp, sQ + rr * 8u, 128u);
            simdgroup_multiply_accumulate(accRQ0, tmp, mT, accRQ0);
            simdgroup_load(tmp, sQ + 8u * 128u + rr * 8u, 128u);
            simdgroup_multiply_accumulate(accRQ1, tmp, mT, accRQ1);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 2048u; idx += 512u) {
            uint r = idx >> 4, j = idx & 15u;
            float gr = (j <= target) ? sGrel[target * 16u + j] : 0.0f;
            sQ[idx] = (gr != 0.0f) ? (gr * sK[j * 128u + r]) : 0.0f;
        }

        threadgroup float *sSg = sScratch + sg * 128u;
        simdgroup_store(accRK0, sSg, 8u);
        simdgroup_store(accRK1, sSg + 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = (lane >> 3); b < 16u; b += 4u) {
            if (b < cB) {
                uint gb = bOff + b;
                float vb = mixed[(ulong)gb * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];
                sSg[b * 8u + lc] = sBeta[b] * (vb - sGroot[b] * sSg[b * 8u + lc]);
            } else sSg[b * 8u + lc] = 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 y0, y1, t0, cT0, cT1;
        simdgroup_load(y0, sSg, 8u);
        simdgroup_load(y1, sSg + 64u, 8u);
        simdgroup_load(t0, sT, 16u);
        simdgroup_multiply(cT0, t0, y0);
        simdgroup_load(t0, sT + 8u * 16u, 16u);
        simdgroup_multiply(cT1, t0, y0);
        simdgroup_load(t0, sT + 8u * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(cT1, t0, y1, cT1);

        simdgroup_float8x8 ctx0, ctx1;
        simdgroup_load(t0, sDiagG0, 8u);
        simdgroup_multiply(ctx0, t0, accRQ0);
        simdgroup_load(t0, sP, 16u);
        simdgroup_multiply_accumulate(ctx0, t0, cT0, ctx0);

        simdgroup_load(t0, sDiagG1, 8u);
        simdgroup_multiply(ctx1, t0, accRQ1);
        simdgroup_load(t0, sP + 8u * 16u, 16u);
        simdgroup_multiply_accumulate(ctx1, t0, cT0, ctx1);
        simdgroup_load(t0, sP + 8u * 16u + 8u, 16u);
        simdgroup_multiply_accumulate(ctx1, t0, cT1, ctx1);

        simdgroup_store(ctx0, sSg, 8u);
        simdgroup_store(ctx1, sSg + 64u, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = (lane >> 3); b < 16u; b += 4u) {
            float cv = (b < cB) ? sSg[b * 8u + lc] : 0.0f;
            float ss = cv * cv;
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 2u); ss += simd_shuffle_xor(ss, 4u);
            if (lc == 0u) sCss[b][sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = (lane >> 3); b < 16u; b += 4u) {
            if (b < cB) {
                uint gb = bOff + b;
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 16u; s++) tot += sCss[b][s];
                float cInv = rsqrt(tot / 128.0f + M_L2_EPS);
                float zVal = zAll[(ulong)gb * M_DELTA_VS + hd * 128u + c];
                outXT[(ulong)(hd * 128u + c) * st + gb] = half(sSg[b * 8u + lc] * cInv * hnC * fast_silu(zVal, T.useM4));
            }
        }

        if (!isLast || T.mSaveNode0 != 0u || T.mSaveLast != 0u) {
            simdgroup_float8x8 dTarget;
            simdgroup_load(dTarget, sDiagTarget, 8u);
            for (uint rr = 0u; rr < 16u; rr++) {
                simdgroup_float8x8 mT, mOut, ku;
                simdgroup_load(mT, mIn + (rr * 8u) * 128u + c0, 128u);
                simdgroup_multiply(mOut, dTarget, mT);
                simdgroup_load(ku, sQ + (rr * 8u) * 16u, 16u);
                simdgroup_multiply_accumulate(mOut, ku, cT0, mOut);
                simdgroup_load(ku, sQ + (rr * 8u) * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(mOut, ku, cT1, mOut);
                simdgroup_store(mOut, mScr + (rr * 8u) * 128u + c0, 128u);
            }
        }
        if (!isLast) {
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

// =========================================================================
// 9g. CHUNKWISE / WY DELTANET COMMIT PATH (pathLen = 1..8)
// =========================================================================
kernel void deltanet_commit_wy(
    device const float *repK   [[buffer(0)]],
    device const float *repV   [[buffer(1)]],
    device const float *repA   [[buffer(2)]],
    device const float *repB   [[buffer(3)]],
    device const float *aLog   [[buffer(4)]],
    device const float *dtBias [[buffer(5)]],
    device float       *MSlots [[buffer(6)]],
    constant CommitMeta &C     [[buffer(7)]],
    uint hd   [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sK[8 * 128];
    threadgroup float sKup[128 * 8];
    threadgroup float sScratch[16 * 64];
    threadgroup float sA[64], sT[64], sGrel[64], sDiagTarget[64];
    threadgroup float sDecay[8], sBeta[8], sGroot[8];

    uint L  = C.pathLen;
    uint kh = hd / M_DELTA_V_PER_K;
    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;
    ulong hdOff  = (ulong)hd * 16384ul;
    float aLogV = aLog[hd]; // AOT 0-ULP precomputed exp(aLog)
    float dtB   = dtBias[hd];

    for (uint idx = tid; idx < 1024u; idx += 512u) {
        uint pi = idx >> 7, r = idx & 127u;
        sK[idx] = (pi < L) ? repK[(ulong)C.path[pi] * M_DELTA_KS + kh * 128u + r] : 0.0f;
    }
    if (tid < 64u) { sGrel[tid] = 0.0f; sDiagTarget[tid] = 0.0f; }
    if (tid < 8u) {
        if (tid < L) {
            uint b = C.path[tid];
            sDecay[tid] = deltanet_decay(aLogV, repA[b * M_DELTA_VH + hd] + dtB);
            sBeta[tid]  = precise_sigmoid(repB[b * M_DELTA_VH + hd]);
        } else { sDecay[tid] = 0.0f; sBeta[tid] = 0.0f; sGroot[tid] = 0.0f; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint rr = 0u; rr < 16u; rr++) {
            simdgroup_float8x8 aT, bT;
            simdgroup_load(aT, sK + rr * 8u, 128u);
            simdgroup_load(bT, sK + rr * 8u, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, aT, bT, acc);
        }
        simdgroup_store(acc, sA, 8u);
    } else if (sg == 1u && lane == 0u) {
        for (uint i = 0u; i < L; i++) {
            sGrel[i * 8u + i] = 1.0f;
            if (i == 0u) sGroot[0] = sDecay[0];
            else {
                float di = sDecay[i];
                sGroot[i] = di * sGroot[i - 1u];
                for (uint j = 0u; j < i; j++) sGrel[i * 8u + j] = di * sGrel[(i - 1u) * 8u + j];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        uint i = tid >> 3, j = tid & 7u;
        sA[tid] = (i < L && j < i) ? (sBeta[i] * sGrel[tid] * sA[tid]) : 0.0f;
    }
    uint target = L - 1u;
    for (uint idx = tid; idx < 1024u; idx += 512u) {
        uint r = idx >> 3, j = idx & 7u;
        float gr = (j <= target) ? sGrel[target * 8u + j] : 0.0f;
        sKup[idx] = (gr != 0.0f) ? (gr * sK[j * 128u + r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < 8u) {
        uint j = lane;
        for (uint i = 0u; i < 8u; i++) sT[i * 8u + j] = (i == j) ? 1.0f : 0.0f;
        if (j < L) {
            for (uint i = j + 1u; i < L; i++) {
                float acc = 0.0f;
                for (uint m = j; m < i; m++) acc += sA[i * 8u + m] * sT[m * 8u + j];
                sT[i * 8u + j] = -acc;
            }
        }
        sDiagTarget[j * 8u + j] = sGroot[target];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *mSrc = MSlots + (ulong)C.mActiveSlot * mSlotF + hdOff;
    device float       *mDst = MSlots + (ulong)C.mScratchSlot * mSlotF + hdOff;
    uint c0 = sg * 8u;

    simdgroup_float8x8 mTile[16];
    simdgroup_float8x8 accRK = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint rr = 0u; rr < 16u; rr++) {
        simdgroup_load(mTile[rr], mSrc + (rr * 8u) * 128u + c0, 128u);
        simdgroup_float8x8 kT;
        simdgroup_load(kT, sK + rr * 8u, 128u);
        simdgroup_multiply_accumulate(accRK, kT, mTile[rr], accRK);
    }

    threadgroup float *sSg = sScratch + sg * 64u;
    simdgroup_store(accRK, sSg, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint b0 = lane >> 3, b1 = b0 + 4u, lc = lane & 7u, c = c0 + lc;
    if (b0 < L) {
        float v0 = repV[(ulong)C.path[b0] * M_DELTA_VS + hd * 128u + c];
        sSg[b0 * 8u + lc] = sBeta[b0] * (v0 - sGroot[b0] * sSg[b0 * 8u + lc]);
    } else sSg[b0 * 8u + lc] = 0.0f;
    if (b1 < L) {
        float v1 = repV[(ulong)C.path[b1] * M_DELTA_VS + hd * 128u + c];
        sSg[b1 * 8u + lc] = sBeta[b1] * (v1 - sGroot[b1] * sSg[b1 * 8u + lc]);
    } else sSg[b1 * 8u + lc] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 yTile, tTile, cTile, dTarget;
    simdgroup_load(yTile, sSg, 8u);
    simdgroup_load(tTile, sT, 8u);
    simdgroup_multiply(cTile, tTile, yTile);
    simdgroup_load(dTarget, sDiagTarget, 8u);

    #pragma unroll
    for (uint rr = 0u; rr < 16u; rr++) {
        simdgroup_float8x8 mOut, kuT;
        simdgroup_load(kuT, sKup + (rr * 8u) * 8u, 8u);
        simdgroup_multiply(mOut, dTarget, mTile[rr]);
        simdgroup_multiply_accumulate(mOut, kuT, cTile, mOut);
        simdgroup_store(mOut, mDst + (rr * 8u) * 128u + c0, 128u);
    }
}
