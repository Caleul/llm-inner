// =========================================================================
// 9. FUSED BATCH & TREE DELTANET (3 dispatches total per layer regardless of B=1..8!)
// =========================================================================
struct TreeMeta {
    uint B;
    uint activeSlot;
    uint stride;
    uint useM4;
    uint mActiveSlot;
    uint mScratchSlot;
    uint mSaveNode0;
    uint mSaveLast;
    uint isPrefill;    // 1 = linear causal prefill (B up to 512, save final conv to workSlot[0], skip replay)
    uint mSaveTargetPlus1;
    uint pad1;
    uint pad2;
    int  parent[8];    // parent[0] = -1, parent[b] in [0..b-1]
    uint workSlot[8];  // ring slot for conv per node b
};
struct CommitMeta {
    uint mActiveSlot;
    uint mScratchSlot;
    uint pathLen;
    uint useM4;
    uint path[8];
};

// 9a. Fused Conv1d + SiLU across ALL B tree nodes in 1 dispatch!
kernel void deltanet_conv_tree(
    device const float *qkvRaw [[buffer(0)]],   // [B, 10240]
    device const float *convW [[buffer(1)]],    // [10240, 4]
    device float       *convSlots [[buffer(2)]],// [RING_SLOTS, 10240, 4]
    device float       *mixed [[buffer(3)]],    // [B, 10240]
    constant TreeMeta  &T [[buffer(4)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= M_DELTA_QKV) return;
    uint base = ch * 4u;
    ulong slotF = M_DELTA_QKV * 4u;
    float w0 = convW[base], w1 = convW[base + 1u], w2 = convW[base + 2u], w3 = convW[base + 3u];
    device float *pAct = convSlots + (ulong)T.activeSlot * slotF + base;
    float h0 = pAct[0], h1 = pAct[1], h2 = pAct[2], h3 = pAct[3];

    if (T.isPrefill != 0u) {
        for (uint b = 0u; b < T.B; b++) {
            float n0 = h1, n1 = h2, n2 = h3, n3 = qkvRaw[(ulong)b * M_DELTA_QKV + ch];
            mixed[(ulong)b * M_DELTA_QKV + ch] = fast_silu(w0 * n0 + w1 * n1 + w2 * n2 + w3 * n3, T.useM4);
            h0 = n0; h1 = n1; h2 = n2; h3 = n3;
        }
        device float *dst = convSlots + (ulong)T.workSlot[0] * slotF + base;
        dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
        return;
    }
    for (uint b = 0u; b < T.B; b++) {
        if (b > 0u && T.parent[b] != int(b - 1u)) {
            uint ps = T.workSlot[T.parent[b]];
            device float *pp = convSlots + (ulong)ps * slotF + base;
            h0 = pp[0]; h1 = pp[1]; h2 = pp[2]; h3 = pp[3];
        }
        float n0 = h1, n1 = h2, n2 = h3, n3 = qkvRaw[(ulong)b * M_DELTA_QKV + ch];
        device float *dst = convSlots + (ulong)T.workSlot[b] * slotF + base;
        dst[0] = n0; dst[1] = n1; dst[2] = n2; dst[3] = n3;
        mixed[(ulong)b * M_DELTA_QKV + ch] = fast_silu(w0 * n0 + w1 * n1 + w2 * n2 + w3 * n3, T.useM4);
        h0 = n0; h1 = n1; h2 = n2; h3 = n3;
    }
}

// 9b. Batched Q/K L2 Norm for ALL B nodes in 1 dispatch (grid = (16, B, 1), tg = 32)!
kernel void deltanet_qk_l2norm_batch(
    device const float *mixed [[buffer(0)]],   // [B, 10240]
    device float       *qNormed [[buffer(1)]], // [B, 2048]
    device float       *kNormed [[buffer(2)]], // [B, 2048]
    uint2 gid [[threadgroup_position_in_grid]], // x = kh (0..15), y = b
    uint lane [[thread_index_in_simdgroup]]
) {
    uint kh = gid.x, b = gid.y;
    device const float *mb = mixed + (ulong)b * M_DELTA_QKV;
    device float *qb = qNormed + (ulong)b * M_DELTA_KS;
    device float *kb = kNormed + (ulong)b * M_DELTA_KS;
    uint qBase = kh * 128u;
    uint kBase = M_DELTA_KS + qBase;
    float qss = 0.0f, kss = 0.0f;
    for (uint d = lane; d < 128u; d += 32u) {
        float qv = mb[qBase + d], kv = mb[kBase + d];
        qss += qv * qv; kss += kv * kv;
    }
    qss = simd_sum(qss); kss = simd_sum(kss);
    float qInv = rsqrt(128.0f) * rsqrt(qss + M_L2_EPS);
    float kInv = rsqrt(kss + M_L2_EPS);
    for (uint d = lane; d < 128u; d += 32u) {
        qb[qBase + d] = mb[qBase + d] * qInv;
        kb[qBase + d] = mb[kBase + d] * kInv;
    }
}

// 9c. FUSED REGISTER-RESIDENT TREE DELTANET RECURRENCE!
//     48 threadgroups x 512 threads (128 cols x 4 row-quarters = 32 floats/thread in registers!)
//     Reads M[activeSlot] ONCE from DRAM! Zero DRAM read-back between passes!
//     Writes M[workSlot[b]] ONCE per node b! Reloads ONLY on tree branch split (at most 1x)!
//     Writes output directly to XT[6144, stride]!
kernel void deltanet_recurrence_tree(
    device const float *qNormed [[buffer(0)]],  // [B, 2048]
    device const float *kNormed [[buffer(1)]],  // [B, 2048]
    device const float *mixed [[buffer(2)]],    // [B, 10240]
    device const float *zAll [[buffer(3)]],     // [B, 6144]
    device const float *aAll [[buffer(4)]],     // [B, 48]
    device const float *bAll [[buffer(5)]],     // [B, 48]
    device const float *aLog [[buffer(6)]],     // [48]
    device const float *dtBias [[buffer(7)]],   // [48]
    device const float *headNorm [[buffer(8)]], // [128]
    device float       *MSlots [[buffer(9)]],   // [2, 48, 128, 128] (ONLY 2 SLOTS = 302 MB total!)
    device half        *outXT [[buffer(10)]],   // XT[6144, stride]
    constant TreeMeta  &T [[buffer(11)]],
    device float       *repK [[buffer(12)]],    // [8, 2048]
    device float       *repV [[buffer(13)]],    // [8, 6144]
    device float       *repA [[buffer(14)]],    // [8, 48]
    device float       *repB [[buffer(15)]],    // [8, 48]
    uint hd [[threadgroup_position_in_grid]],   // 0..47
    uint tid [[thread_index_in_threadgroup]],   // 0..511
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sK[128], sQ[128];
    threadgroup float sRedR[4][128], sRedC[4][128]; // 2+2 KB (zero reuse race!)
    threadgroup float sCss[4];

    uint c = tid & 127u;      // column 0..127
    uint q = tid >> 7;        // quarter 0..3 -> rows [q*32 .. q*32+31]
    uint r0 = q * 32u;
    uint kh = hd / M_DELTA_V_PER_K;
    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;
    ulong hdOff  = (ulong)hd * 16384ul;

    float aLogV = precise::exp(aLog[hd]);
    float dtB   = dtBias[hd];
    float hnC   = headNorm[c];

    // Load M[mActiveSlot] ONCE into 32 registers!
    float mReg[32];
    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) mReg[i] = mSrc[(r0 + i) * 128u + c];
    device float *mScr = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;

    for (uint b = 0u; b < T.B; b++) {
        if (T.isPrefill == 0u && b > 0u && T.parent[b] != int(b - 1u)) {
            // Tree branch split (parent == 0): reload M[node 0] from mScratchSlot!
            #pragma unroll
            for (uint i = 0u; i < 32u; i++) mReg[i] = mScr[(r0 + i) * 128u + c];
        }
        float aV = aAll[b * M_DELTA_VH + hd];
        float bV = bAll[b * M_DELTA_VH + hd];
        float v_c = mixed[(ulong)b * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + c];
        if (q == 0u) {
            float kv = kNormed[(ulong)b * M_DELTA_KS + kh * 128u + c];
            sK[c] = kv;
            sQ[c] = qNormed[(ulong)b * M_DELTA_KS + kh * 128u + c];
            if (T.isPrefill == 0u && T.B > 1u) {
                repV[(ulong)b * M_DELTA_VS + hd * 128u + c] = v_c;
                if (hd == kh * M_DELTA_V_PER_K) repK[(ulong)b * M_DELTA_KS + kh * 128u + c] = kv;
                if (c == 0u) { repA[b * M_DELTA_VH + hd] = aV; repB[b * M_DELTA_VH + hd] = bV; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = deltanet_decay(aLogV, aV + dtB);
        float beta  = precise_sigmoid(bV);

        // Pass 1 in registers: decay + read_q
        float read_q = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) {
            float u = mReg[i] * decay;
            mReg[i] = u;
            read_q += u * sK[r0 + i];
        }
        sRedR[q][c] = read_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float read_c = (sRedR[0][c] + sRedR[1][c]) + (sRedR[2][c] + sRedR[3][c]);
        float corr_c = (v_c - read_c) * beta;

        // Pass 2 in registers! Write to DRAM ONLY ONCE per step (saveNode0 or saveLast)!
        bool doWrite = (b == 0u && T.mSaveNode0 != 0u) || (b == T.B - 1u && T.mSaveLast != 0u);
        float ctx_q = 0.0f;
        if (doWrite) {
            #pragma unroll
            for (uint i = 0u; i < 32u; i++) {
                float u = mReg[i] + sK[r0 + i] * corr_c;
                mReg[i] = u;
                mScr[(r0 + i) * 128u + c] = u;
                ctx_q += u * sQ[r0 + i];
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < 32u; i++) {
                float u = mReg[i] + sK[r0 + i] * corr_c;
                mReg[i] = u;
                ctx_q += u * sQ[r0 + i];
            }
        }
        sRedC[q][c] = ctx_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float ctx_c = 0.0f;
        if (q == 0u) {
            ctx_c = (sRedC[0][c] + sRedC[1][c]) + (sRedC[2][c] + sRedC[3][c]);
            float ss = simd_sum(ctx_c * ctx_c);
            if (lane == 0u) sCss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q == 0u) {
            float tot = (sCss[0] + sCss[1]) + (sCss[2] + sCss[3]);
            float cInv = rsqrt(tot / 128.0f + M_L2_EPS);
            float zVal = zAll[(ulong)b * M_DELTA_VS + hd * 128u + c];
            outXT[(ulong)(hd * 128u + c) * T.stride + b] = half(ctx_c * cInv * hnC * fast_silu(zVal, T.useM4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 9c2. ZERO-BARRIER ZERO-SHMEM SIMD-ROW-PARALLEL DELTANET PREFILL (8 cols/SG, 192 TGs/layer)!
//      Grid: (48 heads, 4 colBlocks of 32, 1), 128 threads (4 SGs), 0 B shmem, 0 barriers!
//      Each SG owns 8 state columns (128x8 = 32 floats/lane as float4 m[8] in registers).
//      Computes decay/beta 32 tokens at a time via simd_broadcast, writes oRaw[B, 6144] to dead bQkv!
//      Dispatched ONLY for linear causal prefill with B >= 16; decode B <= 8 keeps deltanet_recurrence_tree untouched!
kernel void deltanet_prefill_chunk(
    device const float *qNormed [[buffer(0)]],  // [B, 2048]
    device const float *kNormed [[buffer(1)]],  // [B, 2048]
    device const float *mixed [[buffer(2)]],    // [B, 10240]
    device const float *aAll [[buffer(3)]],     // [B, 48]
    device const float *bAll [[buffer(4)]],     // [B, 48]
    device const float *aLog [[buffer(5)]],     // [48]
    device const float *dtBias [[buffer(6)]],   // [48]
    device float       *MSlots [[buffer(7)]],   // [2, 48, 128, 128]
    device float       *oRaw [[buffer(8)]],     // [B, 6144] (reuses dead bQkv!)
    constant TreeMeta  &T [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = hd (0..47), y = colBlock (0..3)
    uint sg [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane [[thread_index_in_simdgroup]]     // 0..31 -> rows [lane*4 .. lane*4+3]
) {
    uint hd = gid.x;
    uint col0 = gid.y * 32u + sg * 8u;
    uint kh = hd / M_DELTA_V_PER_K;
    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;
    ulong hdOff  = (ulong)hd * 16384ul;

    float aLogV = precise::exp(aLog[hd]);
    float dtB   = dtBias[hd];

    // Load 128 x 8 state slice ONCE into registers (float4 m[8] per lane)
    device const float *mSrc = MSlots + (ulong)T.mActiveSlot * mSlotF + hdOff;
    uint r0 = lane * 4u;
    float4 m[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; j++) {
        m[j] = float4(
            mSrc[(r0 + 0u) * 128u + col0 + j],
            mSrc[(r0 + 1u) * 128u + col0 + j],
            mSrc[(r0 + 2u) * 128u + col0 + j],
            mSrc[(r0 + 3u) * 128u + col0 + j]
        );
    }

    for (uint b0 = 0u; b0 < T.B; b0 += 32u) {
        uint blk = min(32u, T.B - b0);
        float myD = (lane < blk)
            ? deltanet_decay(aLogV, aAll[(b0 + lane) * M_DELTA_VH + hd] + dtB)
            : 1.0f;
        float myB = (lane < blk)
            ? precise_sigmoid(bAll[(b0 + lane) * M_DELTA_VH + hd])
            : 0.0f;

        for (uint step = 0u; step < blk; step++) {
            uint b = b0 + step;
            float decay = simd_broadcast(myD, step);
            float beta  = simd_broadcast(myB, step);
            float4 kv = ((device const float4 *)(kNormed + (ulong)b * M_DELTA_KS + kh * 128u))[lane];
            float4 qv = ((device const float4 *)(qNormed + (ulong)b * M_DELTA_KS + kh * 128u))[lane];
            device const float4 *vp = (device const float4 *)(mixed + (ulong)b * M_DELTA_QKV + (2u * M_DELTA_KS) + hd * 128u + col0);
            float4 va = vp[0], vb = vp[1];

            #pragma unroll
            for (uint j = 0u; j < 8u; j++) m[j] *= decay;

            float ra0 = simd_sum(dot(m[0], kv)), ra1 = simd_sum(dot(m[1], kv));
            float ra2 = simd_sum(dot(m[2], kv)), ra3 = simd_sum(dot(m[3], kv));
            float rb0 = simd_sum(dot(m[4], kv)), rb1 = simd_sum(dot(m[5], kv));
            float rb2 = simd_sum(dot(m[6], kv)), rb3 = simd_sum(dot(m[7], kv));

            float4 ca = (va - float4(ra0, ra1, ra2, ra3)) * beta;
            float4 cb = (vb - float4(rb0, rb1, rb2, rb3)) * beta;

            m[0] = fma(kv, ca.x, m[0]); m[1] = fma(kv, ca.y, m[1]);
            m[2] = fma(kv, ca.z, m[2]); m[3] = fma(kv, ca.w, m[3]);
            m[4] = fma(kv, cb.x, m[4]); m[5] = fma(kv, cb.y, m[5]);
            m[6] = fma(kv, cb.z, m[6]); m[7] = fma(kv, cb.w, m[7]);

            float oa0 = simd_sum(dot(m[0], qv)), oa1 = simd_sum(dot(m[1], qv));
            float oa2 = simd_sum(dot(m[2], qv)), oa3 = simd_sum(dot(m[3], qv));
            float ob0 = simd_sum(dot(m[4], qv)), ob1 = simd_sum(dot(m[5], qv));
            float ob2 = simd_sum(dot(m[6], qv)), ob3 = simd_sum(dot(m[7], qv));

            if (lane == 0u) {
                device float4 *op = (device float4 *)(oRaw + (ulong)b * M_DELTA_VS + hd * 128u + col0);
                op[0] = float4(oa0, oa1, oa2, oa3);
                op[1] = float4(ob0, ob1, ob2, ob3);
            }
        }
    }

    if (T.mSaveLast != 0u) {
        device float *mDst = MSlots + (ulong)T.mScratchSlot * mSlotF + hdOff;
        #pragma unroll
        for (uint j = 0u; j < 8u; j++) {
            mDst[(r0 + 0u) * 128u + col0 + j] = m[j].x;
            mDst[(r0 + 1u) * 128u + col0 + j] = m[j].y;
            mDst[(r0 + 2u) * 128u + col0 + j] = m[j].z;
            mDst[(r0 + 3u) * 128u + col0 + j] = m[j].w;
        }
    }
}

// 9c3. Tiled coalesced per-head RMSNorm + SiLU-gate epilogue for DeltaNet prefill!
//      Grid: (48 heads, ceil(B/32), 1), tg = 128 (4 SGs), stages [128][33] half tile for 64B coalesced outXT writes!
kernel void deltanet_chunk_norm_gate(
    device const float *oRaw [[buffer(0)]],     // [B, 6144]
    device const float *zAll [[buffer(1)]],     // [B, 6144]
    device const float *headNorm [[buffer(2)]], // [128]
    device half        *outXT [[buffer(3)]],    // XT[6144, stride]
    constant TreeMeta  &T [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = hd (0..47), y = bBlock (0..ceil(B/32)-1)
    uint sg [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane [[thread_index_in_simdgroup]]     // 0..31
) {
    threadgroup half sTile[128][33];
    uint hd = gid.x;
    uint b0 = gid.y * 32u;
    uint blk = min(32u, T.B - b0);
    float4 hn = ((device const float4 *)headNorm)[lane];
    uint c0 = lane * 4u;

    for (uint m = sg; m < blk; m += 4u) {
        ulong off = (ulong)(b0 + m) * M_DELTA_VS + hd * 128u;
        float4 ov = ((device const float4 *)(oRaw + off))[lane];
        float4 zv = ((device const float4 *)(zAll + off))[lane];
        float ss = simd_sum(dot(ov, ov));
        float cInv = rsqrt(ss / 128.0f + M_L2_EPS);
        sTile[c0 + 0u][m] = half(ov.x * cInv * hn.x * fast_silu(zv.x, T.useM4));
        sTile[c0 + 1u][m] = half(ov.y * cInv * hn.y * fast_silu(zv.y, T.useM4));
        sTile[c0 + 2u][m] = half(ov.z * cInv * hn.z * fast_silu(zv.z, T.useM4));
        sTile[c0 + 3u][m] = half(ov.w * cInv * hn.w * fast_silu(zv.w, T.useM4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < blk) {
        uint st = T.stride;
        uint rowBase = hd * 128u;
        for (uint c = sg; c < 128u; c += 4u) {
            outXT[(ulong)(rowBase + c) * st + (b0 + lane)] = sTile[c][lane];
        }
    }
}

// 9d. Tiny register-resident DeltaNet M commit replay (ONLY on partial accept or tree accept > 1!)
kernel void deltanet_commit_path(
    device const float *repK [[buffer(0)]],     // [8, 2048]
    device const float *repV [[buffer(1)]],     // [8, 6144]
    device const float *repA [[buffer(2)]],     // [8, 48]
    device const float *repB [[buffer(3)]],     // [8, 48]
    device const float *aLog [[buffer(4)]],     // [48]
    device const float *dtBias [[buffer(5)]],   // [48]
    device float       *MSlots [[buffer(6)]],   // [2, 48, 128, 128]
    constant CommitMeta &C [[buffer(7)]],
    uint hd [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sK[128];
    threadgroup float sRed[4][128];
    uint c = tid & 127u;
    uint q = tid >> 7;
    uint r0 = q * 32u;
    uint kh = hd / M_DELTA_V_PER_K;
    ulong mSlotF = (ulong)M_DELTA_VH * 16384ul;
    ulong hdOff  = (ulong)hd * 16384ul;

    float aLogV = precise::exp(aLog[hd]);
    float dtB   = dtBias[hd];

    float mReg[32];
    device const float *mSrc = MSlots + (ulong)C.mActiveSlot * mSlotF + hdOff;
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) mReg[i] = mSrc[(r0 + i) * 128u + c];

    for (uint pi = 0u; pi < C.pathLen; pi++) {
        uint b = C.path[pi];
        if (q == 0u) sK[c] = repK[(ulong)b * M_DELTA_KS + kh * 128u + c];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = deltanet_decay(aLogV, repA[b * M_DELTA_VH + hd] + dtB);
        float beta  = precise_sigmoid(repB[b * M_DELTA_VH + hd]);

        float read_q = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) {
            float u = mReg[i] * decay;
            mReg[i] = u;
            read_q += u * sK[r0 + i];
        }
        sRed[q][c] = read_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float read_c = (sRed[0][c] + sRed[1][c]) + (sRed[2][c] + sRed[3][c]);
        float corr_c = (repV[(ulong)b * M_DELTA_VS + hd * 128u + c] - read_c) * beta;
        #pragma unroll
        for (uint i = 0u; i < 32u; i++) mReg[i] += sK[r0 + i] * corr_c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *mDst = MSlots + (ulong)C.mScratchSlot * mSlotF + hdOff;
    #pragma unroll
    for (uint i = 0u; i < 32u; i++) mDst[(r0 + i) * 128u + c] = mReg[i];
}
