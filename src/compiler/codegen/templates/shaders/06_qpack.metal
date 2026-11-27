// QPack q6/q5/q4 decode + lm_head/embedding kernels.
struct QpP { uint B; uint stride; uint bits; uint pad; };
struct QpMips { uint bIdx; uint stride; uint bits; uint pad; };
struct QpEmb { uint bits; uint rowBytes; uint levels; uint B; };
struct MtpCatQP { uint concatHE; uint B; uint stride; uint copyH0; uint bits; uint rowBytes; uint levels; uint pad; };

inline uint qp_code(device const uchar *row, uint chunk, uint bits, uint pos) {
    uint off = 16u + chunk * bits;
    ulong acc = 0ul;
    for (uint b = 0u; b < bits; b++) acc |= (ulong)row[off + b] << (8u * b);
    ulong mask = (1ul << bits) - 1ul;
    return (uint)((acc >> (pos * bits)) & mask);
}

inline float qp_scale(device const uchar *block, uint g) {
    ushort bits = (ushort)block[g * 2u] | ((ushort)block[g * 2u + 1u] << 8);
    return float(as_type<half>(bits));
}

inline float qp_value(device const uchar *row, uint i, uint bits, constant half *cb) {
    uint sb = i / 512u;
    uint within = i % 512u;
    uint g = within / 64u;
    device const uchar *block = row + sb * (16u + 64u * bits);
    uint chunk = (within % 64u) / 8u;
    return float(cb[qp_code(block, g * 8u + chunk, bits, within % 8u)]) * qp_scale(block, g);
}

kernel void exact_lmhead_qpack_xt(
    device const uchar *Q [[buffer(0)]],
    constant half      *CB [[buffer(1)]],
    device const half  *XT [[buffer(2)]],
    device float       *Out [[buffer(3)]],
    constant QpP       &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[2304];
    threadgroup half *sW = (threadgroup half *)sBuf;
    threadgroup half *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;
    threadgroup half sCB[64];
    for (uint c = tid; c < 64u; c += 128u) sCB[c] = CB[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rBase = tg * 64u;
    uint wr = tid >> 1;
    uint wc = tid & 1u;
    bool validR = (rBase + wr) < M_VOCAB;
    device const uchar *rp =
        Q + (ulong)(rBase + wr) * ((M_HIDDEN / 512u) * (16u + 64u * P.bits));
    uint st = P.stride;
    uint blockBytes = 16u + 64u * P.bits;
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0u; k0 < M_HIDDEN; k0 += 64u) {
        if (validR) {
            uint sb = k0 / 512u;
            uint g = (k0 % 512u) / 64u;
            device const uchar *block = rp + sb * blockBytes;
            float scale = qp_scale(block, g);
            for (uint cc = 0u; cc < 4u; cc++) {
                uint chunk = wc * 4u + cc;
                uint off = 16u + (g * 8u + chunk) * P.bits;
                ulong bitsv = 0ul;
                for (uint b = 0u; b < P.bits; b++) bitsv |= (ulong)block[off + b] << (8u * b);
                ulong mask = (1ul << P.bits) - 1ul;
                for (uint i = 0u; i < 8u; i++) {
                    uint code = (uint)((bitsv >> (i * P.bits)) & mask);
                    sW[wr * 64u + wc * 32u + cc * 8u + i] = half(float(sCB[code]) * scale);
                }
            }
        } else {
            for (uint i = 0u; i < 32u; i++) sW[wr * 64u + wc * 32u + i] = half(0.0h);
        }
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
            for (uint t = 0u; t < 4u; t++) {
                uint idx = tid + t * 128u;
                uint kLocal = idx >> 3;
                uint bIdx = idx & 7u;
                sX[idx] = (bIdx < P.B) ? XT[(ulong)(k0 + kLocal) * st + bIdx] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        uint lr = idx & 63u;
        if (bIdx < P.B && (rBase + lr) < M_VOCAB) {
            Out[(ulong)bIdx * M_VOCAB + rBase + lr] = sO[lr * 8u + bIdx];
        }
    }
}

kernel void mips_probe_qpack_xt(
    device const uchar *Q [[buffer(0)]],
    constant half      *CB [[buffer(1)]],
    device const half  *XT [[buffer(2)]],
    device const uint  *rowMap [[buffer(3)]],
    device const uint  *tokIds [[buffer(4)]],
    device float       *outScores [[buffer(5)]],
    device const uint  *nRowsBuf [[buffer(6)]],
    constant QpMips    &P [[buffer(7)]],
    uint idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (idx >= nRowsBuf[0]) return;
    uint tok = tokIds[rowMap[idx]];
    device const uchar *rp =
        Q + (ulong)tok * ((M_HIDDEN / 512u) * (16u + 64u * P.bits));
    uint nSB = M_HIDDEN / 512u;
    float acc = 0.0f;
    for (uint sb = 0u; sb < nSB; sb++) {
        for (uint g = 0u; g < 8u; g++) {
            device const uchar *block = rp + sb * (16u + 64u * P.bits);
            float scale = qp_scale(block, g);
            for (uint t = 0u; t < 2u; t++) {
                uint j = lane + t * 32u;
                float w = float(CB[qp_code(block, g * 8u + j / 8u, P.bits, j % 8u)]) * scale;
                uint k = sb * 512u + g * 8u + j;
                acc += w * float(XT[(ulong)k * P.stride + P.bIdx]);
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) outScores[idx] = acc;
}

kernel void embed_gather_qpack(
    device const uchar *Q [[buffer(0)]],
    constant half      *CB [[buffer(1)]],
    device const uint  *Toks [[buffer(2)]],
    device float       *Out [[buffer(3)]],
    constant QpEmb     &P [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint b = gid.y;
    if (i >= M_HIDDEN || b >= P.B) return;
    device const uchar *row = Q + (ulong)Toks[b] * P.rowBytes;
    Out[(ulong)b * M_HIDDEN + i] = qp_value(row, i, P.bits, CB);
}

kernel void mtp_concat_norm_gpu_qpack(
    device const uchar *Q [[buffer(0)]],
    constant half      *CB [[buffer(1)]],
    device const uint  *TokIds [[buffer(2)]],
    device const float *H_in [[buffer(3)]],
    device const float *wE [[buffer(4)]],
    device const float *wH [[buffer(5)]],
    device half        *Out [[buffer(6)]],
    constant MtpCatQP  &P [[buffer(7)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sE[8], sH[8];
    uint tok = TokIds[b];
    device const uchar *eRow = Q + (ulong)tok * P.rowBytes;
    device const float *hRow = H_in + (ulong)(P.copyH0 ? 0u : b) * M_HIDDEN;
    float sse = 0.0f, ssh = 0.0f;
    for (uint i = tid; i < M_HIDDEN; i += 256u) {
        float ve = qp_value(eRow, i, P.bits, CB);
        float vh = hRow[i];
        sse += ve * ve;
        ssh += vh * vh;
    }
    sse = simd_sum(sse);
    ssh = simd_sum(ssh);
    if (lane == 0u) { sE[sg] = sse; sH[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float te = sE[0] + sE[1] + sE[2] + sE[3] + sE[4] + sE[5] + sE[6] + sE[7];
        float th = sH[0] + sH[1] + sH[2] + sH[3] + sH[4] + sH[5] + sH[6] + sH[7];
        sE[0] = rsqrt(te / float(M_HIDDEN) + M_RMS_EPS);
        sH[0] = rsqrt(th / float(M_HIDDEN) + M_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invE = sE[0], invH = sH[0];
    uint eOff = P.concatHE ? M_HIDDEN : 0u;
    uint hOff = P.concatHE ? 0u : M_HIDDEN;
    uint st = P.stride;
    for (uint i = tid; i < M_HIDDEN; i += 256u) {
        float ve = qp_value(eRow, i, P.bits, CB);
        Out[(ulong)(eOff + i) * st + b] = half(ve * invE * wE[i]);
        Out[(ulong)(hOff + i) * st + b] = half(hRow[i] * invH * wH[i]);
    }
}
