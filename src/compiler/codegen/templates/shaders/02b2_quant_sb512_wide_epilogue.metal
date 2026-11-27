// =========================================================================
// F4-T05 — wide fused epilogues (64 x 128 batch tile, 256 threads, 8 SGs).
//
// Same arithmetic as the b64 epilogues (bit-exact), but each weight row is
// dequantized once per 128 batch columns instead of once per 64. Shared memory
// is 32 KB (sO) so the scheduler keeps one TG per core, the same 8 warps/core
// as two b64 TGs, while halving the weight decode traffic.
// =========================================================================

kernel void sb512_res_rm_b128(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half  *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[8192]; // 32 KB: sW 8KB + sX 16KB, reused as sO 32KB
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;
    threadgroup half dummyCb[1];

    uint b0 = tg.x * 128u;
    uint r0 = tg.y * 64u;
    uint st = P.stride;
    bool fullB = (b0 + 128u <= P.B);

    uint lr = tid >> 2;
    uint sub = tid & 3u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;

    uint sr = (sg >> 2) * 32u;
    uint sc = (sg & 3u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half scv = validR ? scPtr[g] : half(0.0h);
            uint2 pk = validR ? ((device const uint2 *)wPtr)[g * 4u + sub] : uint2(0u);
            sb512_load_x<256, 64, 128, 0>(XT, k0, b0, st, fullB ? 1u : 0u, P.B, tid, sX);
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 16u);
            wDst[0] = sb512_cb4<0>(pk.x & 0xffffu, CB16, dummyCb, 0u) * scv;
            wDst[1] = sb512_cb4<0>(pk.x >> 16, CB16, dummyCb, 0u) * scv;
            wDst[2] = sb512_cb4<0>(pk.y & 0xffffu, CB16, dummyCb, 0u) * scv;
            wDst[3] = sb512_cb4<0>(pk.y >> 16, CB16, dummyCb, 0u) * scv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 128u + sc + j * 8u, 128);
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 128u + sc + j * 8u, 128);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 64u * 128u; i += 256u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            ulong idx = (ulong)(b0 + bb) * P.rows + r0 + rr;
            Out[idx] = ResIn[idx] + sO[rr * 128u + bb];
        }
    }
}

kernel void sb512_gate_up_swiglu_b128(
    device const uint4 *SBG  [[buffer(0)]],
    constant half      *CBG  [[buffer(1)]],
    device const uint4 *SBU  [[buffer(2)]],
    constant half      *CBU  [[buffer(3)]],
    device const half  *XT   [[buffer(4)]],
    device half        *Act  [[buffer(5)]],
    constant GemvGateUpP &P  [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile (32 rows)
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[8192]; // 32 KB: sW 8KB + sX 16KB, reused as sO 32KB
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;
    threadgroup half dummyCb[1];

    uint b0 = tg.x * 128u;
    uint r0 = tg.y * 32u;
    uint st = P.stride;
    bool fullB = (b0 + 128u <= P.B);

    uint lr = tid >> 2;          // 0..63: rows 0..31 gate, 32..63 up
    uint sub = tid & 3u;
    bool isUp = (lr >= 32u);
    uint row = lr & 31u;
    bool validR = (r0 + row) < P.rows;
    device const uint4 *rowSB = (isUp ? SBU : SBG) +
                                (ulong)(r0 + row) * (ulong)P.nSB * 17u;

    uint sr = (sg >> 2) * 32u;
    uint sc = (sg & 3u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half scv = validR ? scPtr[g] : half(0.0h);
            uint2 pk = validR ? ((device const uint2 *)wPtr)[g * 4u + sub] : uint2(0u);
            sb512_load_x<256, 64, 128, 0>(XT, k0, b0, st, fullB ? 1u : 0u, P.B, tid, sX);
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 16u);
            constant half *CB = isUp ? CBU : CBG;
            wDst[0] = sb512_cb4<0>(pk.x & 0xffffu, CB, dummyCb, 0u) * scv;
            wDst[1] = sb512_cb4<0>(pk.x >> 16, CB, dummyCb, 0u) * scv;
            wDst[2] = sb512_cb4<0>(pk.y & 0xffffu, CB, dummyCb, 0u) * scv;
            wDst[3] = sb512_cb4<0>(pk.y >> 16, CB, dummyCb, 0u) * scv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 128u + sc + j * 8u, 128);
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 128u + sc + j * 8u, 128);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 128u; i += 256u) {
        uint rr = i >> 7;
        uint bb = i & 127u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            Act[(ulong)(r0 + rr) * st + (b0 + bb)] =
                half(fast_silu(sO[rr * 128u + bb], P.useM4) * sO[(32u + rr) * 128u + bb]);
        }
    }
}

// Wide residual epilogue with K=32 and per-SG scratch: 12 KB shared allows two
// TGs per core (16 warps), unlike the 32 KB sO variant.
kernel void sb512_res_rm_b128e(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half  *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[3072]; // 12 KB: sW[64*32]=4KB + sX[32*128]=8KB
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 1024);
    threadgroup half dummyCb[1];

    uint b0 = tg.x * 128u;
    uint r0 = tg.y * 64u;
    uint st = P.stride;
    bool fullB = (b0 + 128u <= P.B);

    uint lr = tid >> 2;
    uint sub = tid & 3u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;

    uint sr = (sg >> 2) * 32u;
    uint sc = (sg & 3u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint gc = 0u; gc < 16u; gc++) {
            uint kg = gc >> 1;
            uint halfg = gc & 1u;
            uint k0 = sb * 512u + kg * 64u + halfg * 32u;
            half scv = validR ? scPtr[kg] : half(0.0h);
            uint pk = validR ? ((device const uint *)wPtr)[kg * 8u + halfg * 4u + sub] : 0u;
            sb512_load_x<256, 32, 128, 0>(XT, k0, b0, st, fullB ? 1u : 0u, P.B, tid, sX);
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 32u + sub * 8u);
            wDst[0] = sb512_cb4<0>(pk & 0xffffu, CB16, dummyCb, 0u) * scv;
            wDst[1] = sb512_cb4<0>(pk >> 16, CB16, dummyCb, 0u) * scv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 32u + kk, 32);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 128u + sc + j * 8u, 128);
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; j++) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Per-SG transpose scratch in sW (16 SGs x 64 floats = 4 KB, sW is 4 KB).
    threadgroup float *scratch = (threadgroup float *)sW;
    #pragma unroll
    for (uint i = 0u; i < 4u; i++) {
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            threadgroup float *dst = scratch + sg * 64u;
            simdgroup_store(acc[i][j], dst, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = lane; t < 64u; t += 32u) {
                uint m = t & 7u;
                uint n = t >> 3;
                uint bb = b0 + sc + j * 8u + n;
                uint rr = r0 + sr + i * 8u + m;
                if (bb < P.B && rr < P.rows) {
                    ulong idx = (ulong)bb * P.rows + rr;
                    Out[idx] = ResIn[idx] + dst[m * 8u + n];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
