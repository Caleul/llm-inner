// =========================================================================
// F4 — Prefill GEMM experiments (sb512, tile TILE_R x TILE_N).
//
// Every kernel below computes the IDENTICAL arithmetic as sb512_mma_b64_64r:
// 16 half FMAs per lane per SB, half4 * half scale, float accumulation of the
// scaled half partial. Variants change scheduling only, so the reference
// microbenchmark must report bit-exact equality for each one.
// =========================================================================

// Experimental instantiations live behind LLM_SB512_EXP; the two production
// kernels at the end of this file are always compiled.

// --- codebook source ---
// 0 = constant (baseline), 1 = threadgroup copy, 2 = simd_shuffle registers.
template <int CB_MODE>
static inline half sb512_cb_lookup(uint idx, constant half *CB16, threadgroup const half *tcb,
                                   uint cbU) {
    if (CB_MODE == 1) {
        return tcb[idx];
    }
    if (CB_MODE == 2) {
        uint u = simd_shuffle(cbU, ushort(idx >> 1));
        half2 h2 = as_type<half2>(u);
        return (idx & 1u) ? h2.y : h2.x;
    }
    return CB16[idx];
}

template <int CB_MODE>
static inline half4 sb512_cb4(uint bits, constant half *CB16, threadgroup const half *tcb,
                              uint cbU) {
    return half4(
        sb512_cb_lookup<CB_MODE>((bits >> 0u) & 15u, CB16, tcb, cbU),
        sb512_cb_lookup<CB_MODE>((bits >> 4u) & 15u, CB16, tcb, cbU),
        sb512_cb_lookup<CB_MODE>((bits >> 8u) & 15u, CB16, tcb, cbU),
        sb512_cb_lookup<CB_MODE>((bits >> 12u) & 15u, CB16, tcb, cbU));
}

// Decodes one KCHUNK slice of a 64-column group into sW.
template <int TILE_R, int KCHUNK, int DEC, int CB_MODE, int PAD>
static inline void sb512_decode_w(device const uint4 *p, uint kg, uint sub, half scv, uint tid,
                                  constant half *CB16, threadgroup const half *tcb, uint cbU,
                                  threadgroup half *sW, uint lr) {
    constexpr int TPR = DEC / TILE_R;        // threads per row
    constexpr int HPC = KCHUNK / TPR;        // halfs per thread
    constexpr int UN = HPC / 8;              // packed uints per thread
    if (tid >= uint(DEC)) return;
    uint seg = tid & uint(TPR - 1u);
    device const uint *wu = (device const uint *)(p + 1u) + kg * 8u + sub * uint(KCHUNK / 8);
    threadgroup half4 *dst =
        (threadgroup half4 *)(sW + lr * uint(KCHUNK + PAD) + seg * uint(HPC));
    if (UN == 4) {
        uint4 pk = ((device const uint4 *)wu)[seg];
        dst[0] = sb512_cb4<CB_MODE>(pk.x & 0xffffu, CB16, tcb, cbU) * scv;
        dst[1] = sb512_cb4<CB_MODE>(pk.x >> 16, CB16, tcb, cbU) * scv;
        dst[2] = sb512_cb4<CB_MODE>(pk.y & 0xffffu, CB16, tcb, cbU) * scv;
        dst[3] = sb512_cb4<CB_MODE>(pk.y >> 16, CB16, tcb, cbU) * scv;
        dst[4] = sb512_cb4<CB_MODE>(pk.z & 0xffffu, CB16, tcb, cbU) * scv;
        dst[5] = sb512_cb4<CB_MODE>(pk.z >> 16, CB16, tcb, cbU) * scv;
        dst[6] = sb512_cb4<CB_MODE>(pk.w & 0xffffu, CB16, tcb, cbU) * scv;
        dst[7] = sb512_cb4<CB_MODE>(pk.w >> 16, CB16, tcb, cbU) * scv;
    } else if (UN == 2) {
        uint2 pk = ((device const uint2 *)wu)[seg];
        dst[0] = sb512_cb4<CB_MODE>(pk.x & 0xffffu, CB16, tcb, cbU) * scv;
        dst[1] = sb512_cb4<CB_MODE>(pk.x >> 16, CB16, tcb, cbU) * scv;
        dst[2] = sb512_cb4<CB_MODE>(pk.y & 0xffffu, CB16, tcb, cbU) * scv;
        dst[3] = sb512_cb4<CB_MODE>(pk.y >> 16, CB16, tcb, cbU) * scv;
    } else if (UN == 1) {
        uint pk = wu[seg];
        dst[0] = sb512_cb4<CB_MODE>(pk & 0xffffu, CB16, tcb, cbU) * scv;
        dst[1] = sb512_cb4<CB_MODE>(pk >> 16, CB16, tcb, cbU) * scv;
    } else {
        uint pk = wu[seg >> 1];
        uint bits = (seg & 1u) ? (pk >> 16) : (pk & 0xffffu);
        dst[0] = sb512_cb4<CB_MODE>(bits, CB16, tcb, cbU) * scv;
    }
}

// X staging for THREADS over a KCHUNK x TILE_N slice.
template <int THREADS, int KCHUNK, int TILE_N, int PAD>
static inline void sb512_load_x(device const half *XT, uint k0, uint b0, uint st, uint fullB,
                                uint B, uint tid, threadgroup half *sX) {
    constexpr int XS = TILE_N + PAD;
    constexpr int B4 = TILE_N / 4;
    constexpr int XITER = KCHUNK * TILE_N / (4 * THREADS);
    if (fullB) {
        #pragma unroll
        for (int t = 0; t < XITER; t++) {
            uint idx4 = tid + uint(t * THREADS);
            uint kl = idx4 / uint(B4);
            uint b4 = idx4 % uint(B4);
            ((threadgroup half4 *)(sX + kl * uint(XS)))[b4] =
                ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];
        }
    } else {
        #pragma unroll
        for (int t = 0; t < XITER; t++) {
            uint idx4 = tid + uint(t * THREADS);
            uint kl = idx4 / uint(B4);
            uint b4 = idx4 % uint(B4);
            uint bBase = b0 + b4 * 4u;
            half4 xv;
            if (bBase + 3u < B) {
                xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];
            } else {
                ulong xRow = (ulong)(k0 + kl) * st;
                xv = half4((bBase < B) ? XT[xRow + bBase] : half(0.0h),
                           (bBase + 1u < B) ? XT[xRow + bBase + 1u] : half(0.0h),
                           (bBase + 2u < B) ? XT[xRow + bBase + 2u] : half(0.0h),
                           (bBase + 3u < B) ? XT[xRow + bBase + 3u] : half(0.0h));
            }
            ((threadgroup half4 *)(sX + kl * uint(XS)))[b4] = xv;
        }
    }
}

template <int THREADS, int TILE_R, int SGR, int SGC, int TILE_N, int KCHUNK, int CB_MODE,
          int EPI, int PAD, int DEC>
static inline void sb512_tile_body(device const uint4 *SB, constant half *CB16,
                                   device const half *XT, device float *O, constant GemvP &P,
                                   uint2 tg, uint sg, uint tid, threadgroup half *sW,
                                   threadgroup half *sX, threadgroup float *sO,
                                   threadgroup half *tcb) {
    constexpr int ACCR = TILE_R / (SGR * 8);
    constexpr int ACCC = TILE_N / (SGC * 8);
    constexpr int WS = KCHUNK + PAD;
    constexpr int XS = TILE_N + PAD;
    constexpr int SUBS = 64 / KCHUNK;

    uint b0 = tg.x * uint(TILE_N);
    uint r0 = tg.y * uint(TILE_R);
    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);
    bool fullB = (b0 + uint(TILE_N) <= P.B);

    uint lr = tid / uint(DEC / TILE_R);
    uint lane = tid & 31u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;

    uint cbU = 0u;
    if (CB_MODE == 2 && lane < 8u) {
        cbU = ((constant const uint *)CB16)[lane];
    }
    if (CB_MODE == 1) {
        if (tid < 16u) tcb[tid] = CB16[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sr = (sg / uint(SGC)) * uint(TILE_R / SGR);
    uint sc = (sg % uint(SGC)) * uint(TILE_N / SGC);

    simdgroup_float8x8 acc[ACCR][ACCC];
    #pragma unroll
    for (int i = 0; i < ACCR; i++) {
        #pragma unroll
        for (int j = 0; j < ACCC; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        for (uint gc = 0u; gc < 8u * uint(SUBS); gc++) {
            uint kg = gc / uint(SUBS);
            uint sub = gc % uint(SUBS);
            uint k0 = sb * 512u + kg * 64u + sub * uint(KCHUNK);
            half scv = validR ? scPtr[kg] : half(0.0h);
            sb512_load_x<THREADS, KCHUNK, TILE_N, PAD>(XT, k0, b0, st, fullB ? 1u : 0u, P.B,
                                                        tid, sX);
            sb512_decode_w<TILE_R, KCHUNK, DEC, CB_MODE, PAD>(p, kg, sub, scv, tid, CB16, tcb,
                                                              cbU, sW, lr);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < uint(KCHUNK); kk += 8u) {
                simdgroup_half8x8 a[ACCR], b[ACCC];
                #pragma unroll
                for (int i = 0; i < ACCR; i++) {
                    simdgroup_load(a[i], sW + (sr + uint(i) * 8u) * uint(WS) + kk, WS);
                }
                #pragma unroll
                for (int j = 0; j < ACCC; j++) {
                    simdgroup_load(b[j], sX + kk * uint(XS) + sc + uint(j) * 8u, XS);
                }
                #pragma unroll
                for (int i = 0; i < ACCR; i++) {
                    #pragma unroll
                    for (int j = 0; j < ACCC; j++) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (EPI == 1) {
        // Epilogue without sO: each SG reuses its slice of sW as a 64-float
        // transpose scratch, then copies transposed 8x8 blocks to global.
        constexpr int NR = TILE_R / SGR;
        constexpr int NC = TILE_N / SGC;
        threadgroup float *scratch = (threadgroup float *)sW;
        #pragma unroll
        for (int i = 0; i < ACCR; i++) {
            #pragma unroll
            for (int j = 0; j < ACCC; j++) {
                threadgroup float *dst = scratch + uint(sg) * 64u;
                simdgroup_store(acc[i][j], dst, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint t = lane; t < 64u; t += 32u) {
                    uint m = t >> 3;
                    uint n = t & 7u;
                    if ((b0 + sc + uint(j) * 8u + n) < P.B &&
                        (r0 + sr + uint(i) * 8u + m) < P.rows) {
                        O[(ulong)(b0 + sc + uint(j) * 8u + n) * P.rows +
                          (r0 + sr + uint(i) * 8u + m)] = dst[t];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    #pragma unroll
    for (int i = 0; i < ACCR; i++) {
        #pragma unroll
        for (int j = 0; j < ACCC; j++) {
            simdgroup_store(acc[i][j],
                            sO + (sr + uint(i) * 8u) * uint(TILE_N) + sc + uint(j) * 8u, TILE_N);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int COUNT = TILE_R * TILE_N;
    for (int i = 0; i < COUNT / THREADS; i++) {
        uint idx = tid + uint(i * THREADS);
        uint bb = idx / uint(TILE_R);
        uint rr = idx % uint(TILE_R);
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * uint(TILE_N) + bb];
        }
    }
}

#define SB512_EXP_BUF(TILE_R, TILE_N, KCHUNK, PAD, EPI)                                        \
    ((EPI) ? ((TILE_R * (KCHUNK + (PAD)) + (KCHUNK) * ((TILE_N) + (PAD))) / 2)                  \
           : (((TILE_R * (TILE_N)) >                                                           \
               ((TILE_R * (KCHUNK + (PAD)) + (KCHUNK) * ((TILE_N) + (PAD))) / 2))              \
                  ? (TILE_R * (TILE_N))                                                        \
                  : ((TILE_R * (KCHUNK + (PAD)) + (KCHUNK) * ((TILE_N) + (PAD))) / 2)))

#define SB512_EXP_KERNEL(NAME, THREADS, TILE_R, SGR, SGC, TILE_N, KCHUNK, CBM, EPI, PAD, DEC) \
    kernel void NAME(device const uint4 *SB [[buffer(0)]],                                    \
                     constant half *CB16 [[buffer(1)]],                                       \
                     device const half *XT [[buffer(2)]],                                     \
                     device float *O [[buffer(3)]],                                           \
                     constant GemvP &P [[buffer(4)]],                                         \
                     uint2 tg [[threadgroup_position_in_grid]],                               \
                     uint sg [[simdgroup_index_in_threadgroup]],                              \
                     uint tid [[thread_index_in_threadgroup]]) {                              \
        threadgroup float sBuf[SB512_EXP_BUF(TILE_R, TILE_N, KCHUNK, PAD, EPI)];               \
        threadgroup half tcb[((CBM) == 1) ? 16 : 1];                                          \
        threadgroup half *sW = (threadgroup half *)sBuf;                                      \
        threadgroup half *sX = sW + uint(TILE_R) * uint(KCHUNK + (PAD));                      \
        sb512_tile_body<THREADS, TILE_R, SGR, SGC, TILE_N, KCHUNK, CBM, EPI, PAD, DEC>(       \
            SB, CB16, XT, O, P, tg, sg, tid, sW, sX, sBuf, tcb);                              \
    }

#if defined(LLM_SB512_EXP) && LLM_SB512_EXP

// T01: 512 threads / 16 SGs / 2x2 accumulators.
SB512_EXP_KERNEL(sb512_exp_t512_c, 512, 64, 4, 4, 64, 64, 0, 0, 0, 512)
SB512_EXP_KERNEL(sb512_exp_t512_c_dec256, 512, 64, 4, 4, 64, 64, 0, 0, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t512_c_dec128, 512, 64, 4, 4, 64, 64, 0, 0, 0, 128)
// Occupancy-oriented geometry: 256 threads / 8 SGs / 4x2 accumulators.
SB512_EXP_KERNEL(sb512_exp_t256_c, 256, 64, 2, 4, 64, 64, 0, 0, 0, 256)
// 512 threads with a 64x128 tile so one TG does two 64x64 tiles' work.
SB512_EXP_KERNEL(sb512_exp_t512n128_c, 512, 64, 4, 4, 128, 64, 0, 0, 0, 512)
SB512_EXP_KERNEL(sb512_exp_t512n128_epi, 512, 64, 4, 4, 128, 64, 0, 1, 0, 512)
// Large tile: 512 threads, 128x128, 4x4 accs per SG, 32 KB shared, 1 TG/core.
SB512_EXP_KERNEL(sb512_exp_t512_128x128_epi, 512, 128, 4, 4, 128, 64, 0, 1, 0, 512)
// K-split: 8 KB / 4 TGs per core and 12 KB / 2 TGs per core.
SB512_EXP_KERNEL(sb512_exp_t128_k32, 128, 64, 2, 2, 64, 32, 0, 1, 0, 128)
SB512_EXP_KERNEL(sb512_exp_t256n128_k32, 256, 64, 2, 4, 128, 32, 0, 1, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t256n128_k16, 256, 64, 2, 4, 128, 16, 0, 1, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t256n128_k64, 256, 64, 2, 4, 128, 64, 0, 1, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t512n256_k32, 512, 64, 4, 4, 256, 32, 0, 1, 0, 512)
SB512_EXP_KERNEL(sb512_exp_t512n256_k32_dec256, 512, 64, 4, 4, 256, 32, 0, 1, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t512n256_k16, 512, 64, 4, 4, 256, 16, 0, 1, 0, 512)
// T02: codebook A/B at 128/256/512 threads.
SB512_EXP_KERNEL(sb512_exp_t512_tgcb, 512, 64, 4, 4, 64, 64, 1, 0, 0, 512)
SB512_EXP_KERNEL(sb512_exp_t256_tgcb, 256, 64, 2, 4, 64, 64, 1, 0, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t128_tgcb, 128, 64, 2, 2, 64, 64, 1, 0, 0, 128)
SB512_EXP_KERNEL(sb512_exp_t512_shuf, 512, 64, 4, 4, 64, 64, 2, 0, 0, 512)
SB512_EXP_KERNEL(sb512_exp_t256_shuf, 256, 64, 2, 4, 64, 64, 2, 0, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t128_shuf, 128, 64, 2, 2, 64, 64, 2, 0, 0, 128)
// T03: per-SG epilogue (no sO) and sW/sX padding.
SB512_EXP_KERNEL(sb512_exp_t512_epi, 512, 64, 4, 4, 64, 64, 0, 1, 0, 512)
SB512_EXP_KERNEL(sb512_exp_t256_epi, 256, 64, 2, 4, 64, 64, 0, 1, 0, 256)
SB512_EXP_KERNEL(sb512_exp_t128_epi, 128, 64, 2, 2, 64, 64, 0, 1, 0, 128)
SB512_EXP_KERNEL(sb512_exp_t512_pad8, 512, 64, 4, 4, 64, 64, 0, 0, 8, 512)
SB512_EXP_KERNEL(sb512_exp_t256_pad8, 256, 64, 2, 4, 64, 64, 0, 0, 8, 256)
SB512_EXP_KERNEL(sb512_exp_t128_pad8, 128, 64, 2, 2, 64, 64, 0, 0, 8, 128)
SB512_EXP_KERNEL(sb512_exp_t256_epi_pad8, 256, 64, 2, 4, 64, 64, 0, 1, 8, 256)

// T06: FP16 accumulation (simdgroup_half8x8) with the baseline schedule.
kernel void sb512_exp_t128_hacc(
    device const uint4 *SB [[buffer(0)]],
    constant half *CB16 [[buffer(1)]],
    device const half *XT [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant GemvP &P [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[4096];
    threadgroup half *sW = (threadgroup half *)sBuf;
    threadgroup half *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup half *sOh = (threadgroup half *)sBuf;

    uint b0 = tg.x * 64u;
    uint r0 = tg.y * 64u;
    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);
    bool fullB = (b0 + 64u <= P.B);
    uint lr = tid >> 1;
    uint sub = tid & 1u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;
    uint sr = (sg >> 1) * 32u;
    uint sc = (sg & 1u) * 32u;

    simdgroup_half8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<half, 8, 8>(half(0.0h));
        }
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half scv = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            if (fullB) {
                #pragma unroll
                for (uint t = 0u; t < 8u; t++) {
                    uint idx4 = tid + t * 128u;
                    uint kl = idx4 >> 4;
                    uint b4 = idx4 & 15u;
                    ((threadgroup half4 *)(sX + kl * 64u))[b4] =
                        ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];
                }
            } else {
                #pragma unroll
                for (uint t = 0u; t < 8u; t++) {
                    uint idx4 = tid + t * 128u;
                    uint kl = idx4 >> 4;
                    uint b4 = idx4 & 15u;
                    uint bBase = b0 + b4 * 4u;
                    half4 xv;
                    if (bBase + 3u < P.B) {
                        xv = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];
                    } else {
                        ulong xRow = (ulong)(k0 + kl) * st;
                        xv = half4((bBase < P.B) ? XT[xRow + bBase] : half(0.0h),
                                   (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                                   (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                                   (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));
                    }
                    ((threadgroup half4 *)(sX + kl * 64u))[b4] = xv;
                }
            }
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);
            wDst[0] = sb512_cb4<0>(pk.x & 0xffffu, CB16, 0, 0u) * scv;
            wDst[1] = sb512_cb4<0>(pk.x >> 16, CB16, 0, 0u) * scv;
            wDst[2] = sb512_cb4<0>(pk.y & 0xffffu, CB16, 0, 0u) * scv;
            wDst[3] = sb512_cb4<0>(pk.y >> 16, CB16, 0, 0u) * scv;
            wDst[4] = sb512_cb4<0>(pk.z & 0xffffu, CB16, 0, 0u) * scv;
            wDst[5] = sb512_cb4<0>(pk.z >> 16, CB16, 0, 0u) * scv;
            wDst[6] = sb512_cb4<0>(pk.w & 0xffffu, CB16, 0, 0u) * scv;
            wDst[7] = sb512_cb4<0>(pk.w >> 16, CB16, 0, 0u) * scv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) simdgroup_load(a[i], sW + (sr + uint(i) * 8u) * 64u + kk, 64);
                #pragma unroll
                for (int j = 0; j < 4; j++) simdgroup_load(b[j], sX + kk * 64u + sc + uint(j) * 8u, 64);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], sOh + (sr + uint(i) * 8u) * 64u + sc + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4096u; i += 128u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = float(sOh[rr * 64u + bb]);
        }
    }
}

// T04: 128-thread software reorder — issue X + W global loads, decode W into
// registers, then write both stages. Keeps 16 KB shared / 2 TGs per core.
kernel void sb512_exp_t128_reorder(
    device const uint4 *SB [[buffer(0)]],
    constant half *CB16 [[buffer(1)]],
    device const half *XT [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant GemvP &P [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[4096];
    threadgroup half *sW = (threadgroup half *)sBuf;
    threadgroup half *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint b0 = tg.x * 64u;
    uint r0 = tg.y * 64u;
    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);
    bool fullB = (b0 + 64u <= P.B);
    uint lr = tid >> 1;
    uint sub = tid & 1u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;
    uint sr = (sg >> 1) * 32u;
    uint sc = (sg & 1u) * 32u;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            // Issue both global loads first.
            half scv = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            half4 xr[8];
            #pragma unroll
            for (uint t = 0u; t < 8u; t++) {
                uint idx4 = tid + t * 128u;
                uint kl = idx4 >> 4;
                uint b4 = idx4 & 15u;
                uint bBase = b0 + b4 * 4u;
                if (fullB || bBase + 3u < P.B) {
                    xr[t] = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4];
                } else {
                    ulong xRow = (ulong)(k0 + kl) * st;
                    xr[t] = half4(
                        (bBase < P.B) ? XT[xRow + bBase] : half(0.0h),
                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));
                }
            }
            // Decode the weight while the X loads are in flight.
            half4 wr[8];
            wr[0] = sb512_cb4<0>(pk.x & 0xffffu, CB16, 0, 0u) * scv;
            wr[1] = sb512_cb4<0>(pk.x >> 16, CB16, 0, 0u) * scv;
            wr[2] = sb512_cb4<0>(pk.y & 0xffffu, CB16, 0, 0u) * scv;
            wr[3] = sb512_cb4<0>(pk.y >> 16, CB16, 0, 0u) * scv;
            wr[4] = sb512_cb4<0>(pk.z & 0xffffu, CB16, 0, 0u) * scv;
            wr[5] = sb512_cb4<0>(pk.z >> 16, CB16, 0, 0u) * scv;
            wr[6] = sb512_cb4<0>(pk.w & 0xffffu, CB16, 0, 0u) * scv;
            wr[7] = sb512_cb4<0>(pk.w >> 16, CB16, 0, 0u) * scv;
            #pragma unroll
            for (uint t = 0u; t < 8u; t++) {
                uint idx4 = tid + t * 128u;
                uint kl = idx4 >> 4;
                uint b4 = idx4 & 15u;
                ((threadgroup half4 *)(sX + kl * 64u))[b4] = xr[t];
            }
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);
            #pragma unroll
            for (uint t = 0u; t < 8u; t++) wDst[t] = wr[t];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (int i = 0; i < 4; i++) simdgroup_load(a[i], sW + (sr + uint(i) * 8u) * 64u + kk, 64);
                #pragma unroll
                for (int j = 0; j < 4; j++) simdgroup_load(b[j], sX + kk * 64u + sc + uint(j) * 8u, 64);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    #pragma unroll
                    for (int j = 0; j < 4; j++) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            simdgroup_store(acc[i][j], sO + (sr + uint(i) * 8u) * 64u + sc + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4096u; i += 128u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * 64u + bb];
        }
    }
}

// T04: 32 KB double buffer (2 x 16 KB), 512 threads, 1 TG per core. Global
// loads for the next group are issued before the current MMA and their shared
// stores happen after it, so DRAM latency overlaps the tensor pipeline.
kernel void sb512_exp_t512_db(
    device const uint4 *SB [[buffer(0)]],
    constant half *CB16 [[buffer(1)]],
    device const half *XT [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant GemvP &P [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[8192]; // 32 KB: 2 x (sW 8 KB + sX 8 KB)
    threadgroup half *stageW[2] = {(threadgroup half *)sBuf, (threadgroup half *)(sBuf + 4096)};
    threadgroup half *stageX[2] = {(threadgroup half *)(sBuf + 2048),
                                   (threadgroup half *)(sBuf + 6144)};
    threadgroup float *sO = sBuf;

    uint b0 = tg.x * 64u;
    uint r0 = tg.y * 64u;
    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);
    bool fullB = (b0 + 64u <= P.B);
    uint lr = tid >> 3;
    uint s8 = tid & 7u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;
    uint sr = (sg >> 2) * 16u;
    uint sc = (sg & 3u) * 16u;

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // Register stage for one group.
    uint pkReg = 0u;
    half scReg = half(0.0h);
    half4 xr0, xr1;

    device const uint4 *p0 = rowSB;
    device const half *sc0 = (device const half *)p0;
    device const uint *w0 = (device const uint *)(p0 + 1u);
    pkReg = validR ? w0[0 * 8u + s8] : 0u;
    scReg = validR ? sc0[0] : half(0.0h);
    {
        uint kl = tid >> 3;
        uint b4 = tid & 7u;
        uint bBase = b0 + b4 * 8u;
        if (fullB || bBase + 7u < P.B) {
            xr0 = ((device const half4 *)(XT + (ulong)(0u + kl) * st + b0))[b4 * 2u];
            xr1 = ((device const half4 *)(XT + (ulong)(0u + kl) * st + b0))[b4 * 2u + 1u];
        } else {
            ulong xRow = (ulong)(0u + kl) * st;
            xr0 = half4((bBase < P.B) ? XT[xRow + bBase] : half(0.0h),
                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));
            xr1 = half4((bBase + 4u < P.B) ? XT[xRow + bBase + 4u] : half(0.0h),
                        (bBase + 5u < P.B) ? XT[xRow + bBase + 5u] : half(0.0h),
                        (bBase + 6u < P.B) ? XT[xRow + bBase + 6u] : half(0.0h),
                        (bBase + 7u < P.B) ? XT[xRow + bBase + 7u] : half(0.0h));
        }
    }

    // Store stage 0.
    {
        threadgroup half4 *wDst = (threadgroup half4 *)(stageW[0] + lr * 64u + s8 * 8u);
        wDst[0] = sb512_cb4<0>(pkReg & 0xffffu, CB16, 0, 0u) * scReg;
        wDst[1] = sb512_cb4<0>(pkReg >> 16, CB16, 0, 0u) * scReg;
        uint kl = tid >> 3;
        uint b4 = tid & 7u;
        ((threadgroup half4 *)(stageX[0] + kl * 64u))[b4 * 2u] = xr0;
        ((threadgroup half4 *)(stageX[0] + kl * 64u))[b4 * 2u + 1u] = xr1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint groups = P.nSB * 8u;
    for (uint gi = 0u; gi < groups; gi++) {
        uint stage = gi & 1u;
        uint next = gi + 1u;
        if (next < groups) {
            uint g = next & 7u;
            device const uint4 *p = rowSB + (next >> 3) * 17u;
            half scv = validR ? ((device const half *)p)[g] : half(0.0h);
            uint pk = validR ? ((device const uint *)(p + 1u))[g * 8u + s8] : 0u;
            uint k0 = (next >> 3) * 512u + g * 64u;
            uint kl = tid >> 3;
            uint b4 = tid & 7u;
            uint bBase = b0 + b4 * 8u;
            half4 n0, n1;
            if (fullB || bBase + 7u < P.B) {
                n0 = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4 * 2u];
                n1 = ((device const half4 *)(XT + (ulong)(k0 + kl) * st + b0))[b4 * 2u + 1u];
            } else {
                ulong xRow = (ulong)(k0 + kl) * st;
                n0 = half4((bBase < P.B) ? XT[xRow + bBase] : half(0.0h),
                           (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                           (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                           (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h));
                n1 = half4((bBase + 4u < P.B) ? XT[xRow + bBase + 4u] : half(0.0h),
                           (bBase + 5u < P.B) ? XT[xRow + bBase + 5u] : half(0.0h),
                           (bBase + 6u < P.B) ? XT[xRow + bBase + 6u] : half(0.0h),
                           (bBase + 7u < P.B) ? XT[xRow + bBase + 7u] : half(0.0h));
            }
            pkReg = pk;
            scReg = scv;
            xr0 = n0;
            xr1 = n1;

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0m, b1m;
                simdgroup_load(a0, stageW[stage] + (sr) * 64u + kk, 64);
                simdgroup_load(a1, stageW[stage] + (sr + 8u) * 64u + kk, 64);
                simdgroup_load(b0m, stageX[stage] + kk * 64u + sc, 64);
                simdgroup_load(b1m, stageX[stage] + kk * 64u + sc + 8u, 64);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0m, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1m, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0m, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1m, acc[1][1]);
            }

            threadgroup half4 *wDst = (threadgroup half4 *)(stageW[stage ^ 1u] + lr * 64u + s8 * 8u);
            wDst[0] = sb512_cb4<0>(pkReg & 0xffffu, CB16, 0, 0u) * scReg;
            wDst[1] = sb512_cb4<0>(pkReg >> 16, CB16, 0, 0u) * scReg;
            ((threadgroup half4 *)(stageX[stage ^ 1u] + kl * 64u))[b4 * 2u] = xr0;
            ((threadgroup half4 *)(stageX[stage ^ 1u] + kl * 64u))[b4 * 2u + 1u] = xr1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0m, b1m;
                simdgroup_load(a0, stageW[stage] + (sr) * 64u + kk, 64);
                simdgroup_load(a1, stageW[stage] + (sr + 8u) * 64u + kk, 64);
                simdgroup_load(b0m, stageX[stage] + kk * 64u + sc, 64);
                simdgroup_load(b1m, stageX[stage] + kk * 64u + sc + 8u, 64);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0m, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1m, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0m, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1m, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            simdgroup_store(acc[i][j], sO + (sr + uint(i) * 8u) * 64u + sc + uint(j) * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 4096u; i += 512u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * 64u + bb];
        }
    }
}

#endif // LLM_SB512_EXP

// =========================================================================
// F4 production kernels. Bit-exact with sb512_mma_b64_64r (verified by
// scripts/metal/prefill-bench.ts) and selected by encode_sb512 for B >= 128.
// 64x128: 256 threads / 8 SGs / 32x32 per SG / 24 KB shared / 1 TG per core.
// 64x256: 512 threads / 16 SGs / 16x64 per SG / 20 KB shared / 1 TG per core.
// =========================================================================
SB512_EXP_KERNEL(sb512_mma_b64_128r, 256, 64, 2, 4, 128, 64, 0, 1, 0, 256)
