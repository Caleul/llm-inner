// =========================================================================
// Model-Agnostic Algebraic Experiment Kernels for Metal:
//   - Front 3 (ENABLE_HORIZONTAL_FUSION): 0-ULP Bit-Exact Horizontal Super-Matrix
//     fusing [wQkv, wZ] (2-way) and [wQ, wK, wV] (3-way) sharing XT input.
//   - Front 1 (ENABLE_CROSS_LAYER_COLLAPSE): Dense FP16 & Low-Rank U*V^T
//     Calibrated Cross-Layer Collapse kernels (CLW1 format, shared with CUDA).
// =========================================================================

#if M_ENABLE_HORIZONTAL_FUSION

struct HSuper2P {
    uint rows0, rows1, cols, B;
    uint nSB, tg0, pad0, pad1;
};

struct HSuper3P {
    uint rows0, rows1, rows2, cols;
    uint B, nSB, tg0, tg01;
};

inline void sb512_hsuper_k1_body(
    device const uint4 *SB,
    constant half      *CB16,
    device const half  *X,
    device float       *O,
    uint rows, uint nSB, uint localTg, uint sg, uint lane
) {
    uint r = localTg * 4u + sg;
    if (r >= rows) return;
    uint grp = lane >> 2;
    device const uint4 *rowSB = SB + (ulong)r * nSB * 17u;
    float acc = 0.0f;
    for (uint sb = 0u; sb < nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        half sc = ((device const half *)p)[grp];
        uint2 pk = ((device const uint2 *)(p + 1u))[lane];
        device const half4 *xp = (device const half4 *)(X + sb * 512u + lane * 16u);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half h = 0.0h;
        h = fma(CB16[(pk.x >>  0u) & 15u], x0.x, h);
        h = fma(CB16[(pk.x >>  4u) & 15u], x0.y, h);
        h = fma(CB16[(pk.x >>  8u) & 15u], x0.z, h);
        h = fma(CB16[(pk.x >> 12u) & 15u], x0.w, h);
        h = fma(CB16[(pk.x >> 16u) & 15u], x1.x, h);
        h = fma(CB16[(pk.x >> 20u) & 15u], x1.y, h);
        h = fma(CB16[(pk.x >> 24u) & 15u], x1.z, h);
        h = fma(CB16[(pk.x >> 28u) & 15u], x1.w, h);
        h = fma(CB16[(pk.y >>  0u) & 15u], x2.x, h);
        h = fma(CB16[(pk.y >>  4u) & 15u], x2.y, h);
        h = fma(CB16[(pk.y >>  8u) & 15u], x2.z, h);
        h = fma(CB16[(pk.y >> 12u) & 15u], x2.w, h);
        h = fma(CB16[(pk.y >> 16u) & 15u], x3.x, h);
        h = fma(CB16[(pk.y >> 20u) & 15u], x3.y, h);
        h = fma(CB16[(pk.y >> 24u) & 15u], x3.z, h);
        h = fma(CB16[(pk.y >> 28u) & 15u], x3.w, h);
        acc += float(h) * float(sc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) O[r] = acc;
}

inline void sb512_hsuper_b4_body(
    device const uint4 *SB,
    constant half      *CB16,
    device const half4 *XT,
    device float       *O,
    uint rows, uint B, uint nSB, uint localTg, uint sg, uint lane
) {
    uint r0 = (localTg * 4u + sg) * 4u;
    if (r0 >= rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs;
    device const uint4 *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs;
    device const uint4 *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint sb = 0u; sb < nSB; sb++) {
        device const uint4 *p0 = row0 + sb * 17u;
        device const uint4 *p1 = row1 + sb * 17u;
        device const uint4 *p2 = row2 + sb * 17u;
        device const uint4 *p3 = row3 + sb * 17u;
        float f0 = float(((device const half *)p0)[grp]);
        float f1 = float(((device const half *)p1)[grp]);
        float f2 = float(((device const half *)p2)[grp]);
        float f3 = float(((device const half *)p3)[grp]);
        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];
        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];
        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];
        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];
        device const half4 *xp = XT + sb * 512u + lane * 16u;
        half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            half4 xv = xp[i];
            h0 = fma(CB16[(pk0.x >> (i * 4u)) & 15u], xv, h0);
            h1 = fma(CB16[(pk1.x >> (i * 4u)) & 15u], xv, h1);
            h2 = fma(CB16[(pk2.x >> (i * 4u)) & 15u], xv, h2);
            h3 = fma(CB16[(pk3.x >> (i * 4u)) & 15u], xv, h3);
        }
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            half4 xv = xp[i + 8u];
            h0 = fma(CB16[(pk0.y >> (i * 4u)) & 15u], xv, h0);
            h1 = fma(CB16[(pk1.y >> (i * 4u)) & 15u], xv, h1);
            h2 = fma(CB16[(pk2.y >> (i * 4u)) & 15u], xv, h2);
            h3 = fma(CB16[(pk3.y >> (i * 4u)) & 15u], xv, h3);
        }
        a0 += float4(h0) * f0; a1 += float4(h1) * f1;
        a2 += float4(h2) * f2; a3 += float4(h3) * f3;
    }
    float4 s[4] = {
        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),
        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),
        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),
        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))
    };
    if (lane == 0u) {
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < rows) {
            if (B > 0u) O[r0 + rr] = s[rr].x;
            if (B > 1u) O[rows + r0 + rr] = s[rr].y;
            if (B > 2u) O[2u * rows + r0 + rr] = s[rr].z;
            if (B > 3u) O[3u * rows + r0 + rr] = s[rr].w;
        }
    }
}

inline void sb512_hsuper_b6_body(
    device const uint4 *SB,
    constant half      *CB16,
    device const half4 *XT,
    device float       *O,
    uint rows, uint B, uint nSB, uint localTg, uint sg, uint lane
) {
    uint r0 = (localTg * 4u + sg) * 4u;
    if (r0 >= rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs;
    device const uint4 *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs;
    device const uint4 *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float2 b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    for (uint sb = 0u; sb < nSB; sb++) {
        device const uint4 *p0 = row0 + sb * 17u;
        device const uint4 *p1 = row1 + sb * 17u;
        device const uint4 *p2 = row2 + sb * 17u;
        device const uint4 *p3 = row3 + sb * 17u;
        float f0 = float(((device const half *)p0)[grp]);
        float f1 = float(((device const half *)p1)[grp]);
        float f2 = float(((device const half *)p2)[grp]);
        float f3 = float(((device const half *)p3)[grp]);
        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];
        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];
        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];
        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];
        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;
        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;
        half2 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            half4 xv0 = xp[i * 2u];
            half2 xv1 = xp[i * 2u + 1u].xy;
            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u];
            half w1 = CB16[(pk1.x >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u];
            half w3 = CB16[(pk3.x >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            half4 xv0 = xp[(i + 8u) * 2u];
            half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;
            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u];
            half w1 = CB16[(pk1.y >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u];
            half w3 = CB16[(pk3.y >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        a0 += float4(ha0) * f0; b0 += float2(hb0) * f0;
        a1 += float4(ha1) * f1; b1 += float2(hb1) * f1;
        a2 += float4(ha2) * f2; b2 += float2(hb2) * f2;
        a3 += float4(ha3) * f3; b3 += float2(hb3) * f3;
    }
    float4 sa[4] = {
        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),
        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),
        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),
        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))
    };
    float2 sb2[4] = {
        float2(simd_sum(b0.x), simd_sum(b0.y)),
        float2(simd_sum(b1.x), simd_sum(b1.y)),
        float2(simd_sum(b2.x), simd_sum(b2.y)),
        float2(simd_sum(b3.x), simd_sum(b3.y))
    };
    if (lane == 0u) {
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < rows) {
            if (B > 0u) O[r0 + rr] = sa[rr].x;
            if (B > 1u) O[rows + r0 + rr] = sa[rr].y;
            if (B > 2u) O[2u * rows + r0 + rr] = sa[rr].z;
            if (B > 3u) O[3u * rows + r0 + rr] = sa[rr].w;
            if (B > 4u) O[4u * rows + r0 + rr] = sb2[rr].x;
            if (B > 5u) O[5u * rows + r0 + rr] = sb2[rr].y;
        }
    }
}

inline void sb512_hsuper_b8_body(
    device const uint4 *SB,
    constant half      *CB16,
    device const half4 *XT,
    device float       *O,
    uint rows, uint B, uint nSB, uint localTg, uint sg, uint lane
) {
    uint r0 = (localTg * 4u + sg) * 4u;
    if (r0 >= rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs;
    device const uint4 *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs;
    device const uint4 *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    for (uint sb = 0u; sb < nSB; sb++) {
        device const uint4 *p0 = row0 + sb * 17u;
        device const uint4 *p1 = row1 + sb * 17u;
        device const uint4 *p2 = row2 + sb * 17u;
        device const uint4 *p3 = row3 + sb * 17u;
        float f0 = float(((device const half *)p0)[grp]);
        float f1 = float(((device const half *)p1)[grp]);
        float f2 = float(((device const half *)p2)[grp]);
        float f3 = float(((device const half *)p3)[grp]);
        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane];
        uint2 pk1 = ((device const uint2 *)(p1 + 1u))[lane];
        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane];
        uint2 pk3 = ((device const uint2 *)(p3 + 1u))[lane];
        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;
        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;
        half4 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];
            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u];
            half w1 = CB16[(pk1.x >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u];
            half w3 = CB16[(pk3.x >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        #pragma unroll
        for (uint i = 0; i < 8u; i++) {
            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];
            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u];
            half w1 = CB16[(pk1.y >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u];
            half w3 = CB16[(pk3.y >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        a0 += float4(ha0) * f0; b0 += float4(hb0) * f0;
        a1 += float4(ha1) * f1; b1 += float4(hb1) * f1;
        a2 += float4(ha2) * f2; b2 += float4(hb2) * f2;
        a3 += float4(ha3) * f3; b3 += float4(hb3) * f3;
    }
    float4 sa[4] = {
        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),
        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),
        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),
        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))
    };
    float4 sb4[4] = {
        float4(simd_sum(b0.x), simd_sum(b0.y), simd_sum(b0.z), simd_sum(b0.w)),
        float4(simd_sum(b1.x), simd_sum(b1.y), simd_sum(b1.z), simd_sum(b1.w)),
        float4(simd_sum(b2.x), simd_sum(b2.y), simd_sum(b2.z), simd_sum(b2.w)),
        float4(simd_sum(b3.x), simd_sum(b3.y), simd_sum(b3.z), simd_sum(b3.w))
    };
    if (lane == 0u) {
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < rows) {
            if (B > 0u) O[r0 + rr] = sa[rr].x;
            if (B > 1u) O[rows + r0 + rr] = sa[rr].y;
            if (B > 2u) O[2u * rows + r0 + rr] = sa[rr].z;
            if (B > 3u) O[3u * rows + r0 + rr] = sa[rr].w;
            if (B > 4u) O[4u * rows + r0 + rr] = sb4[rr].x;
            if (B > 5u) O[5u * rows + r0 + rr] = sb4[rr].y;
            if (B > 6u) O[6u * rows + r0 + rr] = sb4[rr].z;
            if (B > 7u) O[7u * rows + r0 + rr] = sb4[rr].w;
        }
    }
}

kernel void sb512_hsuper2_k1(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const half  *X   [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0) sb512_hsuper_k1_body(SB0, CB0, X, O0, P.rows0, P.nSB, tg, sg, lane);
    else            sb512_hsuper_k1_body(SB1, CB1, X, O1, P.rows1, P.nSB, tg - P.tg0, sg, lane);
}

kernel void sb512_hsuper2_b4(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const half4 *XT  [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0) sb512_hsuper_b4_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);
    else            sb512_hsuper_b4_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);
}

kernel void sb512_hsuper2_b6(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const half4 *XT  [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0) sb512_hsuper_b6_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);
    else            sb512_hsuper_b6_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);
}

kernel void sb512_hsuper2_b8(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const half4 *XT  [[buffer(6)]], constant HSuper2P &P [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0) sb512_hsuper_b8_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);
    else            sb512_hsuper_b8_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);
}

kernel void sb512_hsuper3_k1(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],
    device const half  *X   [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0)       sb512_hsuper_k1_body(SB0, CB0, X, O0, P.rows0, P.nSB, tg, sg, lane);
    else if (tg < P.tg01) sb512_hsuper_k1_body(SB1, CB1, X, O1, P.rows1, P.nSB, tg - P.tg0, sg, lane);
    else                  sb512_hsuper_k1_body(SB2, CB2, X, O2, P.rows2, P.nSB, tg - P.tg01, sg, lane);
}

kernel void sb512_hsuper3_b4(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],
    device const half4 *XT  [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0)       sb512_hsuper_b4_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);
    else if (tg < P.tg01) sb512_hsuper_b4_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);
    else                  sb512_hsuper_b4_body(SB2, CB2, XT, O2, P.rows2, P.B, P.nSB, tg - P.tg01, sg, lane);
}

kernel void sb512_hsuper3_b6(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],
    device const half4 *XT  [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0)       sb512_hsuper_b6_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);
    else if (tg < P.tg01) sb512_hsuper_b6_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);
    else                  sb512_hsuper_b6_body(SB2, CB2, XT, O2, P.rows2, P.B, P.nSB, tg - P.tg01, sg, lane);
}

kernel void sb512_hsuper3_b8(
    device const uint4 *SB0 [[buffer(0)]], constant half *CB0 [[buffer(1)]], device float *O0 [[buffer(2)]],
    device const uint4 *SB1 [[buffer(3)]], constant half *CB1 [[buffer(4)]], device float *O1 [[buffer(5)]],
    device const uint4 *SB2 [[buffer(6)]], constant half *CB2 [[buffer(7)]], device float *O2 [[buffer(8)]],
    device const half4 *XT  [[buffer(9)]], constant HSuper3P &P [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    if (tg < P.tg0)       sb512_hsuper_b8_body(SB0, CB0, XT, O0, P.rows0, P.B, P.nSB, tg, sg, lane);
    else if (tg < P.tg01) sb512_hsuper_b8_body(SB1, CB1, XT, O1, P.rows1, P.B, P.nSB, tg - P.tg0, sg, lane);
    else                  sb512_hsuper_b8_body(SB2, CB2, XT, O2, P.rows2, P.B, P.nSB, tg - P.tg01, sg, lane);
}

#endif // M_ENABLE_HORIZONTAL_FUSION

#if M_ENABLE_CROSS_LAYER_COLLAPSE

struct CollapseP {
    uint rows;
    uint cols;
    uint B;
    uint stride;
    uint addRes;
    uint hasBias;
    uint pad0;
    uint pad1;
};

// Dense FP16 GEMM/GEMV for collapsed pair: H_io[b, r] = (addRes ? H_io[b, r] : 0) + Bias[r] + sum_k W[r, k] * XT[k, b]
// Reads W once per <=8 tokens. Handles arbitrary B (decode B=1..8 and prefill B>=16).
kernel void collapse_f16_xt(
    device const half  *W    [[buffer(0)]],
    device const half  *XT   [[buffer(1)]],
    device const float *Bias [[buffer(2)]],
    device float       *Out  [[buffer(3)]],
    constant CollapseP &P    [[buffer(4)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tg * 4u + sg;
    if (r >= P.rows) return;
    device const half *wRow = W + (ulong)r * P.cols;
    float bVal = P.hasBias ? Bias[r] : 0.0f;

    for (uint b0 = 0u; b0 < P.B; b0 += 8u) {
        uint nb = min(8u, P.B - b0);
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint k = lane * 4u; k + 3u < P.cols; k += 128u) {
            half4 wv = *((device const half4 *)(wRow + k));
            float4 wf = float4(wv);
            device const half *x0 = XT + (ulong)(k + 0u) * P.stride + b0;
            device const half *x1 = XT + (ulong)(k + 1u) * P.stride + b0;
            device const half *x2 = XT + (ulong)(k + 2u) * P.stride + b0;
            device const half *x3 = XT + (ulong)(k + 3u) * P.stride + b0;
            for (uint bb = 0u; bb < nb; bb++) {
                acc[bb] += wf.x * float(x0[bb]) + wf.y * float(x1[bb])
                         + wf.z * float(x2[bb]) + wf.w * float(x3[bb]);
            }
        }
        for (uint bb = 0u; bb < nb; bb++) {
            float tot = simd_sum(acc[bb]);
            if (lane == 0u) {
                ulong idx = (ulong)(b0 + bb) * P.rows + r;
                Out[idx] = (P.addRes ? Out[idx] : 0.0f) + tot + bVal;
            }
        }
    }
}

// Low-rank stage 1: MidXT[r, b] = half(sum_k Vt[r, k] * XT[k, b])
kernel void collapse_lr_stage1(
    device const half  *Vt    [[buffer(0)]],
    device const half  *XT    [[buffer(1)]],
    device half        *MidXT [[buffer(2)]],
    constant CollapseP &P     [[buffer(3)]],
    uint tg   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tg * 4u + sg;
    if (r >= P.rows) return;
    device const half *wRow = Vt + (ulong)r * P.cols;

    for (uint b0 = 0u; b0 < P.B; b0 += 8u) {
        uint nb = min(8u, P.B - b0);
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint k = lane * 4u; k + 3u < P.cols; k += 128u) {
            half4 wv = *((device const half4 *)(wRow + k));
            float4 wf = float4(wv);
            device const half *x0 = XT + (ulong)(k + 0u) * P.stride + b0;
            device const half *x1 = XT + (ulong)(k + 1u) * P.stride + b0;
            device const half *x2 = XT + (ulong)(k + 2u) * P.stride + b0;
            device const half *x3 = XT + (ulong)(k + 3u) * P.stride + b0;
            for (uint bb = 0u; bb < nb; bb++) {
                acc[bb] += wf.x * float(x0[bb]) + wf.y * float(x1[bb])
                         + wf.z * float(x2[bb]) + wf.w * float(x3[bb]);
            }
        }
        for (uint bb = 0u; bb < nb; bb++) {
            float tot = simd_sum(acc[bb]);
            if (lane == 0u) {
                MidXT[(ulong)r * P.stride + (b0 + bb)] = half(tot);
            }
        }
    }
}

#endif // M_ENABLE_CROSS_LAYER_COLLAPSE
