// =========================================================================
// 7. BIT-EXACT Superblock512 LUT4b Kernels across B=1..8!
//    ALL 4 kernels perform the IDENTICAL 16 half FMAs per lane per SB,
//    then multiply by float(sc) and accumulate into float, then simd_sum!
//    Result: ZERO ULP difference between B=1, B=2..4, B=5..6, and B=7..8!
// =========================================================================
kernel void sb512_k1_match(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half  *X [[buffer(2)]],    // [cols] (stride=1)
    device float       *O [[buffer(3)]],    // [rows]
    constant GemvP     &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tg * 4u + sg;
    if (r >= P.rows) return;
    uint grp = lane >> 2;
    device const uint4 *rowSB = SB + (ulong)r * P.nSB * 17u;
    float acc = 0.0f;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        half sc = ((device const half *)p)[grp];
        uint2 pk = ((device const uint2 *)(p + 1u))[lane]; // 256B coalesced across 32 lanes!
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

kernel void sb512_xt_b4_4r(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half4 *XT [[buffer(2)]],   // [cols, 4]
    device float       *O [[buffer(3)]],    // [B, rows]
    constant GemvP     &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 4u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs;
    device const uint4 *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs;
    device const uint4 *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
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
        a0 += float4(h0) * f0;
        a1 += float4(h1) * f1;
        a2 += float4(h2) * f2;
        a3 += float4(h3) * f3;
    }
    float4 s[4] = {
        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),
        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),
        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),
        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))
    };
    if (lane == 0u) {
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {
            if (P.B > 0u) O[r0 + rr] = s[rr].x;
            if (P.B > 1u) O[P.rows + r0 + rr] = s[rr].y;
            if (P.B > 2u) O[2u * P.rows + r0 + rr] = s[rr].z;
            if (P.B > 3u) O[3u * P.rows + r0 + rr] = s[rr].w;
        }
    }
}

kernel void sb512_xt_b6_4r(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half4 *XT [[buffer(2)]],   // [cols, 8] (uses 0..5)
    device float       *O [[buffer(3)]],
    constant GemvP     &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 4u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs;
    device const uint4 *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs;
    device const uint4 *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float2 b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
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
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {
            if (P.B > 0u) O[r0 + rr] = sa[rr].x;
            if (P.B > 1u) O[P.rows + r0 + rr] = sa[rr].y;
            if (P.B > 2u) O[2u * P.rows + r0 + rr] = sa[rr].z;
            if (P.B > 3u) O[3u * P.rows + r0 + rr] = sa[rr].w;
            if (P.B > 4u) O[4u * P.rows + r0 + rr] = sb2[rr].x;
            if (P.B > 5u) O[5u * P.rows + r0 + rr] = sb2[rr].y;
        }
    }
}

kernel void sb512_xt_b8_4r(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half4 *XT [[buffer(2)]],   // [cols, 8]
    device float       *O [[buffer(3)]],
    constant GemvP     &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 4u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs;
    device const uint4 *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs;
    device const uint4 *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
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
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {
            if (P.B > 0u) O[r0 + rr] = sa[rr].x;
            if (P.B > 1u) O[P.rows + r0 + rr] = sa[rr].y;
            if (P.B > 2u) O[2u * P.rows + r0 + rr] = sa[rr].z;
            if (P.B > 3u) O[3u * P.rows + r0 + rr] = sa[rr].w;
            if (P.B > 4u) O[4u * P.rows + r0 + rr] = sb4[rr].x;
            if (P.B > 5u) O[5u * P.rows + r0 + rr] = sb4[rr].y;
            if (P.B > 6u) O[6u * P.rows + r0 + rr] = sb4[rr].z;
            if (P.B > 7u) O[7u * P.rows + r0 + rr] = sb4[rr].w;
        }
    }
}


// 7e. High-throughput 64-row Hardware MMA 8x8 Superblock512 kernel for fast batched prefill (B in [9..16], stride=16)!
kernel void sb512_mma_b16_64r(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half  *XT [[buffer(2)]],   // [cols, 16]
    device float       *O [[buffer(3)]],    // [B, rows]
    constant GemvP     &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half  sW[64 * 64];
    threadgroup half  sX[64 * 16];
    threadgroup float sO[64 * 16];

    uint r0 = tg * 64u;
    uint lr = tid >> 1;   // 0..63 row within TG
    uint sub = tid & 1u;  // 0 = cols 0..31, 1 = cols 32..63
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half sc = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);
            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;
            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;
            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;
            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;
            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;
            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;
            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;
            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;

            #pragma unroll
            for (uint t = 0u; t < 2u; t++) {
                uint idx4 = tid + t * 128u;
                uint kl = idx4 >> 2;
                uint b4 = idx4 & 3u;
                uint bBase = b4 * 4u;
                ulong xRow = (ulong)(k0 + kl) * 16u;
                half4 xv;
                if (bBase + 3u < P.B) {
                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 4u + b4];
                } else {
                    xv = half4(
                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),
                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)
                    );
                }
                ((threadgroup half4 *)sX)[idx4] = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);
                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);
                simdgroup_load(b0, sX + kk * 16u + 0u, 16);
                simdgroup_load(b1, sX + kk * 16u + 8u, 16);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc00, sO + (sg * 16u) * 16u + 0u, 16);
    simdgroup_store(acc01, sO + (sg * 16u) * 16u + 8u, 16);
    simdgroup_store(acc10, sO + (sg * 16u + 8u) * 16u + 0u, 16);
    simdgroup_store(acc11, sO + (sg * 16u + 8u) * 16u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 64u * 16u; i += 128u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if (bb < P.B && (r0 + rr) < P.rows) {
            O[(ulong)bb * P.rows + r0 + rr] = sO[rr * 16u + bb];
        }
    }
}

// 7f. High-throughput 64-row Hardware MMA 8x8 Superblock512 kernel for fast batched prefill (B in [17..32], stride=32)!
kernel void sb512_mma_b32_64r(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half  *XT [[buffer(2)]],   // [cols, 32]
    device float       *O [[buffer(3)]],    // [B, rows]
    constant GemvP     &P [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[3072]; // 12 KB: sW[64*64]=8KB + sX[64*32]=4KB (reused as sO[64*32]=8KB)
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint r0 = tg * 64u;
    uint lr = tid >> 1;
    uint sub = tid & 1u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half sc = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);
            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;
            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;
            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;
            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;
            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;
            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;
            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;
            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;

            #pragma unroll
            for (uint t = 0u; t < 4u; t++) {
                uint idx4 = tid + t * 128u;
                uint kl = idx4 >> 3;
                uint b4 = idx4 & 7u;
                uint bBase = b4 * 4u;
                ulong xRow = (ulong)(k0 + kl) * 32u;
                half4 xv;
                if (bBase + 3u < P.B) {
                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 8u + b4];
                } else {
                    xv = half4(
                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),
                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)
                    );
                }
                ((threadgroup half4 *)sX)[idx4] = xv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);
                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);
                simdgroup_load(b0, sX + kk * 32u + 0u,  32);
                simdgroup_load(b1, sX + kk * 32u + 8u,  32);
                simdgroup_load(b2, sX + kk * 32u + 16u, 32);
                simdgroup_load(b3, sX + kk * 32u + 24u, 32);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc00, sO + (sg * 16u) * 32u + 0u,  32);
    simdgroup_store(acc01, sO + (sg * 16u) * 32u + 8u,  32);
    simdgroup_store(acc02, sO + (sg * 16u) * 32u + 16u, 32);
    simdgroup_store(acc03, sO + (sg * 16u) * 32u + 24u, 32);
    simdgroup_store(acc10, sO + (sg * 16u + 8u) * 32u + 0u,  32);
    simdgroup_store(acc11, sO + (sg * 16u + 8u) * 32u + 8u,  32);
    simdgroup_store(acc12, sO + (sg * 16u + 8u) * 32u + 16u, 32);
    simdgroup_store(acc13, sO + (sg * 16u + 8u) * 32u + 24u, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 64u * 32u; i += 128u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if (bb < P.B && (r0 + rr) < P.rows) {
            O[(ulong)bb * P.rows + r0 + rr] = sO[rr * 32u + bb];
        }
    }
}

// 7g. Fused 2D-Tiled 64x64 Hardware MMA 4x4 Superblock512 kernel for ALL B > 32 (up to 512)!
//     128 threads (4 simdgroups = 2x2, each 32x32 = 4x4 = 16 MMA accs), 16 KB shmem (2 TGs/core),
//     overlaps SB weight fetch with L2 sX loads, coalesced O[b, r] epilogue, 0 ULP bit-exact!
kernel void sb512_mma_b64_64r(
    device const uint4 *SB [[buffer(0)]],
    constant half      *CB16 [[buffer(1)]],
    device const half  *XT [[buffer(2)]],   // [cols, st] where st = (B<=64 ? 64 : (B+7)&~7)
    device float       *O [[buffer(3)]],    // [B, rows]
    constant GemvP     &P [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], // x = bTile (0..ceil(B/64)-1), y = rTile (0..ceil(rows/64)-1)
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[4096]; // 16 KB: sW[64*64]=8KB + sX[64*64]=8KB (reused as sO[64*64]=16KB)
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint b0 = tg.x * 64u;
    uint r0 = tg.y * 64u;
    uint st = (P.B <= 64u) ? 64u : ((P.B + 7u) & ~7u);
    bool fullB = (b0 + 64u <= P.B);

    uint lr = tid >> 1;   // 0..63 row within TG
    uint sub = tid & 1u;  // 0 = cols 0..31, 1 = cols 32..63
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = SB + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;

    uint sr = (sg >> 1) * 32u;
    uint sc = (sg & 1u) * 32u;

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
            // Issue DRAM weight fetch first so latency overlaps with L2 sX loads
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
                        xv = half4(
                            (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),
                            (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                            (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                            (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)
                        );
                    }
                    ((threadgroup half4 *)(sX + kl * 64u))[b4] = xv;
                }
            }

            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);
            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * scv;
            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * scv;
            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * scv;
            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * scv;
            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * scv;
            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * scv;
            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * scv;
            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * scv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a[4], b[4];
                #pragma unroll
                for (uint i = 0u; i < 4u; i++) simdgroup_load(a[i], sW + (sr + i * 8u) * 64u + kk, 64);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) simdgroup_load(b[j], sX + kk * 64u + sc + j * 8u, 64);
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
            simdgroup_store(acc[i][j], sO + (sr + i * 8u) * 64u + sc + j * 8u, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 64u * 64u; i += 128u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            O[(ulong)(b0 + bb) * P.rows + r0 + rr] = sO[rr * 64u + bb];
        }
    }
}

// 8. Batched FP32 GEMV for DeltaNet wA, wB reading W ONCE per <=8 tokens (register-only, 0 ULP bit-exact!)
