// =========================================================================
// 7F-1. TRACK 1A: FUSED GATE + UP + SwiGLU (XT input -> ActXT output)
//       Reads X ONCE, eliminates separate wUp launch + swiglu_to_xt + DRAM traffic!
//       0 ULP bit-exact vs separate wGate + wUp + swiglu_to_xt!
// =========================================================================
kernel void sb512_gate_up_swiglu_k1(
    device const uint4 *SBG [[buffer(0)]],
    constant half      *CBG [[buffer(1)]],
    device const uint4 *SBU [[buffer(2)]],
    constant half      *CBU [[buffer(3)]],
    device const half  *X   [[buffer(4)]],
    device half        *Act [[buffer(5)]],   // [rows] (stride=1)
    constant GemvGateUpP &P [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = tg * 4u + sg;
    if (r >= P.rows) return;
    uint grp = lane >> 2;
    ulong rowOff = (ulong)r * P.nSB * 17u;
    device const uint4 *rowG = SBG + rowOff;
    device const uint4 *rowU = SBU + rowOff;
    float accG = 0.0f, accU = 0.0f;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *pG = rowG + sb * 17u;
        device const uint4 *pU = rowU + sb * 17u;
        half scG = ((device const half *)pG)[grp];
        half scU = ((device const half *)pU)[grp];
        uint2 pkG = ((device const uint2 *)(pG + 1u))[lane];
        uint2 pkU = ((device const uint2 *)(pU + 1u))[lane];
        device const half4 *xp = (device const half4 *)(X + sb * 512u + lane * 16u);
        half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        half hG = 0.0h, hU = 0.0h;
        hG = fma(CBG[(pkG.x >>  0u) & 15u], x0.x, hG); hU = fma(CBU[(pkU.x >>  0u) & 15u], x0.x, hU);
        hG = fma(CBG[(pkG.x >>  4u) & 15u], x0.y, hG); hU = fma(CBU[(pkU.x >>  4u) & 15u], x0.y, hU);
        hG = fma(CBG[(pkG.x >>  8u) & 15u], x0.z, hG); hU = fma(CBU[(pkU.x >>  8u) & 15u], x0.z, hU);
        hG = fma(CBG[(pkG.x >> 12u) & 15u], x0.w, hG); hU = fma(CBU[(pkU.x >> 12u) & 15u], x0.w, hU);
        hG = fma(CBG[(pkG.x >> 16u) & 15u], x1.x, hG); hU = fma(CBU[(pkU.x >> 16u) & 15u], x1.x, hU);
        hG = fma(CBG[(pkG.x >> 20u) & 15u], x1.y, hG); hU = fma(CBU[(pkU.x >> 20u) & 15u], x1.y, hU);
        hG = fma(CBG[(pkG.x >> 24u) & 15u], x1.z, hG); hU = fma(CBU[(pkU.x >> 24u) & 15u], x1.z, hU);
        hG = fma(CBG[(pkG.x >> 28u) & 15u], x1.w, hG); hU = fma(CBU[(pkU.x >> 28u) & 15u], x1.w, hU);
        hG = fma(CBG[(pkG.y >>  0u) & 15u], x2.x, hG); hU = fma(CBU[(pkU.y >>  0u) & 15u], x2.x, hU);
        hG = fma(CBG[(pkG.y >>  4u) & 15u], x2.y, hG); hU = fma(CBU[(pkU.y >>  4u) & 15u], x2.y, hU);
        hG = fma(CBG[(pkG.y >>  8u) & 15u], x2.z, hG); hU = fma(CBU[(pkU.y >>  8u) & 15u], x2.z, hU);
        hG = fma(CBG[(pkG.y >> 12u) & 15u], x2.w, hG); hU = fma(CBU[(pkU.y >> 12u) & 15u], x2.w, hU);
        hG = fma(CBG[(pkG.y >> 16u) & 15u], x3.x, hG); hU = fma(CBU[(pkU.y >> 16u) & 15u], x3.x, hU);
        hG = fma(CBG[(pkG.y >> 20u) & 15u], x3.y, hG); hU = fma(CBU[(pkU.y >> 20u) & 15u], x3.y, hU);
        hG = fma(CBG[(pkG.y >> 24u) & 15u], x3.z, hG); hU = fma(CBU[(pkU.y >> 24u) & 15u], x3.z, hU);
        hG = fma(CBG[(pkG.y >> 28u) & 15u], x3.w, hG); hU = fma(CBU[(pkU.y >> 28u) & 15u], x3.w, hU);
        accG += float(hG) * float(scG);
        accU += float(hU) * float(scU);
    }
    accG = simd_sum(accG);
    accU = simd_sum(accU);
    if (lane == 0u) Act[r] = half(fast_silu(accG, P.useM4) * accU);
}

kernel void sb512_gate_up_swiglu_b4(
    device const uint4 *SBG [[buffer(0)]],
    constant half      *CBG [[buffer(1)]],
    device const uint4 *SBU [[buffer(2)]],
    constant half      *CBU [[buffer(3)]],
    device const half4 *XT  [[buffer(4)]],
    device half        *Act [[buffer(5)]],   // [rows, stride]
    constant GemvGateUpP &P [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 2u; // 8 rows/TG (2 rows Gate + 2 rows Up = 4 rows/sg)
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *g0 = SBG + (ulong)r0 * rs, *g1 = g0 + rs;
    device const uint4 *u0 = SBU + (ulong)r0 * rs, *u1 = u0 + rs;
    float4 ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *pg0 = g0 + sb * 17u, *pg1 = g1 + sb * 17u;
        device const uint4 *pu0 = u0 + sb * 17u, *pu1 = u1 + sb * 17u;
        half sg0 = ((device const half *)pg0)[grp], sg1 = ((device const half *)pg1)[grp];
        half su0 = ((device const half *)pu0)[grp], su1 = ((device const half *)pu1)[grp];
        uint2 pkg0 = ((device const uint2 *)(pg0 + 1u))[lane], pkg1 = ((device const uint2 *)(pg1 + 1u))[lane];
        uint2 pku0 = ((device const uint2 *)(pu0 + 1u))[lane], pku1 = ((device const uint2 *)(pu1 + 1u))[lane];
        device const half4 *xp = XT + sb * 512u + lane * 16u;
        half4 hg0 = 0, hg1 = 0, hu0 = 0, hu1 = 0;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv = xp[i];
            hg0 = fma(CBG[(pkg0.x >> (i * 4u)) & 15u], xv, hg0);
            hg1 = fma(CBG[(pkg1.x >> (i * 4u)) & 15u], xv, hg1);
            hu0 = fma(CBU[(pku0.x >> (i * 4u)) & 15u], xv, hu0);
            hu1 = fma(CBU[(pku1.x >> (i * 4u)) & 15u], xv, hu1);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv = xp[i + 8u];
            hg0 = fma(CBG[(pkg0.y >> (i * 4u)) & 15u], xv, hg0);
            hg1 = fma(CBG[(pkg1.y >> (i * 4u)) & 15u], xv, hg1);
            hu0 = fma(CBU[(pku0.y >> (i * 4u)) & 15u], xv, hu0);
            hu1 = fma(CBU[(pku1.y >> (i * 4u)) & 15u], xv, hu1);
        }
        ag0 += float4(hg0) * float(sg0); ag1 += float4(hg1) * float(sg1);
        au0 += float4(hu0) * float(su0); au1 += float4(hu1) * float(su1);
    }
    float4 g[2] = {
        float4(simd_sum(ag0.x), simd_sum(ag0.y), simd_sum(ag0.z), simd_sum(ag0.w)),
        float4(simd_sum(ag1.x), simd_sum(ag1.y), simd_sum(ag1.z), simd_sum(ag1.w))
    };
    float4 u[2] = {
        float4(simd_sum(au0.x), simd_sum(au0.y), simd_sum(au0.z), simd_sum(au0.w)),
        float4(simd_sum(au1.x), simd_sum(au1.y), simd_sum(au1.z), simd_sum(au1.w))
    };
    if (lane == 0u) {
        uint st = P.stride;
        for (uint rr = 0u; rr < 2u; rr++) if (r0 + rr < P.rows) {
            ulong dst = (ulong)(r0 + rr) * st;
            if (P.B > 0u) Act[dst + 0u] = half(fast_silu(g[rr].x, P.useM4) * u[rr].x);
            if (P.B > 1u) Act[dst + 1u] = half(fast_silu(g[rr].y, P.useM4) * u[rr].y);
            if (P.B > 2u) Act[dst + 2u] = half(fast_silu(g[rr].z, P.useM4) * u[rr].z);
            if (P.B > 3u) Act[dst + 3u] = half(fast_silu(g[rr].w, P.useM4) * u[rr].w);
        }
    }
}

kernel void sb512_gate_up_swiglu_b6(
    device const uint4 *SBG [[buffer(0)]],
    constant half      *CBG [[buffer(1)]],
    device const uint4 *SBU [[buffer(2)]],
    constant half      *CBU [[buffer(3)]],
    device const half4 *XT  [[buffer(4)]],
    device half        *Act [[buffer(5)]],
    constant GemvGateUpP &P [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 2u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *g0 = SBG + (ulong)r0 * rs, *g1 = g0 + rs;
    device const uint4 *u0 = SBU + (ulong)r0 * rs, *u1 = u0 + rs;
    float4 ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
    float2 bg0 = 0, bg1 = 0, bu0 = 0, bu1 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *pg0 = g0 + sb * 17u, *pg1 = g1 + sb * 17u;
        device const uint4 *pu0 = u0 + sb * 17u, *pu1 = u1 + sb * 17u;
        half sg0 = ((device const half *)pg0)[grp], sg1 = ((device const half *)pg1)[grp];
        half su0 = ((device const half *)pu0)[grp], su1 = ((device const half *)pu1)[grp];
        uint2 pkg0 = ((device const uint2 *)(pg0 + 1u))[lane], pkg1 = ((device const uint2 *)(pg1 + 1u))[lane];
        uint2 pku0 = ((device const uint2 *)(pu0 + 1u))[lane], pku1 = ((device const uint2 *)(pu1 + 1u))[lane];
        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;
        half4 hag0 = 0, hag1 = 0, hau0 = 0, hau1 = 0;
        half2 hbg0 = 0, hbg1 = 0, hbu0 = 0, hbu1 = 0;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[i * 2u];
            half2 xv1 = xp[i * 2u + 1u].xy;
            half wg0 = CBG[(pkg0.x >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.x >> (i * 4u)) & 15u];
            half wu0 = CBU[(pku0.x >> (i * 4u)) & 15u], wu1 = CBU[(pku1.x >> (i * 4u)) & 15u];
            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);
            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);
            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);
            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[(i + 8u) * 2u];
            half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;
            half wg0 = CBG[(pkg0.y >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.y >> (i * 4u)) & 15u];
            half wu0 = CBU[(pku0.y >> (i * 4u)) & 15u], wu1 = CBU[(pku1.y >> (i * 4u)) & 15u];
            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);
            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);
            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);
            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);
        }
        float fg0 = float(sg0), fg1 = float(sg1), fu0 = float(su0), fu1 = float(su1);
        ag0 += float4(hag0) * fg0; bg0 += float2(hbg0) * fg0;
        ag1 += float4(hag1) * fg1; bg1 += float2(hbg1) * fg1;
        au0 += float4(hau0) * fu0; bu0 += float2(hbu0) * fu0;
        au1 += float4(hau1) * fu1; bu1 += float2(hbu1) * fu1;
    }
    float4 ga[2] = {
        float4(simd_sum(ag0.x), simd_sum(ag0.y), simd_sum(ag0.z), simd_sum(ag0.w)),
        float4(simd_sum(ag1.x), simd_sum(ag1.y), simd_sum(ag1.z), simd_sum(ag1.w))
    };
    float2 gb[2] = { float2(simd_sum(bg0.x), simd_sum(bg0.y)), float2(simd_sum(bg1.x), simd_sum(bg1.y)) };
    float4 ua[2] = {
        float4(simd_sum(au0.x), simd_sum(au0.y), simd_sum(au0.z), simd_sum(au0.w)),
        float4(simd_sum(au1.x), simd_sum(au1.y), simd_sum(au1.z), simd_sum(au1.w))
    };
    float2 ub[2] = { float2(simd_sum(bu0.x), simd_sum(bu0.y)), float2(simd_sum(bu1.x), simd_sum(bu1.y)) };
    if (lane == 0u) {
        uint st = P.stride;
        for (uint rr = 0u; rr < 2u; rr++) if (r0 + rr < P.rows) {
            ulong dst = (ulong)(r0 + rr) * st;
            if (P.B > 0u) Act[dst + 0u] = half(fast_silu(ga[rr].x, P.useM4) * ua[rr].x);
            if (P.B > 1u) Act[dst + 1u] = half(fast_silu(ga[rr].y, P.useM4) * ua[rr].y);
            if (P.B > 2u) Act[dst + 2u] = half(fast_silu(ga[rr].z, P.useM4) * ua[rr].z);
            if (P.B > 3u) Act[dst + 3u] = half(fast_silu(ga[rr].w, P.useM4) * ua[rr].w);
            if (P.B > 4u) Act[dst + 4u] = half(fast_silu(gb[rr].x, P.useM4) * ub[rr].x);
            if (P.B > 5u) Act[dst + 5u] = half(fast_silu(gb[rr].y, P.useM4) * ub[rr].y);
        }
    }
}

kernel void sb512_gate_up_swiglu_b8(
    device const uint4 *SBG [[buffer(0)]],
    constant half      *CBG [[buffer(1)]],
    device const uint4 *SBU [[buffer(2)]],
    constant half      *CBU [[buffer(3)]],
    device const half4 *XT  [[buffer(4)]],
    device half        *Act [[buffer(5)]],
    constant GemvGateUpP &P [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 2u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *g0 = SBG + (ulong)r0 * rs, *g1 = g0 + rs;
    device const uint4 *u0 = SBU + (ulong)r0 * rs, *u1 = u0 + rs;
    float4 ag0 = 0, ag1 = 0, au0 = 0, au1 = 0;
    float4 bg0 = 0, bg1 = 0, bu0 = 0, bu1 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *pg0 = g0 + sb * 17u, *pg1 = g1 + sb * 17u;
        device const uint4 *pu0 = u0 + sb * 17u, *pu1 = u1 + sb * 17u;
        half sg0 = ((device const half *)pg0)[grp], sg1 = ((device const half *)pg1)[grp];
        half su0 = ((device const half *)pu0)[grp], su1 = ((device const half *)pu1)[grp];
        uint2 pkg0 = ((device const uint2 *)(pg0 + 1u))[lane], pkg1 = ((device const uint2 *)(pg1 + 1u))[lane];
        uint2 pku0 = ((device const uint2 *)(pu0 + 1u))[lane], pku1 = ((device const uint2 *)(pu1 + 1u))[lane];
        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;
        half4 hag0 = 0, hag1 = 0, hau0 = 0, hau1 = 0;
        half4 hbg0 = 0, hbg1 = 0, hbu0 = 0, hbu1 = 0;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];
            half wg0 = CBG[(pkg0.x >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.x >> (i * 4u)) & 15u];
            half wu0 = CBU[(pku0.x >> (i * 4u)) & 15u], wu1 = CBU[(pku1.x >> (i * 4u)) & 15u];
            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);
            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);
            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);
            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];
            half wg0 = CBG[(pkg0.y >> (i * 4u)) & 15u], wg1 = CBG[(pkg1.y >> (i * 4u)) & 15u];
            half wu0 = CBU[(pku0.y >> (i * 4u)) & 15u], wu1 = CBU[(pku1.y >> (i * 4u)) & 15u];
            hag0 = fma(wg0, xv0, hag0); hbg0 = fma(wg0, xv1, hbg0);
            hag1 = fma(wg1, xv0, hag1); hbg1 = fma(wg1, xv1, hbg1);
            hau0 = fma(wu0, xv0, hau0); hbu0 = fma(wu0, xv1, hbu0);
            hau1 = fma(wu1, xv0, hau1); hbu1 = fma(wu1, xv1, hbu1);
        }
        float fg0 = float(sg0), fg1 = float(sg1), fu0 = float(su0), fu1 = float(su1);
        ag0 += float4(hag0) * fg0; bg0 += float4(hbg0) * fg0;
        ag1 += float4(hag1) * fg1; bg1 += float4(hbg1) * fg1;
        au0 += float4(hau0) * fu0; bu0 += float4(hbu0) * fu0;
        au1 += float4(hau1) * fu1; bu1 += float4(hbu1) * fu1;
    }
    float4 ga[2] = {
        float4(simd_sum(ag0.x), simd_sum(ag0.y), simd_sum(ag0.z), simd_sum(ag0.w)),
        float4(simd_sum(ag1.x), simd_sum(ag1.y), simd_sum(ag1.z), simd_sum(ag1.w))
    };
    float4 gb[2] = {
        float4(simd_sum(bg0.x), simd_sum(bg0.y), simd_sum(bg0.z), simd_sum(bg0.w)),
        float4(simd_sum(bg1.x), simd_sum(bg1.y), simd_sum(bg1.z), simd_sum(bg1.w))
    };
    float4 ua[2] = {
        float4(simd_sum(au0.x), simd_sum(au0.y), simd_sum(au0.z), simd_sum(au0.w)),
        float4(simd_sum(au1.x), simd_sum(au1.y), simd_sum(au1.z), simd_sum(au1.w))
    };
    float4 ub[2] = {
        float4(simd_sum(bu0.x), simd_sum(bu0.y), simd_sum(bu0.z), simd_sum(bu0.w)),
        float4(simd_sum(bu1.x), simd_sum(bu1.y), simd_sum(bu1.z), simd_sum(bu1.w))
    };
    if (lane == 0u) {
        uint st = P.stride;
        for (uint rr = 0u; rr < 2u; rr++) if (r0 + rr < P.rows) {
            ulong dst = (ulong)(r0 + rr) * st;
            if (P.B > 0u) Act[dst + 0u] = half(fast_silu(ga[rr].x, P.useM4) * ua[rr].x);
            if (P.B > 1u) Act[dst + 1u] = half(fast_silu(ga[rr].y, P.useM4) * ua[rr].y);
            if (P.B > 2u) Act[dst + 2u] = half(fast_silu(ga[rr].z, P.useM4) * ua[rr].z);
            if (P.B > 3u) Act[dst + 3u] = half(fast_silu(ga[rr].w, P.useM4) * ua[rr].w);
            if (P.B > 4u) Act[dst + 4u] = half(fast_silu(gb[rr].x, P.useM4) * ub[rr].x);
            if (P.B > 5u) Act[dst + 5u] = half(fast_silu(gb[rr].y, P.useM4) * ub[rr].y);
            if (P.B > 6u) Act[dst + 6u] = half(fast_silu(gb[rr].z, P.useM4) * ub[rr].z);
            if (P.B > 7u) Act[dst + 7u] = half(fast_silu(gb[rr].w, P.useM4) * ub[rr].w);
        }
    }
}

kernel void sb512_gate_up_swiglu_b16(
    device const uint4 *SBG [[buffer(0)]],
    constant half      *CBG [[buffer(1)]],
    device const uint4 *SBU [[buffer(2)]],
    constant half      *CBU [[buffer(3)]],
    device const half  *XT  [[buffer(4)]],
    device half        *Act [[buffer(5)]],
    constant GemvGateUpP &P [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half  sW[64 * 64]; // [0..31] Gate, [32..63] Up
    threadgroup half  sX[64 * 16];
    threadgroup float sO[64 * 16]; // [0..31] Gate, [32..63] Up
    uint r0 = tg * 32u;
    uint lr = tid >> 2;   // 0..31
    uint sub = tid & 1u;  // 0..1 (cols 0..31 / 32..63)
    uint isUp = (tid >> 1) & 1u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = (isUp ? SBU : SBG) + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;
    constant half *CB = isUp ? CBU : CBG;

    simdgroup_float8x8 accG0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accG1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 accU1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half sc = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + (isUp * 32u + lr) * 64u + sub * 32u);
            wDst[0] = half4(CB[(pk.x >>  0u) & 15u], CB[(pk.x >>  4u) & 15u], CB[(pk.x >>  8u) & 15u], CB[(pk.x >> 12u) & 15u]) * sc;
            wDst[1] = half4(CB[(pk.x >> 16u) & 15u], CB[(pk.x >> 20u) & 15u], CB[(pk.x >> 24u) & 15u], CB[(pk.x >> 28u) & 15u]) * sc;
            wDst[2] = half4(CB[(pk.y >>  0u) & 15u], CB[(pk.y >>  4u) & 15u], CB[(pk.y >>  8u) & 15u], CB[(pk.y >> 12u) & 15u]) * sc;
            wDst[3] = half4(CB[(pk.y >> 16u) & 15u], CB[(pk.y >> 20u) & 15u], CB[(pk.y >> 24u) & 15u], CB[(pk.y >> 28u) & 15u]) * sc;
            wDst[4] = half4(CB[(pk.z >>  0u) & 15u], CB[(pk.z >>  4u) & 15u], CB[(pk.z >>  8u) & 15u], CB[(pk.z >> 12u) & 15u]) * sc;
            wDst[5] = half4(CB[(pk.z >> 16u) & 15u], CB[(pk.z >> 20u) & 15u], CB[(pk.z >> 24u) & 15u], CB[(pk.z >> 28u) & 15u]) * sc;
            wDst[6] = half4(CB[(pk.w >>  0u) & 15u], CB[(pk.w >>  4u) & 15u], CB[(pk.w >>  8u) & 15u], CB[(pk.w >> 12u) & 15u]) * sc;
            wDst[7] = half4(CB[(pk.w >> 16u) & 15u], CB[(pk.w >> 20u) & 15u], CB[(pk.w >> 24u) & 15u], CB[(pk.w >> 28u) & 15u]) * sc;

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
                simdgroup_half8x8 aG, aU, b0, b1;
                simdgroup_load(aG, sW + (sg * 8u) * 64u + kk, 64);
                simdgroup_load(aU, sW + (32u + sg * 8u) * 64u + kk, 64);
                simdgroup_load(b0, sX + kk * 16u + 0u, 16);
                simdgroup_load(b1, sX + kk * 16u + 8u, 16);
                simdgroup_multiply_accumulate(accG0, aG, b0, accG0);
                simdgroup_multiply_accumulate(accG1, aG, b1, accG1);
                simdgroup_multiply_accumulate(accU0, aU, b0, accU0);
                simdgroup_multiply_accumulate(accU1, aU, b1, accU1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(accG0, sO + (sg * 8u) * 16u + 0u, 16);
    simdgroup_store(accG1, sO + (sg * 8u) * 16u + 8u, 16);
    simdgroup_store(accU0, sO + (32u + sg * 8u) * 16u + 0u, 16);
    simdgroup_store(accU1, sO + (32u + sg * 8u) * 16u + 8u, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 16u; i += 128u) {
        uint rr = i >> 4;
        uint bb = i & 15u;
        if (bb < P.B && (r0 + rr) < P.rows) {
            float gv = sO[i];
            float uv = sO[32u * 16u + i];
            Act[(ulong)(r0 + rr) * P.stride + bb] = half(fast_silu(gv, P.useM4) * uv);
        }
    }
}

// 7F-1b. Fused wGate + wUp + SwiGLU -> XT[rows, 32] (B = 17..32, 12 KB shmem, 2 TGs/core, 0-ULP!)
kernel void sb512_gate_up_swiglu_b32(
    device const uint4 *SBG  [[buffer(0)]],
    constant half      *CBG  [[buffer(1)]],
    device const uint4 *SBU  [[buffer(2)]],
    constant half      *CBU  [[buffer(3)]],
    device const half  *XT   [[buffer(4)]], // [cols, 32]
    device half        *Act  [[buffer(5)]], // [rows, 32]
    constant GemvGateUpP   &P    [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[3072]; // 12 KB: sW[64*64]=8KB + sX[64*32]=4KB (reused as sO[64*32]=8KB)
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint r0 = tg * 32u;
    uint lr = tid >> 2;
    uint sub = tid & 1u;
    uint isUp = (tid >> 1) & 1u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = (isUp ? SBU : SBG) + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;
    constant half *CB = isUp ? CBU : CBG;

    simdgroup_float8x8 accG[4], accU[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        accG[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        accU[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half sc = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            #pragma unroll
            for (uint t = 0u; t < 4u; t++) {
                uint idx4 = tid + t * 128u;
                uint kl = idx4 >> 3;
                uint b4 = idx4 & 7u;
                uint bBase = b4 * 4u;
                half4 xv;
                if (bBase + 3u < P.B) {
                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 8u + b4];
                } else {
                    ulong xRow = (ulong)(k0 + kl) * 32u;
                    xv = half4(
                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),
                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)
                    );
                }
                ((threadgroup half4 *)sX)[idx4] = xv;
            }
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + (isUp * 32u + lr) * 64u + sub * 32u);
            wDst[0] = half4(CB[(pk.x >>  0u) & 15u], CB[(pk.x >>  4u) & 15u], CB[(pk.x >>  8u) & 15u], CB[(pk.x >> 12u) & 15u]) * sc;
            wDst[1] = half4(CB[(pk.x >> 16u) & 15u], CB[(pk.x >> 20u) & 15u], CB[(pk.x >> 24u) & 15u], CB[(pk.x >> 28u) & 15u]) * sc;
            wDst[2] = half4(CB[(pk.y >>  0u) & 15u], CB[(pk.y >>  4u) & 15u], CB[(pk.y >>  8u) & 15u], CB[(pk.y >> 12u) & 15u]) * sc;
            wDst[3] = half4(CB[(pk.y >> 16u) & 15u], CB[(pk.y >> 20u) & 15u], CB[(pk.y >> 24u) & 15u], CB[(pk.y >> 28u) & 15u]) * sc;
            wDst[4] = half4(CB[(pk.z >>  0u) & 15u], CB[(pk.z >>  4u) & 15u], CB[(pk.z >>  8u) & 15u], CB[(pk.z >> 12u) & 15u]) * sc;
            wDst[5] = half4(CB[(pk.z >> 16u) & 15u], CB[(pk.z >> 20u) & 15u], CB[(pk.z >> 24u) & 15u], CB[(pk.z >> 28u) & 15u]) * sc;
            wDst[6] = half4(CB[(pk.w >>  0u) & 15u], CB[(pk.w >>  4u) & 15u], CB[(pk.w >>  8u) & 15u], CB[(pk.w >> 12u) & 15u]) * sc;
            wDst[7] = half4(CB[(pk.w >> 16u) & 15u], CB[(pk.w >> 20u) & 15u], CB[(pk.w >> 24u) & 15u], CB[(pk.w >> 28u) & 15u]) * sc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 aG, aU, b[4];
                simdgroup_load(aG, sW + (sg * 8u) * 64u + kk, 64);
                simdgroup_load(aU, sW + (32u + sg * 8u) * 64u + kk, 64);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    simdgroup_load(b[j], sX + kk * 32u + j * 8u, 32);
                    simdgroup_multiply_accumulate(accG[j], aG, b[j], accG[j]);
                    simdgroup_multiply_accumulate(accU[j], aU, b[j], accU[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(accG[j], sO + (sg * 8u) * 32u + j * 8u, 32);
        simdgroup_store(accU[j], sO + (32u + sg * 8u) * 32u + j * 8u, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 32u * 32u; i += 128u) {
        uint rr = i >> 5;
        uint bb = i & 31u;
        if (bb < P.B && (r0 + rr) < P.rows) {
            Act[(ulong)(r0 + rr) * P.stride + bb] = half(fast_silu(sO[i], P.useM4) * sO[32u * 32u + i]);
        }
    }
}

// 7F-1c. 2D-Tiled 32x64 Fused wGate + wUp + SwiGLU -> XT[rows, stride] (B > 32, 16 KB shmem, 2 TGs/core, 0-ULP!)
kernel void sb512_gate_up_swiglu_b64(
    device const uint4 *SBG  [[buffer(0)]],
    constant half      *CBG  [[buffer(1)]],
    device const uint4 *SBU  [[buffer(2)]],
    constant half      *CBU  [[buffer(3)]],
    device const half  *XT   [[buffer(4)]], // [cols, stride]
    device half        *Act  [[buffer(5)]], // [rows, stride]
    constant GemvGateUpP   &P    [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], // x = bTile, y = rTile
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sBuf[4096]; // 16 KB: sW[64*64]=8KB + sX[64*64]=8KB (reused as sO[64*64]=16KB)
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint b0 = tg.x * 64u;
    uint r0 = tg.y * 32u;
    uint st = P.stride;
    bool fullB = (b0 + 64u <= P.B);

    uint lr = tid >> 2;
    uint isUp = (tid >> 1) & 1u;
    uint sub = tid & 1u;
    bool validR = (r0 + lr) < P.rows;
    device const uint4 *rowSB = (isUp ? SBU : SBG) + (ulong)(r0 + lr) * (ulong)P.nSB * 17u;
    constant half *CB = isUp ? CBU : CBG;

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

            threadgroup half4 *wDst = (threadgroup half4 *)(sW + (isUp * 32u + lr) * 64u + sub * 32u);
            wDst[0] = half4(CB[(pk.x >>  0u) & 15u], CB[(pk.x >>  4u) & 15u], CB[(pk.x >>  8u) & 15u], CB[(pk.x >> 12u) & 15u]) * scv;
            wDst[1] = half4(CB[(pk.x >> 16u) & 15u], CB[(pk.x >> 20u) & 15u], CB[(pk.x >> 24u) & 15u], CB[(pk.x >> 28u) & 15u]) * scv;
            wDst[2] = half4(CB[(pk.y >>  0u) & 15u], CB[(pk.y >>  4u) & 15u], CB[(pk.y >>  8u) & 15u], CB[(pk.y >> 12u) & 15u]) * scv;
            wDst[3] = half4(CB[(pk.y >> 16u) & 15u], CB[(pk.y >> 20u) & 15u], CB[(pk.y >> 24u) & 15u], CB[(pk.y >> 28u) & 15u]) * scv;
            wDst[4] = half4(CB[(pk.z >>  0u) & 15u], CB[(pk.z >>  4u) & 15u], CB[(pk.z >>  8u) & 15u], CB[(pk.z >> 12u) & 15u]) * scv;
            wDst[5] = half4(CB[(pk.z >> 16u) & 15u], CB[(pk.z >> 20u) & 15u], CB[(pk.z >> 24u) & 15u], CB[(pk.z >> 28u) & 15u]) * scv;
            wDst[6] = half4(CB[(pk.w >>  0u) & 15u], CB[(pk.w >>  4u) & 15u], CB[(pk.w >>  8u) & 15u], CB[(pk.w >> 12u) & 15u]) * scv;
            wDst[7] = half4(CB[(pk.w >> 16u) & 15u], CB[(pk.w >> 20u) & 15u], CB[(pk.w >> 24u) & 15u], CB[(pk.w >> 28u) & 15u]) * scv;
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

    for (uint i = tid; i < 32u * 64u; i += 128u) {
        uint rr = i >> 6;
        uint bb = i & 63u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            Act[(ulong)(r0 + rr) * st + (b0 + bb)] = half(fast_silu(sO[i], P.useM4) * sO[32u * 64u + i]);
        }
    }
}

// =========================================================================
// 7F-2. TRACK 1A: FUSED RESIDUAL ADD EPILOGUE (Row-Major Out = ResIn + W*XT)
//       Eliminates vec_add_f32 (64 dispatches/step)! 0 ULP bit-exact!
// =========================================================================
kernel void sb512_res_rm_k1(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half  *X     [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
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
    if (lane == 0u) Out[r] = ResIn[r] + acc;
}

kernel void sb512_res_rm_b4(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half4 *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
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
        device const uint4 *p0 = row0 + sb * 17u, *p1 = row1 + sb * 17u;
        device const uint4 *p2 = row2 + sb * 17u, *p3 = row3 + sb * 17u;
        half sc0 = ((device const half *)p0)[grp], sc1 = ((device const half *)p1)[grp];
        half sc2 = ((device const half *)p2)[grp], sc3 = ((device const half *)p3)[grp];
        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane], pk1 = ((device const uint2 *)(p1 + 1u))[lane];
        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane], pk3 = ((device const uint2 *)(p3 + 1u))[lane];
        device const half4 *xp = XT + sb * 512u + lane * 16u;
        half4 h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv = xp[i];
            h0 = fma(CB16[(pk0.x >> (i * 4u)) & 15u], xv, h0);
            h1 = fma(CB16[(pk1.x >> (i * 4u)) & 15u], xv, h1);
            h2 = fma(CB16[(pk2.x >> (i * 4u)) & 15u], xv, h2);
            h3 = fma(CB16[(pk3.x >> (i * 4u)) & 15u], xv, h3);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv = xp[i + 8u];
            h0 = fma(CB16[(pk0.y >> (i * 4u)) & 15u], xv, h0);
            h1 = fma(CB16[(pk1.y >> (i * 4u)) & 15u], xv, h1);
            h2 = fma(CB16[(pk2.y >> (i * 4u)) & 15u], xv, h2);
            h3 = fma(CB16[(pk3.y >> (i * 4u)) & 15u], xv, h3);
        }
        a0 += float4(h0) * float(sc0); a1 += float4(h1) * float(sc1);
        a2 += float4(h2) * float(sc2); a3 += float4(h3) * float(sc3);
    }
    float4 s[4] = {
        float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w)),
        float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w)),
        float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w)),
        float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w))
    };
    if (lane == 0u) {
        for (uint rr = 0u; rr < 4u; rr++) if (r0 + rr < P.rows) {
            uint r = r0 + rr;
            if (P.B > 0u) Out[r] = ResIn[r] + s[rr].x;
            if (P.B > 1u) Out[P.rows + r] = ResIn[P.rows + r] + s[rr].y;
            if (P.B > 2u) Out[2u * P.rows + r] = ResIn[2u * P.rows + r] + s[rr].z;
            if (P.B > 3u) Out[3u * P.rows + r] = ResIn[3u * P.rows + r] + s[rr].w;
        }
    }
}

kernel void sb512_res_rm_b6(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half4 *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 4u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs, *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs, *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float2 b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p0 = row0 + sb * 17u, *p1 = row1 + sb * 17u;
        device const uint4 *p2 = row2 + sb * 17u, *p3 = row3 + sb * 17u;
        half sc0 = ((device const half *)p0)[grp], sc1 = ((device const half *)p1)[grp];
        half sc2 = ((device const half *)p2)[grp], sc3 = ((device const half *)p3)[grp];
        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane], pk1 = ((device const uint2 *)(p1 + 1u))[lane];
        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane], pk3 = ((device const uint2 *)(p3 + 1u))[lane];
        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;
        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;
        half2 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[i * 2u]; half2 xv1 = xp[i * 2u + 1u].xy;
            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u], w1 = CB16[(pk1.x >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u], w3 = CB16[(pk3.x >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[(i + 8u) * 2u]; half2 xv1 = xp[(i + 8u) * 2u + 1u].xy;
            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u], w1 = CB16[(pk1.y >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u], w3 = CB16[(pk3.y >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        float f0 = float(sc0), f1 = float(sc1), f2 = float(sc2), f3 = float(sc3);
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
            uint r = r0 + rr;
            if (P.B > 0u) Out[r] = ResIn[r] + sa[rr].x;
            if (P.B > 1u) Out[P.rows + r] = ResIn[P.rows + r] + sa[rr].y;
            if (P.B > 2u) Out[2u * P.rows + r] = ResIn[2u * P.rows + r] + sa[rr].z;
            if (P.B > 3u) Out[3u * P.rows + r] = ResIn[3u * P.rows + r] + sa[rr].w;
            if (P.B > 4u) Out[4u * P.rows + r] = ResIn[4u * P.rows + r] + sb2[rr].x;
            if (P.B > 5u) Out[5u * P.rows + r] = ResIn[5u * P.rows + r] + sb2[rr].y;
        }
    }
}

kernel void sb512_res_rm_b8(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half4 *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tg * 4u + sg) * 4u;
    if (r0 >= P.rows) return;
    uint grp = lane >> 2;
    ulong rs = (ulong)P.nSB * 17u;
    device const uint4 *row0 = SB + (ulong)r0 * rs, *row1 = row0 + rs;
    device const uint4 *row2 = row1 + rs, *row3 = row2 + rs;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float4 b0 = 0, b1 = 0, b2 = 0, b3 = 0;

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p0 = row0 + sb * 17u, *p1 = row1 + sb * 17u;
        device const uint4 *p2 = row2 + sb * 17u, *p3 = row3 + sb * 17u;
        half sc0 = ((device const half *)p0)[grp], sc1 = ((device const half *)p1)[grp];
        half sc2 = ((device const half *)p2)[grp], sc3 = ((device const half *)p3)[grp];
        uint2 pk0 = ((device const uint2 *)(p0 + 1u))[lane], pk1 = ((device const uint2 *)(p1 + 1u))[lane];
        uint2 pk2 = ((device const uint2 *)(p2 + 1u))[lane], pk3 = ((device const uint2 *)(p3 + 1u))[lane];
        device const half4 *xp = XT + (sb * 512u + lane * 16u) * 2u;
        half4 ha0 = 0, ha1 = 0, ha2 = 0, ha3 = 0;
        half4 hb0 = 0, hb1 = 0, hb2 = 0, hb3 = 0;
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[i * 2u], xv1 = xp[i * 2u + 1u];
            half w0 = CB16[(pk0.x >> (i * 4u)) & 15u], w1 = CB16[(pk1.x >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.x >> (i * 4u)) & 15u], w3 = CB16[(pk3.x >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        #pragma unroll
        for (uint i = 0u; i < 8u; i++) {
            half4 xv0 = xp[(i + 8u) * 2u], xv1 = xp[(i + 8u) * 2u + 1u];
            half w0 = CB16[(pk0.y >> (i * 4u)) & 15u], w1 = CB16[(pk1.y >> (i * 4u)) & 15u];
            half w2 = CB16[(pk2.y >> (i * 4u)) & 15u], w3 = CB16[(pk3.y >> (i * 4u)) & 15u];
            ha0 = fma(w0, xv0, ha0); hb0 = fma(w0, xv1, hb0);
            ha1 = fma(w1, xv0, ha1); hb1 = fma(w1, xv1, hb1);
            ha2 = fma(w2, xv0, ha2); hb2 = fma(w2, xv1, hb2);
            ha3 = fma(w3, xv0, ha3); hb3 = fma(w3, xv1, hb3);
        }
        float f0 = float(sc0), f1 = float(sc1), f2 = float(sc2), f3 = float(sc3);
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
            uint r = r0 + rr;
            if (P.B > 0u) Out[r] = ResIn[r] + sa[rr].x;
            if (P.B > 1u) Out[P.rows + r] = ResIn[P.rows + r] + sa[rr].y;
            if (P.B > 2u) Out[2u * P.rows + r] = ResIn[2u * P.rows + r] + sa[rr].z;
            if (P.B > 3u) Out[3u * P.rows + r] = ResIn[3u * P.rows + r] + sa[rr].w;
            if (P.B > 4u) Out[4u * P.rows + r] = ResIn[4u * P.rows + r] + sb4[rr].x;
            if (P.B > 5u) Out[5u * P.rows + r] = ResIn[5u * P.rows + r] + sb4[rr].y;
            if (P.B > 6u) Out[6u * P.rows + r] = ResIn[6u * P.rows + r] + sb4[rr].z;
            if (P.B > 7u) Out[7u * P.rows + r] = ResIn[7u * P.rows + r] + sb4[rr].w;
        }
    }
}

kernel void sb512_res_rm_b16(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half  *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half  sW[64 * 64];
    threadgroup half  sX[64 * 16];
    threadgroup float sO[64 * 16];
    uint r0 = tg * 64u;
    uint lr = tid >> 1;
    uint sub = tid & 1u;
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
        uint rr = i >> 4;
        uint bb = i & 15u;
        if (bb < P.B && (r0 + rr) < P.rows) {
            ulong idx = (ulong)bb * P.rows + r0 + rr;
            Out[idx] = ResIn[idx] + sO[i];
        }
    }
}

kernel void sb512_res_rm_b32(
    device const uint4 *SB    [[buffer(0)]],
    constant half      *CB16  [[buffer(1)]],
    device const half  *XT    [[buffer(2)]],
    device const float *ResIn [[buffer(3)]],
    device float       *Out   [[buffer(4)]],
    constant GemvResP  &P     [[buffer(5)]],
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

    simdgroup_float8x8 acc0[4], acc1[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        acc0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint sb = 0u; sb < P.nSB; sb++) {
        device const uint4 *p = rowSB + sb * 17u;
        device const half *scPtr = (device const half *)p;
        device const uint4 *wPtr = p + 1u;
        for (uint g = 0u; g < 8u; g++) {
            uint k0 = sb * 512u + g * 64u;
            half sc = validR ? scPtr[g] : half(0.0h);
            uint4 pk = validR ? wPtr[g * 2u + sub] : uint4(0u);
            #pragma unroll
            for (uint t = 0u; t < 4u; t++) {
                uint idx4 = tid + t * 128u;
                uint kl = idx4 >> 3;
                uint b4 = idx4 & 7u;
                uint bBase = b4 * 4u;
                half4 xv;
                if (bBase + 3u < P.B) {
                    xv = ((device const half4 *)XT)[(ulong)(k0 + kl) * 8u + b4];
                } else {
                    ulong xRow = (ulong)(k0 + kl) * 32u;
                    xv = half4(
                        (bBase      < P.B) ? XT[xRow + bBase]      : half(0.0h),
                        (bBase + 1u < P.B) ? XT[xRow + bBase + 1u] : half(0.0h),
                        (bBase + 2u < P.B) ? XT[xRow + bBase + 2u] : half(0.0h),
                        (bBase + 3u < P.B) ? XT[xRow + bBase + 3u] : half(0.0h)
                    );
                }
                ((threadgroup half4 *)sX)[idx4] = xv;
            }
            threadgroup half4 *wDst = (threadgroup half4 *)(sW + lr * 64u + sub * 32u);
            wDst[0] = half4(CB16[(pk.x >>  0u) & 15u], CB16[(pk.x >>  4u) & 15u], CB16[(pk.x >>  8u) & 15u], CB16[(pk.x >> 12u) & 15u]) * sc;
            wDst[1] = half4(CB16[(pk.x >> 16u) & 15u], CB16[(pk.x >> 20u) & 15u], CB16[(pk.x >> 24u) & 15u], CB16[(pk.x >> 28u) & 15u]) * sc;
            wDst[2] = half4(CB16[(pk.y >>  0u) & 15u], CB16[(pk.y >>  4u) & 15u], CB16[(pk.y >>  8u) & 15u], CB16[(pk.y >> 12u) & 15u]) * sc;
            wDst[3] = half4(CB16[(pk.y >> 16u) & 15u], CB16[(pk.y >> 20u) & 15u], CB16[(pk.y >> 24u) & 15u], CB16[(pk.y >> 28u) & 15u]) * sc;
            wDst[4] = half4(CB16[(pk.z >>  0u) & 15u], CB16[(pk.z >>  4u) & 15u], CB16[(pk.z >>  8u) & 15u], CB16[(pk.z >> 12u) & 15u]) * sc;
            wDst[5] = half4(CB16[(pk.z >> 16u) & 15u], CB16[(pk.z >> 20u) & 15u], CB16[(pk.z >> 24u) & 15u], CB16[(pk.z >> 28u) & 15u]) * sc;
            wDst[6] = half4(CB16[(pk.w >>  0u) & 15u], CB16[(pk.w >>  4u) & 15u], CB16[(pk.w >>  8u) & 15u], CB16[(pk.w >> 12u) & 15u]) * sc;
            wDst[7] = half4(CB16[(pk.w >> 16u) & 15u], CB16[(pk.w >> 20u) & 15u], CB16[(pk.w >> 24u) & 15u], CB16[(pk.w >> 28u) & 15u]) * sc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b[4];
                simdgroup_load(a0, sW + (sg * 16u) * 64u + kk, 64);
                simdgroup_load(a1, sW + (sg * 16u + 8u) * 64u + kk, 64);
                #pragma unroll
                for (uint j = 0u; j < 4u; j++) {
                    simdgroup_load(b[j], sX + kk * 32u + j * 8u, 32);
                    simdgroup_multiply_accumulate(acc0[j], a0, b[j], acc0[j]);
                    simdgroup_multiply_accumulate(acc1[j], a1, b[j], acc1[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; j++) {
        simdgroup_store(acc0[j], sO + (sg * 16u) * 32u + j * 8u, 32);
        simdgroup_store(acc1[j], sO + (sg * 16u + 8u) * 32u + j * 8u, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 64u * 32u; i += 128u) {
        uint bb = i >> 6;
        uint rr = i & 63u;
        if (bb < P.B && (r0 + rr) < P.rows) {
            ulong idx = (ulong)bb * P.rows + r0 + rr;
            Out[idx] = ResIn[idx] + sO[rr * 32u + bb];
        }
    }
}

kernel void sb512_res_rm_b64(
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
    threadgroup float sBuf[4096]; // 16 KB: sW[64*64]=8KB + sX[64*64]=8KB (reused as sO[64*64]=16KB)
    threadgroup half  *sW = (threadgroup half *)sBuf;
    threadgroup half  *sX = (threadgroup half *)(sBuf + 2048);
    threadgroup float *sO = sBuf;

    uint b0 = tg.x * 64u;
    uint r0 = tg.y * 64u;
    uint st = P.stride;
    bool fullB = (b0 + 64u <= P.B);

    uint lr = tid >> 1;
    uint sub = tid & 1u;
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
            ulong idx = (ulong)(b0 + bb) * P.rows + r0 + rr;
            Out[idx] = ResIn[idx] + sO[rr * 64u + bb];
        }
    }
}
