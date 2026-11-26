kernel void gemv_f32_small_xt(
    device const float4 *W [[buffer(0)]],
    device const half   *XT [[buffer(1)]],
    device float        *O [[buffer(2)]],
    constant SmallP     &P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]], // x = row, y = bChunk (8 tokens/chunk)
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = gid.x;
    uint b0 = gid.y * 8u;
    if (r >= P.rows || b0 >= P.B) return;
    uint bn = min(8u, P.B - b0);
    uint cols4 = P.cols >> 2;
    uint st = P.stride;
    device const float4 *wr = W + (ulong)r * cols4;

    if (st == 1u) {
        float a0 = 0.0f;
        for (uint c = lane; c < cols4; c += 32u) {
            half4 xv = ((device const half4 *)XT)[c];
            a0 += dot(wr[c], float4(xv));
        }
        a0 = simd_sum(a0);
        if (lane == 0u) O[r] = a0;
        return;
    }

    if (st == 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint c = lane; c < cols4; c += 32u) {
            float4 wv = wr[c];
            ulong k0 = (ulong)(c * 4u);
            half4 x0 = ((device const half4 *)XT)[k0];
            half4 x1 = ((device const half4 *)XT)[k0 + 1ul];
            half4 x2 = ((device const half4 *)XT)[k0 + 2ul];
            half4 x3 = ((device const half4 *)XT)[k0 + 3ul];
            a0 += dot(wv, float4(float(x0.x), float(x1.x), float(x2.x), float(x3.x)));
            a1 += dot(wv, float4(float(x0.y), float(x1.y), float(x2.y), float(x3.y)));
            a2 += dot(wv, float4(float(x0.z), float(x1.z), float(x2.z), float(x3.z)));
            a3 += dot(wv, float4(float(x0.w), float(x1.w), float(x2.w), float(x3.w)));
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            if (bn > 0u) O[(b0 + 0u) * P.rows + r] = a0;
            if (bn > 1u) O[(b0 + 1u) * P.rows + r] = a1;
            if (bn > 2u) O[(b0 + 2u) * P.rows + r] = a2;
            if (bn > 3u) O[(b0 + 3u) * P.rows + r] = a3;
        }
        return;
    }

    // st >= 8u (8, 16, 32, 64+): b0 is a multiple of 8, so 8 contiguous halfs are always in-bounds & 16B aligned!
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint c = lane; c < cols4; c += 32u) {
        float4 wv = wr[c];
        ulong k0 = (ulong)(c * 4u);
        device const half4 *p0 = (device const half4 *)(XT + k0 * st + b0);
        device const half4 *p1 = (device const half4 *)(XT + (k0 + 1ul) * st + b0);
        device const half4 *p2 = (device const half4 *)(XT + (k0 + 2ul) * st + b0);
        device const half4 *p3 = (device const half4 *)(XT + (k0 + 3ul) * st + b0);
        half4 x0a = p0[0], x0b = p0[1];
        half4 x1a = p1[0], x1b = p1[1];
        half4 x2a = p2[0], x2b = p2[1];
        half4 x3a = p3[0], x3b = p3[1];
        a0 += dot(wv, float4(float(x0a.x), float(x1a.x), float(x2a.x), float(x3a.x)));
        a1 += dot(wv, float4(float(x0a.y), float(x1a.y), float(x2a.y), float(x3a.y)));
        a2 += dot(wv, float4(float(x0a.z), float(x1a.z), float(x2a.z), float(x3a.z)));
        a3 += dot(wv, float4(float(x0a.w), float(x1a.w), float(x2a.w), float(x3a.w)));
        a4 += dot(wv, float4(float(x0b.x), float(x1b.x), float(x2b.x), float(x3b.x)));
        a5 += dot(wv, float4(float(x0b.y), float(x1b.y), float(x2b.y), float(x3b.y)));
        a6 += dot(wv, float4(float(x0b.z), float(x1b.z), float(x2b.z), float(x3b.z)));
        a7 += dot(wv, float4(float(x0b.w), float(x1b.w), float(x2b.w), float(x3b.w)));
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
    if (lane == 0u) {
        if (bn > 0u) O[(b0 + 0u) * P.rows + r] = a0;
        if (bn > 1u) O[(b0 + 1u) * P.rows + r] = a1;
        if (bn > 2u) O[(b0 + 2u) * P.rows + r] = a2;
        if (bn > 3u) O[(b0 + 3u) * P.rows + r] = a3;
        if (bn > 4u) O[(b0 + 4u) * P.rows + r] = a4;
        if (bn > 5u) O[(b0 + 5u) * P.rows + r] = a5;
        if (bn > 6u) O[(b0 + 6u) * P.rows + r] = a6;
        if (bn > 7u) O[(b0 + 7u) * P.rows + r] = a7;
    }
}

// 8b. Fused Hardware MMA for DeltaNet wA + wB at prefill B >= 16 (reads XT ONCE for both wA and wB!)
//     Grid: (ceil(B/16), ceil(rows/16), 1), 128 threads (4 SGs), 6 KB shmem!
kernel void gemm_f32_ab_mma(
    device const float *WA [[buffer(0)]],
    device const float *WB [[buffer(1)]],
    device const half  *XT [[buffer(2)]],
    device float       *OA [[buffer(3)]],
    device float       *OB [[buffer(4)]],
    constant SmallP    &P [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half sW[32 * 64]; // 4096 B (rows 0..15 = WA, rows 16..31 = WB)
    threadgroup half sX[64 * 16]; // 2048 B
    uint b0 = gid.x * 16u;
    uint r0 = gid.y * 16u;
    uint st = P.stride;
    uint isB = sg >> 1;
    uint bOff = (sg & 1u) * 8u;
    uint rOff = isB * 16u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < P.cols; k0 += 64u) {
        for (uint i = tid; i < 256u; i += 128u) {
            uint rr = i >> 4, k4 = (i & 15u) * 4u;
            uint r = r0 + rr, k = k0 + k4;
            bool ok = (r < P.rows) && ((k + 3u) < P.cols);
            ((threadgroup half4 *)sW)[i] = ok
                ? half4(((device const float4 *)(WA + (ulong)r * P.cols + k))[0])
                : half4(0.0h);
            ((threadgroup half4 *)sW)[256u + i] = ok
                ? half4(((device const float4 *)(WB + (ulong)r * P.cols + k))[0])
                : half4(0.0h);
        }
        for (uint i = tid; i < 256u; i += 128u) {
            uint kk = i >> 2, b4 = (i & 3u) * 4u;
            uint k = k0 + kk, b = b0 + b4;
            ((threadgroup half4 *)sX)[i] = (k < P.cols && (b + 3u) < P.B)
                ? ((device const half4 *)(XT + (ulong)k * st + b))[0]
                : half4(
                    (k < P.cols && b + 0u < P.B) ? XT[(ulong)k * st + b + 0u] : 0.0h,
                    (k < P.cols && b + 1u < P.B) ? XT[(ulong)k * st + b + 1u] : 0.0h,
                    (k < P.cols && b + 2u < P.B) ? XT[(ulong)k * st + b + 2u] : 0.0h,
                    (k < P.cols && b + 3u < P.B) ? XT[(ulong)k * st + b + 3u] : 0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 8u) {
            simdgroup_half8x8 a0, a1, bm;
            simdgroup_load(a0, sW + (rOff + 0u) * 64u + kk, 64);
            simdgroup_load(a1, sW + (rOff + 8u) * 64u + kk, 64);
            simdgroup_load(bm, sX + kk * 16u + bOff, 16);
            simdgroup_multiply_accumulate(acc0, a0, bm, acc0);
            simdgroup_multiply_accumulate(acc1, a1, bm, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sO = (threadgroup float *)sW; // 512 floats = 2048 B fits inside sW
    simdgroup_store(acc0, sO + (rOff + 0u) * 16u + bOff, 16);
    simdgroup_store(acc1, sO + (rOff + 8u) * 16u + bOff, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 256u; i += 128u) {
        uint bb = i >> 4, rr = i & 15u;
        if ((b0 + bb) < P.B && (r0 + rr) < P.rows) {
            OA[(ulong)(b0 + bb) * P.rows + (r0 + rr)] = sO[rr * 16u + bb];
            OB[(ulong)(b0 + bb) * P.rows + (r0 + rr)] = sO[(16u + rr) * 16u + bb];
        }
    }
}

// 8b. Fused Batched FP32 GEMM for DeltaNet wA + wB reading each W row ONCE across all B tokens!
//     Grid = (rows=48, 2, 1), TG = (128, 1, 1). y=0 -> wA/outA, y=1 -> wB/outB.
kernel void gemv_f32_ab_fused_xt(
    device const float4 *wA   [[buffer(0)]],
    device const float4 *wB   [[buffer(1)]],
    device const half   *XT   [[buffer(2)]], // [cols, stride]
    device float        *outA [[buffer(3)]], // [B, rows]
    device float        *outB [[buffer(4)]], // [B, rows]
    constant SmallP     &P    [[buffer(5)]],
    uint3 gid  [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sRed[4][16];
    uint r     = gid.x;
    uint which = gid.y;
    uint b0    = gid.z * 16u;
    if (r >= P.rows || b0 >= P.B) return;
    uint cols4 = P.cols >> 2;
    uint st = P.stride;
    uint bn = min(16u, P.B - b0);
    device const float4 *wr = ((which == 0u) ? wA : wB) + (ulong)r * cols4;

    if (st == 1u) {
        float a0 = 0.0f;
        for (uint c = tid; c < cols4; c += 128u) {
            float4 wv = wr[c];
            float4 xv = float4(((device const half4 *)XT)[c]);
            a0 += dot(wv, xv);
        }
        float s = simd_sum(a0);
        if (lane == 0u) sRed[sg][0] = s;
    } else if (st == 4u) {
        float4 a0 = float4(0.0f);
        device const half4 *xh = (device const half4 *)XT;
        for (uint c = tid; c < cols4; c += 128u) {
            float4 wv = wr[c];
            uint k0 = c * 4u;
            a0 += wv.x * float4(xh[k0]) + wv.y * float4(xh[k0 + 1u]) + wv.z * float4(xh[k0 + 2u]) + wv.w * float4(xh[k0 + 3u]);
        }
        float s0 = simd_sum(a0.x), s1 = simd_sum(a0.y), s2 = simd_sum(a0.z), s3 = simd_sum(a0.w);
        if (lane == 0u) { sRed[sg][0] = s0; sRed[sg][1] = s1; sRed[sg][2] = s2; sRed[sg][3] = s3; }
    } else if (st == 8u) {
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        device const half4 *xh = (device const half4 *)XT;
        for (uint c = tid; c < cols4; c += 128u) {
            float4 wv = wr[c];
            uint k0 = c * 8u;
            a0 += wv.x * float4(xh[k0])      + wv.y * float4(xh[k0 + 2u]) + wv.z * float4(xh[k0 + 4u]) + wv.w * float4(xh[k0 + 6u]);
            a1 += wv.x * float4(xh[k0 + 1u]) + wv.y * float4(xh[k0 + 3u]) + wv.z * float4(xh[k0 + 5u]) + wv.w * float4(xh[k0 + 7u]);
        }
        float4 s0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
        float4 s1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));
        if (lane == 0u) {
            sRed[sg][0] = s0.x; sRed[sg][1] = s0.y; sRed[sg][2] = s0.z; sRed[sg][3] = s0.w;
            sRed[sg][4] = s1.x; sRed[sg][5] = s1.y; sRed[sg][6] = s1.z; sRed[sg][7] = s1.w;
        }
    } else {
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        uint st4 = st >> 2;
        uint b04 = b0 >> 2;
        device const half4 *xh = (device const half4 *)XT;
        if (bn > 8u) {
            for (uint c = tid; c < cols4; c += 128u) {
                float4 wv = wr[c];
                ulong k0 = (ulong)(c * 4u) * st4 + b04;
                a0 += wv.x * float4(xh[k0])      + wv.y * float4(xh[k0 + st4])      + wv.z * float4(xh[k0 + 2ul * st4])      + wv.w * float4(xh[k0 + 3ul * st4]);
                a1 += wv.x * float4(xh[k0 + 1u]) + wv.y * float4(xh[k0 + st4 + 1u]) + wv.z * float4(xh[k0 + 2ul * st4 + 1u]) + wv.w * float4(xh[k0 + 3ul * st4 + 1u]);
                a2 += wv.x * float4(xh[k0 + 2u]) + wv.y * float4(xh[k0 + st4 + 2u]) + wv.z * float4(xh[k0 + 2ul * st4 + 2u]) + wv.w * float4(xh[k0 + 3ul * st4 + 2u]);
                a3 += wv.x * float4(xh[k0 + 3u]) + wv.y * float4(xh[k0 + st4 + 3u]) + wv.z * float4(xh[k0 + 2ul * st4 + 3u]) + wv.w * float4(xh[k0 + 3ul * st4 + 3u]);
            }
        } else {
            for (uint c = tid; c < cols4; c += 128u) {
                float4 wv = wr[c];
                ulong k0 = (ulong)(c * 4u) * st4 + b04;
                a0 += wv.x * float4(xh[k0])      + wv.y * float4(xh[k0 + st4])      + wv.z * float4(xh[k0 + 2ul * st4])      + wv.w * float4(xh[k0 + 3ul * st4]);
                a1 += wv.x * float4(xh[k0 + 1u]) + wv.y * float4(xh[k0 + st4 + 1u]) + wv.z * float4(xh[k0 + 2ul * st4 + 1u]) + wv.w * float4(xh[k0 + 3ul * st4 + 1u]);
            }
        }
        float4 s0 = float4(simd_sum(a0.x), simd_sum(a0.y), simd_sum(a0.z), simd_sum(a0.w));
        float4 s1 = float4(simd_sum(a1.x), simd_sum(a1.y), simd_sum(a1.z), simd_sum(a1.w));
        float4 s2 = float4(simd_sum(a2.x), simd_sum(a2.y), simd_sum(a2.z), simd_sum(a2.w));
        float4 s3 = float4(simd_sum(a3.x), simd_sum(a3.y), simd_sum(a3.z), simd_sum(a3.w));
        if (lane == 0u) {
            sRed[sg][0]  = s0.x; sRed[sg][1]  = s0.y; sRed[sg][2]  = s0.z; sRed[sg][3]  = s0.w;
            sRed[sg][4]  = s1.x; sRed[sg][5]  = s1.y; sRed[sg][6]  = s1.z; sRed[sg][7]  = s1.w;
            sRed[sg][8]  = s2.x; sRed[sg][9]  = s2.y; sRed[sg][10] = s2.z; sRed[sg][11] = s2.w;
            sRed[sg][12] = s3.x; sRed[sg][13] = s3.y; sRed[sg][14] = s3.z; sRed[sg][15] = s3.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < bn) {
        float tot = (sRed[0][tid] + sRed[1][tid]) + (sRed[2][tid] + sRed[3][tid]);
        device float *dst = (which == 0u) ? outA : outB;
        dst[(ulong)(b0 + tid) * P.rows + r] = tot;
    }
}
