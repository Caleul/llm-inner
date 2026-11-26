#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float fast_exp_m4(float z, uint useM4) {
    if (!useM4) return exp(z);
    float y = clamp(z * 1.44269504f, -126.0f, 126.0f);
    float kf = floor(y);
    int k = int(kf);
    float f = y - kf;
    float val;
    if (f < 0.25f) val = 0.7568285f * f + 0.9986f;
    else if (f < 0.50f) val = 0.9000258f * f + 0.9625f;
    else if (f < 0.75f) val = 1.0703171f * f + 0.8770f;
    else val = 1.2728287f * f + 0.7248f;
    return val * as_type<float>(uint((k + 127) << 23));
}
inline float fast_sig(float x, uint useM4) { return 1.0f / (1.0f + fast_exp_m4(-x, useM4)); }
#ifndef M_PWL_ACT_MODE
#define M_PWL_ACT_MODE 0
#endif

inline float pwl_silu_mode(float x) {
#if M_PWL_ACT_MODE == 1
    // pwl_3seg (exact match to vertical-sram-megablock.planner.ts & CUDA)
    if (x <= -5.5f) return 0.0f;
    if (x <= -1.1f) return -0.082321f * x - 0.452767f;
    if (x <=  0.6f) return  0.399475f * x + 0.077209f;
    if (x <= 3.75f) return  1.089875f * x - 0.337031f;
    return x;
#elif M_PWL_ACT_MODE == 2
    // pwl_5seg (exact match to vertical-sram-megablock.planner.ts & CUDA)
    if (x <= -5.5f) return 0.0f;
    if (x <= -2.1f) return -0.067383f * x - 0.370608f;
    if (x <= -0.9f) return -0.059202f * x - 0.353427f;
    if (x <= 0.25f) return  0.348426f * x + 0.013438f;
    if (x <=  1.5f) return  0.900654f * x - 0.124619f;
    if (x <=  4.5f) return  1.091213f * x - 0.410457f;
    return x;
#elif M_PWL_ACT_MODE == 3
    // hard_swish
    if (x <= -3.0f) return 0.0f;
    if (x >=  3.0f) return x;
    return x * (x + 3.0f) * (1.0f / 6.0f);
#elif M_PWL_ACT_MODE == 4
    // relu_approx
    return max(0.0f, x);
#else
    return x;
#endif
}

inline float fast_silu(float x, uint useM4) {
#if M_PWL_ACT_MODE != 0
    (void)useM4;
    return pwl_silu_mode(x);
#else
    return x * fast_sig(x, useM4);
#endif
}
inline float fast_softplus(float x, uint useM4) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return fast_exp_m4(x, useM4);
    return log(1.0f + fast_exp_m4(x, useM4));
}

// Precise helpers for the DeltaNet gates. These feed decay = exp(-exp(A_log) * softplus(a + dt_bias)),
// which compounds once per token in the recurrent state, so they never use the piecewise approximation.
inline float precise_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

// softplus(x) = max(x, 0) + log1p(exp(-|x|)), with log1p(t) evaluated as log(u) * t / (u - 1), u = 1 + t.
inline float precise_softplus(float x) {
    if (x > 20.0f) return x;
    float t = precise::exp(-fabs(x));
    float u = 1.0f + t;
    float l1p = (u == 1.0f) ? t : precise::log(u) * (t / (u - 1.0f));
    return max(x, 0.0f) + l1p;
}

inline float deltanet_decay(float aLogExp, float aPlusDt) {
    return precise::exp(-aLogExp * precise_softplus(aPlusDt));
}

struct GemvP { uint rows; uint cols; uint B; uint nSB; };
struct NormP { uint H; uint stride; uint B; uint pad; };
struct SwiP  { uint N; uint B; uint stride; uint useM4; };
struct SmallP { uint rows; uint cols; uint B; uint stride; };
struct GemvResP    { uint rows; uint cols; uint B; uint nSB; uint stride; uint writeRowMajor; uint pad0; uint pad1; };
struct GemvGateUpP { uint rows; uint cols; uint B; uint nSB; uint stride; uint useM4; uint pad0; uint pad1; };

// 1. RMSNorm writing directly to XT[H, stride] (stride=1 for B=1, 4 for B=2..4, 8 for B=5..8)!
kernel void rmsnorm_to_xt(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device half        *Y [[buffer(2)]],
    constant NormP     &P [[buffer(3)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sSum[8];
    device const float *xr = X + (ulong)b * P.H;
    float ss = 0.0f;
    for (uint i = tid; i < P.H; i += 256u) { float v = xr[i]; ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
        sSum[0] = rsqrt(tot / float(P.H) + M_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sSum[0];
    uint st = P.stride;
    for (uint i = tid; i < P.H; i += 256u) {
        Y[(ulong)i * st + b] = half(xr[i] * inv * W[i]);
    }
}

// 1b. Prefill RMSNorm pass 1: float4 sum-of-squares -> Inv[B] (high occupancy for B >= 16)
kernel void rmsnorm_inv(
    device const float4 *X [[buffer(0)]],
    device float        *Inv [[buffer(1)]],
    constant NormP      &P [[buffer(2)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sSum[8];
    uint H4 = P.H >> 2;
    device const float4 *xr = X + (ulong)b * H4;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = xr[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sSum[0] + sSum[1] + sSum[2] + sSum[3]) +
                    (sSum[4] + sSum[5] + sSum[6] + sSum[7]);
        Inv[b] = rsqrt(tot / float(P.H) + M_RMS_EPS);
    }
}

// 2. Residual Add + RMSNorm fused -> writes R[b, H] (f32) and Y_xt[H, stride] (half)!
kernel void res_add_rmsnorm_to_xt(
    device const float *H_in [[buffer(0)]],
    device const float *O_in [[buffer(1)]],
    device const float *W [[buffer(2)]],
    device float       *R_out [[buffer(3)]],
    device half        *Y_out [[buffer(4)]],
    constant NormP     &P [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sSum[8];
    ulong off = (ulong)b * P.H;
    float ss = 0.0f;
    for (uint i = tid; i < P.H; i += 256u) {
        float v = H_in[off + i] + O_in[off + i];
        R_out[off + i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = sSum[0]+sSum[1]+sSum[2]+sSum[3]+sSum[4]+sSum[5]+sSum[6]+sSum[7];
        sSum[0] = rsqrt(tot / float(P.H) + M_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sSum[0];
    uint st = P.stride;
    for (uint i = tid; i < P.H; i += 256u) {
        Y_out[(ulong)i * st + b] = half(R_out[off + i] * inv * W[i]);
    }
}

// 2b. Prefill Residual Add + RMSNorm pass 1: float4 add -> R_out[B, H] + Inv[B]
kernel void res_add_rmsnorm_inv(
    device const float4 *H_in [[buffer(0)]],
    device const float4 *O_in [[buffer(1)]],
    device float4       *R_out [[buffer(2)]],
    device float        *Inv [[buffer(3)]],
    constant NormP      &P [[buffer(4)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sSum[8];
    uint H4 = P.H >> 2;
    ulong off = (ulong)b * H4;
    float ss = 0.0f;
    for (uint i = tid; i < H4; i += 256u) {
        float4 v = H_in[off + i] + O_in[off + i];
        R_out[off + i] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) sSum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = (sSum[0] + sSum[1] + sSum[2] + sSum[3]) +
                    (sSum[4] + sSum[5] + sSum[6] + sSum[7]);
        Inv[b] = rsqrt(tot / float(P.H) + M_RMS_EPS);
    }
}

// 2c. Shared coalesced 32x32 tiled scale + transpose -> Y[H, stride] (half) for prefill B >= 16!
kernel void scale_to_xt_tiled(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *Inv [[buffer(2)]],
    device half        *Y [[buffer(3)]],
    constant NormP     &P [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sTile[32][33];
    uint i0 = gid.x * 32u, b0 = gid.y * 32u;
    uint blk = min(32u, P.B - b0);
    uint nI  = min(32u, P.H - i0);
    uint i = i0 + lane;
    if (lane < nI) {
        float w = W[i];
        for (uint m = sg; m < blk; m += 4u) {
            sTile[lane][m] = half(X[(ulong)(b0 + m) * P.H + i] * Inv[b0 + m] * w);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < blk) {
        uint st = P.stride;
        for (uint r = sg; r < nI; r += 4u) {
            Y[(ulong)(i0 + r) * st + (b0 + lane)] = sTile[r][lane];
        }
    }
}

// 3. Residual Add only: Out = A + B
kernel void copy_f32(
    device const float *Src [[buffer(0)]],
    device float       *Dst [[buffer(1)]],
    constant uint      &N   [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < N) Dst[i] = Src[i];
}

kernel void vec_add_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float       *Out [[buffer(2)]],
    constant uint      &N [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < N) Out[i] = A[i] + B[i];
}

// 3b. Vectorized float4 Residual Add for prefill B >= 16
kernel void vec_add_f32_v4(
    device const float4 *A [[buffer(0)]],
    device const float4 *B [[buffer(1)]],
    device float4       *Out [[buffer(2)]],
    constant uint       &N4 [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < N4) Out[i] = A[i] + B[i];
}

// 4. Fused SwiGLU writing directly to XT[N, stride]! (grid = ((N+255)/256, B, 1))
kernel void swiglu_to_xt(
    device const float *Gate [[buffer(0)]],
    device const float *Up [[buffer(1)]],
    device half        *Y [[buffer(2)]],
    constant SwiP      &P [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x, b = gid.y;
    if (i < P.N && b < P.B) {
        ulong off = (ulong)b * P.N + i;
        Y[(ulong)i * P.stride + b] = half(fast_silu(Gate[off], P.useM4) * Up[off]);
    }
}

// 4b. Coalesced 32x32 tiled SwiGLU -> XT[N, stride] for prefill B >= 16!
kernel void swiglu_to_xt_tiled(
    device const float *Gate [[buffer(0)]],
    device const float *Up [[buffer(1)]],
    device half        *Y [[buffer(2)]],
    constant SwiP      &P [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half sTile[32][33];
    uint i0 = gid.x * 32u, b0 = gid.y * 32u;
    uint blk = min(32u, P.B - b0);
    uint nI  = min(32u, P.N - i0);
    uint i = i0 + lane;
    if (lane < nI) {
        for (uint m = sg; m < blk; m += 4u) {
            ulong off = (ulong)(b0 + m) * P.N + i;
            sTile[lane][m] = half(fast_silu(Gate[off], P.useM4) * Up[off]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < blk) {
        uint st = P.stride;
        for (uint r = sg; r < nI; r += 4u) {
            Y[(ulong)(i0 + r) * st + (b0 + lane)] = sTile[r][lane];
        }
    }
}

// 5. GPU Embedding Gather -> float[B, 5120] (for main model prefill/verify!)
kernel void embed_gather_f32(
    device const half *Embed [[buffer(0)]],
    device const uint *Toks [[buffer(1)]],
    device float      *Out [[buffer(2)]],
    constant uint     &B [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x, b = gid.y;
    if (i < M_HIDDEN && b < B) {
        Out[(ulong)b * M_HIDDEN + i] = float(Embed[(ulong)Toks[b] * M_HIDDEN + i]);
    }
}

kernel void embed_gather_i8(
    device const char  *Embed [[buffer(0)]],
    device const half  *Scales [[buffer(1)]],
    device const uint  *Toks [[buffer(2)]],
    device float       *Out [[buffer(3)]],
    constant uint      &B [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint i = gid.x, b = gid.y;
    if (i < M_HIDDEN && b < B) {
        uint tok = Toks[b];
        float scale = float(Scales[tok * (M_HIDDEN / 64u) + (i / 64u)]);
        Out[(ulong)b * M_HIDDEN + i] = float((int)Embed[(ulong)tok * M_HIDDEN + i]) * scale;
    }
}

// 6. MTP Concat + Norm (fp16 and i8 embedding variants).
struct MtpCatP { uint concatHE; uint B; uint stride; uint copyH0; };

// 6a. MTP Concat + Norm with 8-bit embedding (int8 row * per-row scale).
kernel void mtp_concat_norm_gpu_i8(
    device const char  *Embed [[buffer(0)]],
    device const half  *EScales [[buffer(1)]],
    device const uint  *TokIds [[buffer(2)]],
    device const float *H_in [[buffer(3)]],
    device const float *wE [[buffer(4)]],
    device const float *wH [[buffer(5)]],
    device half        *Out [[buffer(6)]],
    constant MtpCatP   &P [[buffer(7)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sE[8], sH[8];
    uint tok = TokIds[b];
    uint nGrp = M_HIDDEN / 64u;
    device const char *eRow = Embed + (ulong)tok * M_HIDDEN;
    device const float *hRow = H_in + (ulong)(P.copyH0 ? 0u : b) * M_HIDDEN;
    float sse = 0.0f, ssh = 0.0f;
    for (uint i = tid; i < M_HIDDEN; i += 256u) {
        float scale = float(EScales[tok * nGrp + (i / 64u)]);
        float ve = float((int)eRow[i]) * scale; sse += ve * ve;
        float vh = hRow[i]; ssh += vh * vh;
    }
    sse = simd_sum(sse); ssh = simd_sum(ssh);
    if (lane == 0u) { sE[sg] = sse; sH[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float te = sE[0]+sE[1]+sE[2]+sE[3]+sE[4]+sE[5]+sE[6]+sE[7];
        float th = sH[0]+sH[1]+sH[2]+sH[3]+sH[4]+sH[5]+sH[6]+sH[7];
        sE[0] = rsqrt(te / float(M_HIDDEN) + M_RMS_EPS);
        sH[0] = rsqrt(th / float(M_HIDDEN) + M_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invE = sE[0], invH = sH[0];
    uint eOff = P.concatHE ? M_HIDDEN : 0u;
    uint hOff = P.concatHE ? 0u : M_HIDDEN;
    uint st = P.stride;
    for (uint i = tid; i < M_HIDDEN; i += 256u) {
        float scale = float(EScales[tok * nGrp + (i / 64u)]);
        float ve = float((int)eRow[i]) * scale;
        Out[(ulong)(eOff + i) * st + b] = half(ve * invE * wE[i]);
        Out[(ulong)(hOff + i) * st + b] = half(hRow[i] * invH * wH[i]);
    }
}
// 6b. MTP Concat + Norm with fp16 embedding.
kernel void mtp_concat_norm_gpu(
    device const half  *Embed [[buffer(0)]],
    device const uint  *TokIds [[buffer(1)]], // [B] token IDs
    device const float *H_in [[buffer(2)]],   // [B, 5120] (if copyH0=1, both b=0,1 read H_in[0]!)
    device const float *wE [[buffer(3)]],
    device const float *wH [[buffer(4)]],
    device half        *Out [[buffer(5)]],    // XT[10240, stride]
    constant MtpCatP   &P [[buffer(6)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sE[8], sH[8];
    uint tok = TokIds[b];
    device const half *eRow = Embed + (ulong)tok * M_HIDDEN;
    device const float *hRow = H_in + (ulong)(P.copyH0 ? 0u : b) * M_HIDDEN;
    float sse = 0.0f, ssh = 0.0f;
    for (uint i = tid; i < M_HIDDEN; i += 256u) {
        float ve = float(eRow[i]); sse += ve * ve;
        float vh = hRow[i];        ssh += vh * vh;
    }
    sse = simd_sum(sse); ssh = simd_sum(ssh);
    if (lane == 0u) { sE[sg] = sse; sH[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float te = sE[0]+sE[1]+sE[2]+sE[3]+sE[4]+sE[5]+sE[6]+sE[7];
        float th = sH[0]+sH[1]+sH[2]+sH[3]+sH[4]+sH[5]+sH[6]+sH[7];
        sE[0] = rsqrt(te / float(M_HIDDEN) + M_RMS_EPS);
        sH[0] = rsqrt(th / float(M_HIDDEN) + M_RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invE = sE[0], invH = sH[0];
    uint eOff = P.concatHE ? M_HIDDEN : 0u;
    uint hOff = P.concatHE ? 0u : M_HIDDEN;
    uint st = P.stride;
    for (uint i = tid; i < M_HIDDEN; i += 256u) {
        Out[(ulong)(eOff + i) * st + b] = half(float(eRow[i]) * invE * wE[i]);
        Out[(ulong)(hOff + i) * st + b] = half(hRow[i] * invH * wH[i]);
    }
}
