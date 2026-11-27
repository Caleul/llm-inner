#include "profiler.h"
#include "layer_dispatch.h"
#include "layer_ops.h"
#include "mtp_engine.h"
#include "trace.h"
#include "utils.h"
#include <stdio.h>
#include <string.h>

void engine_run_profile(EngineContext *ctx) {
    EnginePipelines *P = &ctx->pipe;
    printf("\n=== llm-inner Metal GPU Component Profile (%s | %dL SB512 + Exact INT8 lm_head | delta=%s | epilogue=%d | aot0ulp=%d) ===\n",
           MODEL_NAME, NUM_LAYERS,
           ctx->cfg.useDeltaWy ? "wy" : "seq",
           ctx->cfg.useEpilogue,
           ctx->cfg.useAotZeroUlp);
    printf("  %4s | %10s (%6s) | %8s | %9s | %10s | %9s | %9s | %8s\n",
           "B", "LUT4b", "TFLOPS", "DeltaNet", "FlashAttn", "Norms/Swi", "ExactLM8", "Sum(Ex)", "tok/s");
    uint32_t profBs[] = { 1, 3, 4, 6, 8, 16, 32, 64, 128, 256, 512 };
    int nProf = (int)(sizeof(profBs) / sizeof(profBs[0]));
    uint32_t profileBaseCtx = (ctx->cfg.profileCtx > 0) ? (uint32_t)ctx->cfg.profileCtx : 128u;
    if (profileBaseCtx + 16u >= ctx->cfg.maxCtx) profileBaseCtx = ctx->cfg.maxCtx - 17u;
    uint32_t profileBMax = (ctx->cfg.profileBMax > 0) ? (uint32_t)ctx->cfg.profileBMax : 512u;
    for (int bi = 0; bi < nProf; bi++) {
        uint32_t B = profBs[bi];
        if (B > ctx->prefillCap || B > profileBMax) continue;
        uint32_t st = xt_stride_for_B(B);
        uint32_t uM4 = (uint32_t)ctx->cfg.useMitchell;
        int isPref = (B > 8u) ? 1 : 0;
        int useEpi = ctx->cfg.useEpilogue ? 1 : 0;
        TreeMetaHost tm;
        memset(&tm, 0, sizeof(tm));
        tm.B = B; tm.activeSlot = 0; tm.stride = st; tm.useM4 = uM4;
        tm.mActiveSlot = 0; tm.mScratchSlot = 1;
        tm.mSaveNode0 = (B == 1u) ? 1u : 0u;
        tm.mSaveLast  = (B > 1u) ? 1u : 0u;
        tm.isPrefill  = isPref ? 1u : 0u;
        tm.mSaveTargetPlus1 = 0u;
        if (isPref) {
            tm.workSlot[0] = 1u;
        } else {
            for (uint32_t b = 0; b < B; b++) { tm.parent[b] = (int32_t)b - 1; tm.workSlot[b] = b + 1u; }
        }
        AttnTreeHost ap;
        memset(&ap, 0, sizeof(ap));
        ap.basePos = profileBaseCtx; ap.maxCtx = ctx->cfg.maxCtx; ap.B = B; ap.stride = st; ap.useM4 = uM4;
        ap.linearCausal = isPref ? 1u : 0u;
        ap.pad0 = (ctx->cfg.useRopeTable && isPref && B >= 16u) ? 1u : 0u;
        if (!isPref) {
            for (uint32_t b = 0; b < B; b++) { ap.depth[b] = b; ap.ancMask[b] = (1u << (b + 1u)) - 1u; }
        }

        double dG = 1e9, dD = 1e9, dA = 1e9, dN = 1e9, dEx = 1e9;
        for (int it = 0; it < 3; it++) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l)) {
                        encode_collapsed_pair(ctx, enc, l, B, st);
                        l++;
                        continue;
                    }
#endif
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind == 0) {
#if ENABLE_HORIZONTAL_FUSION
                        if (B <= 8u) {
                            encode_sb512_hsuper2(ctx, enc, L->buf, &L->wQkv, ctx->bQkv, &L->wZ, ctx->bZ, ctx->bXnXT, B);
                        } else {
                            encode_sb512(ctx, enc, L->buf, &L->wQkv, ctx->bXnXT, ctx->bQkv, B);
                            encode_sb512(ctx, enc, L->buf, &L->wZ,   ctx->bXnXT, ctx->bZ,   B);
                        }
#else
                        encode_sb512(ctx, enc, L->buf, &L->wQkv, ctx->bXnXT, ctx->bQkv, B);
                        encode_sb512(ctx, enc, L->buf, &L->wZ,   ctx->bXnXT, ctx->bZ,   B);
#endif
                    } else {
#if ENABLE_HORIZONTAL_FUSION
                        if (B <= 8u) {
                            encode_sb512_hsuper3(ctx, enc, L->buf, &L->wQ, ctx->bQkv, &L->wK, ctx->bKraw, &L->wV, ctx->bVraw, ctx->bXnXT, B);
                        } else {
                            encode_sb512(ctx, enc, L->buf, &L->wQ, ctx->bXnXT, ctx->bQkv,  B);
                            encode_sb512(ctx, enc, L->buf, &L->wK, ctx->bXnXT, ctx->bKraw, B);
                            encode_sb512(ctx, enc, L->buf, &L->wV, ctx->bXnXT, ctx->bVraw, B);
                        }
#else
                        encode_sb512(ctx, enc, L->buf, &L->wQ, ctx->bXnXT, ctx->bQkv,  B);
                        encode_sb512(ctx, enc, L->buf, &L->wK, ctx->bXnXT, ctx->bKraw, B);
                        encode_sb512(ctx, enc, L->buf, &L->wV, ctx->bXnXT, ctx->bVraw, B);
#endif
                    }
                    if (useEpi) {
                        encode_sb512_res(ctx, enc, L->buf, &L->wO, ctx->bMixXT, ctx->bH, ctx->bR, B, st);
                        encode_sb512_gate_up_swiglu(ctx, enc, L->buf, &L->wGate, &L->wUp,
                                                    ctx->bXnXT, ctx->bActXT, B, st, uM4);
                        encode_sb512_res(ctx, enc, L->buf, &L->wDown, ctx->bActXT, ctx->bR, ctx->bH, B, st);
                    } else {
                        encode_sb512(ctx, enc, L->buf, &L->wO,    ctx->bMixXT, ctx->bOout, B);
                        encode_sb512(ctx, enc, L->buf, &L->wGate, ctx->bXnXT,  ctx->bGate, B);
                        encode_sb512(ctx, enc, L->buf, &L->wUp,   ctx->bXnXT,  ctx->bUp,   B);
                        encode_sb512(ctx, enc, L->buf, &L->wDown, ctx->bActXT, ctx->bDown, B);
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dG) dG = ms;
            }

#if HAS_DELTANET
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind != 0) continue;
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
                    int di = ctx->deltaIdOf[l];
                    encode_deltanet_ab(ctx, enc, L, B, st);
                    [enc setComputePipelineState:P->pDConv];
                    [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
                    [enc setBuffer:L->buf offset:L->convWOff atIndex:1];
                    [enc setBuffer:ctx->bufDeltaC[di] offset:0 atIndex:2];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:3];
                    [enc setBytes:&tm length:sizeof(tm) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((DELTA_QKV + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:P->pDQK];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:0];
                    [enc setBuffer:ctx->bQn offset:0 atIndex:1];
                    [enc setBuffer:ctx->bKn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(DELTA_KH, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    encode_deltanet_rec(ctx, enc, L, di, &tm);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dD) dD = ms;
            }
#else
            dD = 0.0;
#endif
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind != 1) continue;
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
                    int ai = ctx->attnIdOf[l];
                    [enc setComputePipelineState:P->pPrepKV];
                    [enc setBuffer:ctx->bKraw offset:0 atIndex:0];
                    [enc setBuffer:ctx->bVraw offset:0 atIndex:1];
                    [enc setBuffer:L->buf offset:L->kNormOff atIndex:2];
                    [enc setBuffer:ctx->bufInvFreq offset:0 atIndex:3];
                    [enc setBuffer:ctx->bufKCache[ai] offset:0 atIndex:4];
                    [enc setBuffer:ctx->bufVCache[ai] offset:0 atIndex:5];
                    [enc setBuffer:ctx->bufRopeTab offset:0 atIndex:7];
#if MODEL_KV_INT8
                    [enc setBuffer:ctx->bufKScale[ai] offset:0 atIndex:8];
                    [enc setBuffer:ctx->bufVScale[ai] offset:0 atIndex:9];
#endif
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ATTN_KVH, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    encode_attn_flash(ctx, enc, L, ai, &ap);
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dA) dA = ms;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t totH = B * HIDDEN;
                for (int l = 0; l < NUM_LAYERS; l++) {
#if ENABLE_CROSS_LAYER_COLLAPSE
                    if (metal_layer_is_collapsed(l) || (l > 0 && metal_layer_is_collapsed(l - 1))) continue;
#endif
                    const LayerPack *L = &ctx->layers[l];
                    encode_rmsnorm_xt(ctx, enc, ctx->bH, 0, L->buf, L->inNormOff, ctx->bXnXT, HIDDEN, B, st);
                    if (useEpi) {
                        encode_rmsnorm_xt(ctx, enc, ctx->bR, 0, L->buf, L->postNormOff, ctx->bXnXT, HIDDEN, B, st);
                    } else {
                        encode_res_add_rmsnorm_xt(ctx, enc, ctx->bH, ctx->bOout, L->buf, L->postNormOff,
                                                  ctx->bR, ctx->bXnXT, HIDDEN, B, st);
                        encode_swiglu_xt(ctx, enc, ctx->bGate, ctx->bUp, ctx->bActXT, INTER, B, st, uM4);
                        encode_vec_add(ctx, enc, ctx->bR, ctx->bDown, ctx->bH, totH, B);
                    }
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dN) dN = ms;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t lmB = (isPref || B > (uint32_t)MAX_B) ? 1u : B;
                uint32_t lmSt = (isPref || B > (uint32_t)MAX_B) ? 1u : st;
                encode_exact_lmhead(ctx, enc, lmB, lmSt);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < dEx) dEx = ms;
            }
        }
        double sumEx = dG + dD + dA + dN + dEx;
        double tokSec = (double)B * 1000.0 / sumEx;
        double layerWeights = (ctx->totalLayerBytes / 272.0) * 512.0;
        double tflops = (2.0 * (double)B * layerWeights) / (dG * 1e9);
        printf("  B=%3u | %7.2f ms (%5.2f) | %5.2f ms | %6.2f ms | %7.2f ms | %6.2f ms | %6.2f ms | %6.1f\n",
               B, dG, tflops, dD, dA, dN, dEx, sumEx, tokSec);
    }

#if HAS_DELTANET
    printf("\n=== DeltaNet %dL Sub-Component Breakdown (seq vs Chunkwise WY MMA) ===\n", NUM_DELTANET_LAYERS);
    printf("  %-11s | %7s -> %7s | %6s | %5s | %7s -> %7s (%5s) | %7s -> %7s (%5s)\n",
           "Topology", "wA+wB_s", "wA+wB_f", "Conv", "QK", "Rec_seq", "Rec_wy", "Gain", "Tot_seq", "Tot_wy", "Gain");
    struct { const char *name; uint32_t B; int isTree; int isPref; } dCases[] = {
        { "B=1  lin",   1u,  0, 0 },
        { "B=4  mtp3",  4u,  0, 0 },
        { "B=6  tree6", 6u,  1, 0 },
        { "B=8  tree8", 8u,  1, 0 },
        { "B=16 pref",  16u, 0, 1 },
    };
    int savedWy = ctx->cfg.useDeltaWy;
    for (size_t ci = 0; ci < sizeof(dCases) / sizeof(dCases[0]); ci++) {
        uint32_t B = dCases[ci].B;
        uint32_t st = xt_stride_for_B(B);
        TreeMetaHost tm;
        memset(&tm, 0, sizeof(tm));
        tm.B = B; tm.activeSlot = 0; tm.stride = st; tm.useM4 = (uint32_t)ctx->cfg.useMitchell;
        tm.mActiveSlot = 0; tm.mScratchSlot = 1;
        tm.isPrefill = dCases[ci].isPref ? 1u : 0u;
        if (dCases[ci].isPref) {
            tm.mSaveLast = 1u; tm.workSlot[0] = 1u;
        } else if (dCases[ci].isTree) {
            tm.mSaveNode0 = 1u;
            tm.parent[0] = -1; tm.workSlot[0] = 1u;
            for (uint32_t b = 1; b < B; b++) {
                tm.parent[b] = (b == 1u || b == 2u) ? 0 : (int32_t)(b - 2u);
                tm.workSlot[b] = b + 1u;
            }
        } else {
            tm.mSaveNode0 = (B == 1u) ? 1u : 0u;
            tm.mSaveLast  = (B > 1u) ? 1u : 0u;
            for (uint32_t b = 0; b < B; b++) { tm.parent[b] = (int32_t)b - 1; tm.workSlot[b] = b + 1u; }
        }
        double tAbS = 1e9, tAbF = 1e9, tCv = 1e9, tQk = 1e9, tRecS = 1e9, tRecW = 1e9;
        for (int it = 0; it < 3; it++) {
            for (int mode = 0; mode < 2; mode++) {
                ctx->cfg.useDeltaWy = mode;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < NUM_LAYERS; l++) {
                        if (ctx->layers[l].kind == 0) encode_deltanet_ab(ctx, enc, &ctx->layers[l], B, st);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    if (mode == 0 && ms < tAbS) tAbS = ms;
                    if (mode == 1 && ms < tAbF) tAbF = ms;
                }
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (int l = 0; l < NUM_LAYERS; l++) {
                        if (ctx->layers[l].kind == 0) encode_deltanet_rec(ctx, enc, &ctx->layers[l], ctx->deltaIdOf[l], &tm);
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    if (mode == 0 && ms < tRecS) tRecS = ms;
                    if (mode == 1 && ms < tRecW) tRecW = ms;
                }
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    const LayerPack *L = &ctx->layers[l];
                    if (L->kind != 0) continue;
                    [enc setComputePipelineState:P->pDConv];
                    [enc setBuffer:ctx->bQkv offset:0 atIndex:0];
                    [enc setBuffer:L->buf offset:L->convWOff atIndex:1];
                    [enc setBuffer:ctx->bufDeltaC[ctx->deltaIdOf[l]] offset:0 atIndex:2];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:3];
                    [enc setBytes:&tm length:sizeof(tm) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((DELTA_QKV + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < tCv) tCv = ms;
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < NUM_LAYERS; l++) {
                    if (ctx->layers[l].kind != 0) continue;
                    [enc setComputePipelineState:P->pDQK];
                    [enc setBuffer:ctx->bMixed offset:0 atIndex:0];
                    [enc setBuffer:ctx->bQn offset:0 atIndex:1];
                    [enc setBuffer:ctx->bKn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(DELTA_KH, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (ms < tQk) tQk = ms;
            }
        }
        double totS = tAbS + tCv + tQk + tRecS;
        double totW = tAbF + tCv + tQk + tRecW;
        printf("  %-11s | %4.2f ms -> %4.2f ms | %4.2fms | %4.2fms | %4.2f ms -> %4.2f ms (%4.2fx) | %4.2f ms -> %4.2f ms (%4.2fx)\n",
               dCases[ci].name, tAbS, tAbF, tCv, tQk, tRecS, tRecW, tRecS / tRecW, totS, totW, totS / totW);
    }
    uint32_t cPath[4] = { 0u, 1u, 2u, 3u };
    double tCS = 1e9, tCW = 1e9;
    for (int it = 0; it < 3; it++) {
        for (int mode = 0; mode < 2; mode++) {
            ctx->cfg.useDeltaWy = mode;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_commit_delta_path(ctx, enc, 0, 1, cPath, 4);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (mode == 0 && ms < tCS) tCS = ms;
                if (mode == 1 && ms < tCW) tCW = ms;
            }
        }
    }
    ctx->cfg.useDeltaWy = savedWy;
    printf("  Commit%dL (pathLen=4): seq=%.2f ms -> wy=%.2f ms (%.2fx)\n",
           NUM_DELTANET_LAYERS, tCS, tCW, tCS / tCW);
#endif

#if HAS_MTP
    double tM3 = 1e9, tM4 = 1e9, tT6 = 1e9, tT8 = 1e9;
    for (int it = 0; it < 3; it++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int k = 0; k < 3; k++) {
                encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, 128u + (uint32_t)k, 128u, 1,
                                (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tM3) tM3 = ms;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int k = 0; k < 4; k++) {
                encode_mtp_pass(ctx, enc, (size_t)k * 4, 1, 0, 128u + (uint32_t)k, 128u, 1,
                                (size_t)(k + 1) * 4, (size_t)-1, (size_t)k * sizeof(Top2Host), 0, 0);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tM4) tM4 = ms;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_mtp_pass(ctx, enc, 0, 1, 0, 128u, 129u, 1, 4, 8, 0, 0, 0);
            encode_mtp_pass(ctx, enc, 4, 2, 1, 129u, 129u, 1, 12, (size_t)-1, sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
            encode_mtp_pass(ctx, enc, 12, 1, 0, 130u, 129u, 1, 20, (size_t)-1, 3 * sizeof(Top2Host), 0, 0);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tT6) tT6 = ms;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_mtp_pass(ctx, enc, 0,  1, 0, 128u, 129u, 1, 4, 8, 0, 0, 0);
            encode_mtp_pass(ctx, enc, 4,  2, 1, 129u, 129u, 1, 12, (size_t)-1, sizeof(Top2Host), 16, 2 * sizeof(Top2Host));
            encode_mtp_pass(ctx, enc, 12, 2, 0, 130u, 129u, 1, 20, (size_t)-1, 3 * sizeof(Top2Host), 24, 4 * sizeof(Top2Host));
            encode_mtp_pass(ctx, enc, 20, 1, 0, 131u, 129u, 1, 28, (size_t)-1, 5 * sizeof(Top2Host), 0, 0);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms < tT8) tT8 = ms;
        }
    }
    printf("  MTP 1-CB Draft Times: MTP3=%.2f ms | MTP4=%.2f ms | Tree6=%.2f ms | Tree8=%.2f ms | RSS=%.2f GB\n",
           tM3, tM4, tT6, tT8, get_rss_gb());
#endif
    if (ctx->cfg.doTrace) {
        printf("  Trace totals: dispatches=%llu setB=%llu setBy=%llu cbs=%llu cbWall=%.1f ms gpu=%.1f ms\n",
               (unsigned long long)ctx->state->trace.dispatches,
               (unsigned long long)ctx->state->trace.setBufferCalls,
               (unsigned long long)ctx->state->trace.setBytesCalls,
               (unsigned long long)ctx->state->trace.commandBuffers,
               ctx->state->trace.cbWallMs, ctx->state->trace.gpuMs);
    }
}
