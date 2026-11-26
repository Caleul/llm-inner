/* Model-agnostic CUDA Engine: LMW1 loader, AOT constants, forward pass, profiler, Holdout & PPL. */
#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char name[64];
    uint32_t len;
    uint32_t *ids;
} CudaHoldoutPrompt;

static double cuda_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t cuda_fnv1a_tokens(const uint32_t *toks, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        uint32_t v = toks[i];
        for (int b = 0; b < 4; b++) {
            h ^= (v >> (b * 8)) & 0xffu;
            h *= 16777619u;
        }
    }
    return h;
}

static const LmwEntry *cuda_find_lmw_entry(const LmwEntry *entries, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(entries[i].name, name) == 0) return &entries[i];
    }
    return NULL;
}

static int cuda_parse_sb_device(
    const uint8_t *hostBase,
    const uint8_t *devBase,
    size_t len,
    size_t *off,
    uint32_t rows,
    uint32_t cols,
    CudaQMatSB *out
) {
    size_t o = (*off + 15u) & ~(size_t)15u;
    if (o > len || len - o < SB_PAYLOAD_OFF) return -1;
    uint32_t hdr[4];
    memcpy(hdr, hostBase + o, sizeof(hdr));
    if (hdr[3] != SB_MAGIC || hdr[0] != rows || hdr[1] != cols || hdr[2] != cols / SB_WEIGHTS) {
        return -1;
    }
    size_t payload = (size_t)rows * (size_t)hdr[2] * SB_BYTES;
    if (len - o - SB_PAYLOAD_OFF < payload) return -1;
    out->rows = hdr[0];
    out->cols = hdr[1];
    out->nSB = hdr[2];
    out->dCB16 = (const __half *)(devBase + o + SB_HEADER_BYTES);
    out->dSB = (const uint4 *)(devBase + o + SB_PAYLOAD_OFF);
    *off = o + SB_PAYLOAD_OFF + payload;
    return 0;
}

static CudaHoldoutPrompt *cuda_parse_holdout_prompts(const uint8_t *data, size_t len, uint32_t *outN) {
    *outN = 0;
    if (!data || len < 4u) return NULL;
    uint32_t n = 0;
    memcpy(&n, data, 4);
    size_t off = 4;
    CudaHoldoutPrompt *ps = (CudaHoldoutPrompt *)calloc(n ? n : 1u, sizeof(CudaHoldoutPrompt));
    if (!ps) return NULL;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t lens[2];
        if (len - off < sizeof(lens)) break;
        memcpy(lens, data + off, sizeof(lens));
        off += sizeof(lens);
        uint32_t nlen = lens[0], ilen = lens[1];
        if (nlen >= sizeof(ps[i].name) || len - off < nlen + (size_t)ilen * 4u) break;
        memcpy(ps[i].name, data + off, nlen);
        ps[i].name[nlen] = 0;
        off += nlen;
        ps[i].len = ilen;
        ps[i].ids = (uint32_t *)malloc((size_t)ilen * 4u);
        memcpy(ps[i].ids, data + off, (size_t)ilen * 4u);
        off += (size_t)ilen * 4u;
    }
    *outN = n;
    return ps;
}

static int cuda_load_lmw_bundle(
    CudaEngineContext *ctx,
    const char *bundlePath,
    CudaHoldoutPrompt **outPrompts,
    uint32_t *outNumPrompts
) {
    int fd = open(bundlePath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open LMW1 bundle %s\n", bundlePath);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < LMW_PAGE_SIZE) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;

    char err[256];
    if (lmw_validate_toc(base, LMW_PAGE_SIZE, sz, err, sizeof(err)) != 0) {
        fprintf(stderr, "ERROR: invalid LMW1 bundle: %s\n", err);
        munmap(base, sz);
        return -1;
    }
    LmwHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    const LmwEntry *entries = (const LmwEntry *)(base + sizeof(LmwHeader));

    const LmwEntry *eEmb = cuda_find_lmw_entry(entries, hdr.numEntries, "embed_i8.bin");
    if (eEmb) {
        CudaEmbedI8Header eh;
        memcpy(&eh, base + eEmb->offset, sizeof(eh));
        ctx->embedI8 = 1;
        ctx->embedDataOff = eh.dataOff;
        ctx->embedScaleOff = eh.scaleOff;
    } else {
        eEmb = cuda_find_lmw_entry(entries, hdr.numEntries, "embed_fp16.bin");
        ctx->embedI8 = 0;
    }
    if (!eEmb) {
        fprintf(stderr, "ERROR: missing embedding table in bundle\n");
        munmap(base, sz);
        return -1;
    }
    CUDA_CHECK(cudaMalloc(&ctx->dEmbed, (size_t)eEmb->size));
    CUDA_CHECK(cudaMemcpy(ctx->dEmbed, base + eEmb->offset, (size_t)eEmb->size, cudaMemcpyHostToDevice));

    const LmwEntry *eFn = cuda_find_lmw_entry(entries, hdr.numEntries, "final_norm.f32");
    if (!eFn) { munmap(base, sz); return -1; }
    CUDA_CHECK(cudaMalloc(&ctx->dFinalNorm, (size_t)eFn->size));
    CUDA_CHECK(cudaMemcpy(ctx->dFinalNorm, base + eFn->offset, (size_t)eFn->size, cudaMemcpyHostToDevice));

    int nDelta = 0, nAttn = 0;
    for (int l = 0; l < NUM_LAYERS; l++) {
        char name[64];
        snprintf(name, sizeof(name), "layer_%02d.bin", l);
        const LmwEntry *eL = cuda_find_lmw_entry(entries, hdr.numEntries, name);
        if (!eL) { munmap(base, sz); return -1; }
        CudaLayerPack *L = &ctx->layers[l];
        L->bytes = (size_t)eL->size;
        CUDA_CHECK(cudaMalloc(&L->dBuf, L->bytes));
        const uint8_t *hBase = base + eL->offset;
        CUDA_CHECK(cudaMemcpy(L->dBuf, hBase, L->bytes, cudaMemcpyHostToDevice));

        uint32_t lhdr[4];
        memcpy(lhdr, hBase, sizeof(lhdr));
        L->kind = lhdr[0];
        L->layerIdx = lhdr[1];
        size_t off = 16;
        L->inNorm = (const float *)(L->dBuf + off);   off += (size_t)HIDDEN * 4u;
        L->postNorm = (const float *)(L->dBuf + off); off += (size_t)HIDDEN * 4u;

        int bad = 0;
        if (L->kind == 0) {
            ctx->deltaIdOf[l] = nDelta++;
            ctx->attnIdOf[l] = -1;
            L->convW = (const float *)(L->dBuf + off);    off += (size_t)DELTA_QKV * DELTA_CONV * 4u;
            size_t aLogOff = off;
            L->aLog = (const float *)(L->dBuf + off);     off += (size_t)DELTA_VH * 4u;
            L->dtBias = (const float *)(L->dBuf + off);   off += (size_t)DELTA_VH * 4u;
            L->headNorm = (const float *)(L->dBuf + off); off += (size_t)DELTA_HD * 4u;
            L->wA = (const float *)(L->dBuf + off);       off += (size_t)DELTA_VH * HIDDEN * 4u;
            L->wB = (const float *)(L->dBuf + off);       off += (size_t)DELTA_VH * HIDDEN * 4u;
            /* AOT 0-ULP exp(aLog) precomputation */
            float *dExpA = NULL;
            float hExpA[DELTA_VH > 0 ? DELTA_VH : 1];
            const float *hALog = (const float *)(hBase + aLogOff);
            for (int i = 0; i < DELTA_VH; i++) hExpA[i] = expf(hALog[i]);
            CUDA_CHECK(cudaMalloc(&dExpA, (size_t)(DELTA_VH > 0 ? DELTA_VH : 1) * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dExpA, hExpA, (size_t)(DELTA_VH > 0 ? DELTA_VH : 1) * sizeof(float), cudaMemcpyHostToDevice));
            L->aotExpALog = dExpA;
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, DELTA_QKV, HIDDEN, &L->wQkv);
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, DELTA_VS, HIDDEN, &L->wZ);
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, HIDDEN, DELTA_VS, &L->wO);
        } else {
            ctx->attnIdOf[l] = nAttn++;
            ctx->deltaIdOf[l] = -1;
            size_t qNormOff = off;
            L->qNorm = (const float *)(L->dBuf + off);    off += (size_t)ATTN_HD * 4u;
            L->kNorm = (const float *)(L->dBuf + off);    off += (size_t)ATTN_HD * 4u;
            /* AOT 0-ULP qNorm * ATTN_INV_SQRT_HD precomputation */
            float *dAotQ = NULL;
            float hAotQ[ATTN_HD];
            const float *hQN = (const float *)(hBase + qNormOff);
            for (int i = 0; i < ATTN_HD; i++) hAotQ[i] = hQN[i] * ATTN_INV_SQRT_HD;
            CUDA_CHECK(cudaMalloc(&dAotQ, (size_t)ATTN_HD * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dAotQ, hAotQ, (size_t)ATTN_HD * sizeof(float), cudaMemcpyHostToDevice));
            L->aotQNorm = dAotQ;
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, ATTN_QPACK, HIDDEN, &L->wQ);
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, ATTN_KVS, HIDDEN, &L->wK);
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, ATTN_KVS, HIDDEN, &L->wV);
            bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, HIDDEN, ATTN_OS, &L->wO);
        }
        bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, INTER, HIDDEN, &L->wGate);
        bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, INTER, HIDDEN, &L->wUp);
        bad |= cuda_parse_sb_device(hBase, L->dBuf, L->bytes, &off, HIDDEN, INTER, &L->wDown);
        if (bad) { munmap(base, sz); return -1; }
    }

    const LmwEntry *eLm = cuda_find_lmw_entry(entries, hdr.numEntries, "lm_head_exact_i8.bin");
    if (!eLm) { munmap(base, sz); return -1; }
    CUDA_CHECK(cudaMalloc(&ctx->dLmPack, (size_t)eLm->size));
    CUDA_CHECK(cudaMemcpy(ctx->dLmPack, base + eLm->offset, (size_t)eLm->size, cudaMemcpyHostToDevice));
    size_t lmOff = 8u * sizeof(uint32_t);
    ctx->dLmW = (const int8_t *)(ctx->dLmPack + lmOff);
    ctx->dLmSc = (const float *)(ctx->dLmPack + lmOff + (size_t)VOCAB * HIDDEN);
    ctx->lmTotalRows = VOCAB;

    const LmwEntry *eHo = cuda_find_lmw_entry(entries, hdr.numEntries, "holdout_prompts.bin");
    if (eHo && outPrompts && outNumPrompts) {
        *outPrompts = cuda_parse_holdout_prompts(base + eHo->offset, (size_t)eHo->size, outNumPrompts);
    }
    munmap(base, sz);
    return 0;
}

static void cuda_alloc_runtime(CudaEngineContext *ctx) {
    uint32_t maxB = (ctx->B > (uint32_t)MAX_VERIFY_B) ? ctx->B : (uint32_t)MAX_VERIFY_B;
    float hInvFreq[ROPE_HALF];
    for (int r = 0; r < ROPE_HALF; r++) {
        hInvFreq[r] = (float)(1.0 / pow(ROPE_THETA, (2.0 * r) / (double)ROPE_DIM));
    }
    CUDA_CHECK(cudaMalloc(&ctx->dInvFreq, sizeof(hInvFreq)));
    CUDA_CHECK(cudaMemcpy(ctx->dInvFreq, hInvFreq, sizeof(hInvFreq), cudaMemcpyHostToDevice));

#if HAS_DELTANET
    for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
        CUDA_CHECK(cudaMalloc(&ctx->dDeltaM[i], (size_t)DELTA_VH * DELTA_HD * DELTA_HD * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ctx->dDeltaC[i], (size_t)DELTA_QKV * DELTA_CONV * sizeof(float)));
        CUDA_CHECK(cudaMemset(ctx->dDeltaM[i], 0, (size_t)DELTA_VH * DELTA_HD * DELTA_HD * sizeof(float)));
        CUDA_CHECK(cudaMemset(ctx->dDeltaC[i], 0, (size_t)DELTA_QKV * DELTA_CONV * sizeof(float)));
    }
#endif
    for (int i = 0; i < NUM_FULL_ATTN_LAYERS; i++) {
        size_t kvBytes = (size_t)ATTN_KVH * ctx->maxCtx * ATTN_HD * sizeof(__half);
        CUDA_CHECK(cudaMalloc(&ctx->dKCache[i], kvBytes));
        CUDA_CHECK(cudaMalloc(&ctx->dVCache[i], kvBytes));
    }
    size_t maxQkv = ((size_t)DELTA_QKV > (size_t)ATTN_QPACK) ? (size_t)DELTA_QKV : (size_t)ATTN_QPACK;
    size_t maxMix = ((size_t)DELTA_VS > (size_t)ATTN_OS) ? (size_t)DELTA_VS : (size_t)ATTN_OS;
    CUDA_CHECK(cudaMalloc(&ctx->dInToks, (size_t)maxB * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ctx->dH, (size_t)maxB * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dR, (size_t)maxB * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dQkv, (size_t)maxB * maxQkv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dZ, (size_t)maxB * (DELTA_VS > 0 ? DELTA_VS : 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dA, (size_t)maxB * (DELTA_VH > 0 ? DELTA_VH : 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dB, (size_t)maxB * (DELTA_VH > 0 ? DELTA_VH : 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dKraw, (size_t)maxB * ATTN_KVS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dVraw, (size_t)maxB * ATTN_KVS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dMixed, (size_t)maxB * (DELTA_QKV > 0 ? DELTA_QKV : 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dQn, (size_t)maxB * (DELTA_KS > 0 ? DELTA_KS : 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dKn, (size_t)maxB * (DELTA_KS > 0 ? DELTA_KS : 1) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dOout, (size_t)maxB * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dGate, (size_t)maxB * INTER * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dUp, (size_t)maxB * INTER * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dDown, (size_t)maxB * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dLogits, (size_t)maxB * VOCAB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->dXnXT, (size_t)HIDDEN * maxB * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ctx->dMixXT, (size_t)maxMix * maxB * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ctx->dActXT, (size_t)INTER * maxB * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ctx->dBestTok, (size_t)maxB * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ctx->dTreeParent, (size_t)maxB * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ctx->dTreeDepth, (size_t)maxB * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ctx->dTreeAncMask, (size_t)maxB * sizeof(uint64_t)));
}

static void cuda_reset_state(CudaEngineContext *ctx) {
#if HAS_DELTANET
    for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
        CUDA_CHECK(cudaMemset(ctx->dDeltaM[i], 0, (size_t)DELTA_VH * DELTA_HD * DELTA_HD * sizeof(float)));
        CUDA_CHECK(cudaMemset(ctx->dDeltaC[i], 0, (size_t)DELTA_QKV * DELTA_CONV * sizeof(float)));
    }
#endif
}

static void cuda_forward_step(CudaEngineContext *ctx, uint32_t B, uint32_t basePos) {
    uint32_t stride = B;
    dim3 embGrid((HIDDEN + 255u) / 256u, B);
    if (ctx->embedI8) {
        cuda_embed_gather_i8<<<embGrid, 256>>>(
            (const int8_t *)(ctx->dEmbed + ctx->embedDataOff),
            (const __half *)(ctx->dEmbed + ctx->embedScaleOff),
            ctx->dInToks, ctx->dH, B, 128u);
    } else {
        cuda_embed_gather_f16<<<embGrid, 256>>>(
            (const __half *)ctx->dEmbed, ctx->dInToks, ctx->dH, B);
    }
    ctx->dispatchCount++;

    for (int l = 0; l < NUM_LAYERS; l++) {
#if ENABLE_CROSS_LAYER_COLLAPSE
        if (cuda_exp_layer_is_collapsed(l)) {
            int consumed = cuda_exp_dispatch_collapsed_pair(ctx, l, B, stride);
            if (consumed > 0) {
                l += (consumed - 1);
                continue;
            }
        }
#endif
#if ENABLE_VERTICAL_SRAM_MEGABLOCK
        {
            int consumed = cuda_exp_dispatch_vertical_megablock(ctx, l, B, stride);
            if (consumed > 0) {
                l += (consumed - 1);
                continue;
            }
        }
#endif
        const CudaLayerPack *L = &ctx->layers[l];
        cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, L->inNorm, ctx->dXnXT, HIDDEN, B, stride);
        ctx->dispatchCount++;

        int horizDone = 0;
#if ENABLE_WIDE_TREE_SUPERMATRIX
        horizDone = cuda_exp_dispatch_horizontal_supermatrix(ctx, L, B, stride);
#endif
        if (L->kind == 0) {
#if HAS_DELTANET
            int di = ctx->deltaIdOf[l];
            if (!horizDone) {
                cuda_sb512_gemm_exact<<<dim3((DELTA_QKV + 3u) / 4u, B), 128>>>(
                    L->wQkv.dSB, L->wQkv.dCB16, ctx->dXnXT, ctx->dQkv, DELTA_QKV, L->wQkv.nSB, B, stride);
                cuda_sb512_gemm_exact<<<dim3((DELTA_VS + 3u) / 4u, B), 128>>>(
                    L->wZ.dSB, L->wZ.dCB16, ctx->dXnXT, ctx->dZ, DELTA_VS, L->wZ.nSB, B, stride);
                ctx->dispatchCount += 2;
            }
            cuda_deltanet_ab_fused<<<dim3(DELTA_VH, B), 32>>>(
                L->wA, L->wB, ctx->dXnXT, ctx->dA, ctx->dB, B, stride);
            cuda_deltanet_conv1d<<<(DELTA_QKV + 255u) / 256u, 256>>>(
                ctx->dQkv, L->convW, ctx->dDeltaC[di], ctx->dMixed, B);
            cuda_deltanet_qk_l2norm<<<dim3(DELTA_KH, B), 32>>>(
                ctx->dMixed, ctx->dQn, ctx->dKn, B);
            cuda_deltanet_chunkwise_wy<<<DELTA_VH, DELTA_HD>>>(
                ctx->dQn, ctx->dKn, ctx->dMixed, ctx->dZ, ctx->dA, ctx->dB,
                L->aotExpALog, L->dtBias, L->headNorm, ctx->dDeltaM[di], ctx->dMixXT, B, stride);
            ctx->dispatchCount += 4;
#endif
        } else {
            int ai = ctx->attnIdOf[l];
            if (!horizDone) {
                cuda_sb512_gemm_exact<<<dim3((ATTN_QPACK + 3u) / 4u, B), 128>>>(
                    L->wQ.dSB, L->wQ.dCB16, ctx->dXnXT, ctx->dQkv, ATTN_QPACK, L->wQ.nSB, B, stride);
                cuda_sb512_gemm_exact<<<dim3((ATTN_KVS + 3u) / 4u, B), 128>>>(
                    L->wK.dSB, L->wK.dCB16, ctx->dXnXT, ctx->dKraw, ATTN_KVS, L->wK.nSB, B, stride);
                cuda_sb512_gemm_exact<<<dim3((ATTN_KVS + 3u) / 4u, B), 128>>>(
                    L->wV.dSB, L->wV.dCB16, ctx->dXnXT, ctx->dVraw, ATTN_KVS, L->wV.nSB, B, stride);
                ctx->dispatchCount += 3;
            }
            cuda_attn_prep_kv<<<dim3(ATTN_KVH, B), ATTN_HD>>>(
                ctx->dKraw, ctx->dVraw, L->kNorm, ctx->dInvFreq,
                ctx->dKCache[ai], ctx->dVCache[ai], basePos, ctx->maxCtx, B);
            cuda_attn_flash_decode<<<dim3(ATTN_QH, B), ATTN_HD>>>(
                ctx->dQkv, L->aotQNorm, ctx->dInvFreq,
                ctx->dKCache[ai], ctx->dVCache[ai], ctx->dMixXT, basePos, ctx->maxCtx, B, stride);
            ctx->dispatchCount += 2;
        }

        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            L->wO.dSB, L->wO.dCB16, ctx->dMixXT, ctx->dH, ctx->dR, HIDDEN, L->wO.nSB, B, stride);
        cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dR, L->postNorm, ctx->dXnXT, HIDDEN, B, stride);
        cuda_sb512_gate_up_swiglu<<<dim3((INTER + 3u) / 4u, B), 128>>>(
            L->wGate.dSB, L->wGate.dCB16, L->wUp.dSB, L->wUp.dCB16,
            ctx->dXnXT, ctx->dActXT, INTER, L->wGate.nSB, B, stride);
        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            L->wDown.dSB, L->wDown.dCB16, ctx->dActXT, ctx->dR, ctx->dH, HIDDEN, L->wDown.nSB, B, stride);
        ctx->dispatchCount += 4;
    }

    cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, ctx->dFinalNorm, ctx->dXnXT, HIDDEN, B, stride);
    cuda_exact_lmhead_i8<<<dim3((VOCAB + 3u) / 4u, B), 128>>>(
        ctx->dLmW, ctx->dLmSc, ctx->dXnXT, ctx->dLogits, VOCAB, B, stride);
    cuda_argmax_batch<<<B, 256>>>(ctx->dLogits, ctx->dBestTok, VOCAB, B);
    ctx->dispatchCount += 3;
}

static double cuda_eval_logits_nll(const float *hLogits, uint32_t targetTok) {
    float maxV = -1e30f;
    for (uint32_t i = 0; i < VOCAB; i++) {
        if (hLogits[i] > maxV) maxV = hLogits[i];
    }
    double sumExp = 0.0;
    for (uint32_t i = 0; i < VOCAB; i++) {
        sumExp += exp((double)(hLogits[i] - maxV));
    }
    return log(sumExp) - (double)(hLogits[targetTok] - maxV);
}

int main(int argc, char **argv) {
    CudaEngineContext ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.maxCtx = 2048u;
    ctx.B = 1u;
    int genTokens = 128;
    int profSteps = 10;
    const char *outJsonPath = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) ctx.weightsPath = argv[++i];
        else if (strcmp(argv[i], "--b") == 0 && i + 1 < argc) ctx.B = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) genTokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) profSteps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) ctx.maxCtx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--profile") == 0) ctx.doProfile = 1;
        else if (strcmp(argv[i], "--holdout") == 0) ctx.doHoldout = 1;
        else if (strcmp(argv[i], "--ppl") == 0) ctx.doPpl = 1;
        else if (strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) outJsonPath = argv[++i];
    }

    int devCount = 0;
    cudaError_t err = cudaGetDeviceCount(&devCount);
    if (err != cudaSuccess || devCount == 0) {
        fprintf(stderr, "llm-inner CUDA engine (%s): no CUDA GPU available (%s)\n",
                MODEL_NAME, cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    size_t freeBefore = 0, totalMem = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBefore, &totalMem));
    printf("llm-inner CUDA engine: model=%s layers=%d hidden=%d inter=%d vocab=%d\n",
           MODEL_NAME, NUM_LAYERS, HIDDEN, INTER, VOCAB);
    printf("  GPU: %s (SM %d.%d, %.2f GiB total VRAM)\n",
           prop.name, prop.major, prop.minor, (double)totalMem / (1024.0 * 1024.0 * 1024.0));
    printf("  Experiments: collapse=%d megablock=%d wide_tree=%d max_verify_b=%d\n",
           ENABLE_CROSS_LAYER_COLLAPSE, ENABLE_VERTICAL_SRAM_MEGABLOCK,
           ENABLE_WIDE_TREE_SUPERMATRIX, MAX_VERIFY_B);

    if (!ctx.weightsPath) {
        printf("  (Pass --weights <model.weights> --profile --holdout --ppl to run full GPU eval)\n");
        return 0;
    }

    CudaHoldoutPrompt *prompts = NULL;
    uint32_t numPrompts = 0;
    double tLoad0 = cuda_now_ms();
    if (cuda_load_lmw_bundle(&ctx, ctx.weightsPath, &prompts, &numPrompts) != 0) {
        return 1;
    }
    cuda_alloc_runtime(&ctx);
    size_t freeAfter = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeAfter, &totalMem));
    double vramUsedGb = (double)(freeBefore - freeAfter) / (1024.0 * 1024.0 * 1024.0);
    printf("  Loaded LMW1 bundle in %.1f ms | VRAM used: %.2f GiB | Prompts: %u\n",
           cuda_now_ms() - tLoad0, vramUsedGb, numPrompts);

    double stepMs = 0.0;
    uint64_t dispatchesPerStep = 0;
    if (ctx.doProfile) {
        uint32_t dummyToks[64] = {1};
        CUDA_CHECK(cudaMemcpy(ctx.dInToks, dummyToks, ctx.B * sizeof(uint32_t), cudaMemcpyHostToDevice));
        cuda_reset_state(&ctx);
        cuda_forward_step(&ctx, ctx.B, 0u);
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t evStart, evStop;
        CUDA_CHECK(cudaEventCreate(&evStart));
        CUDA_CHECK(cudaEventCreate(&evStop));
        uint64_t d0 = ctx.dispatchCount;
        CUDA_CHECK(cudaEventRecord(evStart));
        for (int s = 0; s < profSteps; s++) {
            cuda_forward_step(&ctx, ctx.B, (uint32_t)(s * ctx.B));
        }
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        float totalMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&totalMs, evStart, evStop));
        stepMs = (double)totalMs / (double)profSteps;
        dispatchesPerStep = (ctx.dispatchCount - d0) / (uint64_t)profSteps;
        printf("  Profile (B=%u): %.3f ms/step | %.2f tok/s | %llu dispatches/step\n",
               ctx.B, stepMs, (1000.0 * ctx.B) / stepMs, (unsigned long long)dispatchesPerStep);
        cudaEventDestroy(evStart);
        cudaEventDestroy(evStop);
    }

    double pplVal = 0.0;
    if (ctx.doPpl && prompts && numPrompts > 0) {
        float *hLogits = (float *)malloc((size_t)VOCAB * sizeof(float));
        double totalNll = 0.0;
        uint32_t totalToks = 0;
        for (uint32_t p = 0; p < numPrompts; p++) {
            cuda_reset_state(&ctx);
            for (uint32_t t = 0; t + 1u < prompts[p].len; t++) {
                CUDA_CHECK(cudaMemcpy(ctx.dInToks, &prompts[p].ids[t], sizeof(uint32_t), cudaMemcpyHostToDevice));
                cuda_forward_step(&ctx, 1u, t);
                CUDA_CHECK(cudaMemcpy(hLogits, ctx.dLogits, (size_t)VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
                totalNll += cuda_eval_logits_nll(hLogits, prompts[p].ids[t + 1u]);
                totalToks++;
            }
        }
        free(hLogits);
        pplVal = totalToks > 0 ? exp(totalNll / (double)totalToks) : 0.0;
        printf("  Holdout PPL (%u tokens): %.4f\n", totalToks, pplVal);
    }

    FILE *jf = outJsonPath ? fopen(outJsonPath, "w") : NULL;
    if (jf) {
        fprintf(jf, "{\n  \"gpu\": \"%s\",\n  \"vram_gb\": %.3f,\n  \"b\": %u,\n  \"ms_per_step\": %.4f,\n",
                prop.name, vramUsedGb, ctx.B, stepMs);
        fprintf(jf, "  \"dispatches_per_step\": %llu,\n  \"ppl\": %.6f,\n  \"holdout\": [\n",
                (unsigned long long)dispatchesPerStep, pplVal);
    }

    if (ctx.doHoldout && prompts && numPrompts > 0) {
        uint32_t *genBuf = (uint32_t *)malloc((size_t)genTokens * sizeof(uint32_t));
        for (uint32_t p = 0; p < numPrompts; p++) {
            cuda_reset_state(&ctx);
            double tPref0 = cuda_now_ms();
            uint32_t nextTok = 0u;
            for (uint32_t t = 0; t < prompts[p].len; t++) {
                CUDA_CHECK(cudaMemcpy(ctx.dInToks, &prompts[p].ids[t], sizeof(uint32_t), cudaMemcpyHostToDevice));
                cuda_forward_step(&ctx, 1u, t);
            }
            CUDA_CHECK(cudaMemcpy(&nextTok, ctx.dBestTok, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            double prefillMs = cuda_now_ms() - tPref0;

            double tDec0 = cuda_now_ms();
            int produced = 0;
            uint32_t pos = prompts[p].len;
            for (int g = 0; g < genTokens; g++) {
                genBuf[produced++] = nextTok;
                if (g + 1 == genTokens) break;
                CUDA_CHECK(cudaMemcpy(ctx.dInToks, &nextTok, sizeof(uint32_t), cudaMemcpyHostToDevice));
                cuda_forward_step(&ctx, 1u, pos++);
                CUDA_CHECK(cudaMemcpy(&nextTok, ctx.dBestTok, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            }
            double decodeMs = cuda_now_ms() - tDec0;
            uint32_t hash = cuda_fnv1a_tokens(genBuf, produced);
            double tps = decodeMs > 0.0 ? (1000.0 * produced) / decodeMs : 0.0;
            printf("  Holdout %-16s | prefill=%.1fms | gen=%d | %.2f tok/s | hash=0x%08x\n",
                   prompts[p].name, prefillMs, produced, tps, hash);
            if (jf) {
                fprintf(jf, "    {\"name\": \"%s\", \"prefill_ms\": %.2f, \"gen\": %d, \"tok_s\": %.2f, \"hash\": \"0x%08x\"}%s\n",
                        prompts[p].name, prefillMs, produced, tps, hash, (p + 1u < numPrompts) ? "," : "");
            }
        }
        free(genBuf);
    }

    if (jf) {
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
    }
    return 0;
}
