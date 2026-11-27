/*
 * CUDA backend for the portable engine core. Implements the same BackendOps
 * contract as the Metal backend. MTP/tree/prefix-cache/sampling are reported
 * as unsupported instead of silently degrading.
 */
#include "engine.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const LmwEntry *cuda_be_find(const LmwEntry *entries, uint32_t count, const char *name) {
    for (uint32_t i = 0; i < count; i++) {
        if (strcmp(entries[i].name, name) == 0) return &entries[i];
    }
    return NULL;
}

static int cuda_be_parse_sb(const uint8_t *hostBase, const uint8_t *devBase, size_t len,
                            size_t off, uint32_t rows, uint32_t cols, CudaQMatSB *out) {
    if (off > len || len - off < SB_PAYLOAD_OFF) return -1;
    uint32_t hdr[4];
    memcpy(hdr, hostBase + off, sizeof(hdr));
    if (hdr[3] != SB_MAGIC || hdr[0] != rows || hdr[1] != cols || hdr[2] != cols / SB_WEIGHTS) {
        return -1;
    }
    size_t payload = (size_t)rows * hdr[2] * SB_BYTES;
    if (len - off - SB_PAYLOAD_OFF < payload) return -1;
    out->rows = hdr[0];
    out->cols = hdr[1];
    out->nSB = hdr[2];
    out->dCB16 = (const __half *)(devBase + off + SB_HEADER_BYTES);
    out->dSB = (const uint4 *)(devBase + off + SB_PAYLOAD_OFF);
    return 0;
}

static int cuda_be_load_layer(CudaEngineContext *ctx, const uint8_t *base, size_t len,
                              const LayerLayout *LL, int l) {
    CudaLayerPack *L = &ctx->layers[l];
    uint32_t hdr[4];
    if (len < sizeof(hdr)) return -1;
    memcpy(hdr, base, sizeof(hdr));
    if (hdr[2] != LAYER_FILE_MARKER || LL->magic != LAYER_LAYOUT_MAGIC || LL->bytes != len ||
        hdr[0] != LL->kind || hdr[1] != LL->layerIdx) {
        fprintf(stderr, "ERROR: layer_%02d layout mismatch\n", l);
        return -1;
    }
    L->kind = hdr[0];
    L->layerIdx = hdr[1];
    L->bytes = len;
    L->inNorm = (const float *)(L->dBuf + LL->inNormOff);
    L->postNorm = (const float *)(L->dBuf + LL->postNormOff);
    L->convW = (const float *)(L->dBuf + LL->convWOff);
    L->aLog = (const float *)(L->dBuf + LL->aLogOff);
    L->dtBias = (const float *)(L->dBuf + LL->dtBiasOff);
    L->headNorm = (const float *)(L->dBuf + LL->headNormOff);
    L->wA = (const float *)(L->dBuf + LL->wAOff);
    L->wB = (const float *)(L->dBuf + LL->wBOff);
    L->qNorm = (const float *)(L->dBuf + LL->qNormOff);
    L->kNorm = (const float *)(L->dBuf + LL->kNormOff);
    return 0;
}

static int cuda_be_load_bundle(EngineState *st, CudaEngineContext *ctx) {
    const char *path = st->cfg.weightsDir;
    char bundle[1024];
    struct stat sb;
#if MODEL_WEIGHT_CODEC != MODEL_CODEC_SB512_Q4
    fprintf(stderr, "ERROR: CUDA backend does not support weight codec id=%d\n",
            (int)MODEL_WEIGHT_CODEC);
    return -1;
#endif
#if MODEL_LMHEAD_CODEC != MODEL_CODEC_EXACT_I8
    fprintf(stderr, "ERROR: CUDA backend does not support lm_head codec id=%d\n",
            (int)MODEL_LMHEAD_CODEC);
    return -1;
#endif
    if (stat(path, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        snprintf(bundle, sizeof(bundle), "%s/model.weights", path);
        path = bundle;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open CUDA weights %s\n", path);
        return -1;
    }
    if (fstat(fd, &sb) != 0) {
        close(fd);
        return -1;
    }
    size_t sz = (size_t)sb.st_size;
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
    const LmwEntry *eEmb = cuda_be_find(entries, hdr.numEntries, "embed_i8.bin");
    if (eEmb) {
        CudaEmbedI8Header eh;
        memcpy(&eh, base + eEmb->offset, sizeof(eh));
        ctx->embedI8 = 1;
        ctx->embedDataOff = eh.dataOff;
        ctx->embedScaleOff = eh.scaleOff;
    } else {
        eEmb = cuda_be_find(entries, hdr.numEntries, "embed_fp16.bin");
        ctx->embedI8 = 0;
    }
    if (!eEmb) {
        munmap(base, sz);
        return -1;
    }
    CUDA_CHECK(cudaMalloc(&ctx->dEmbed, (size_t)eEmb->size));
    CUDA_CHECK(cudaMemcpy(ctx->dEmbed, base + eEmb->offset, (size_t)eEmb->size,
                          cudaMemcpyHostToDevice));
    const LmwEntry *eFn = cuda_be_find(entries, hdr.numEntries, "final_norm.f32");
    if (!eFn) {
        munmap(base, sz);
        return -1;
    }
    CUDA_CHECK(cudaMalloc(&ctx->dFinalNorm, (size_t)eFn->size));
    CUDA_CHECK(cudaMemcpy(ctx->dFinalNorm, base + eFn->offset, (size_t)eFn->size,
                          cudaMemcpyHostToDevice));
    int nDelta = 0, nAttn = 0;
    for (int l = 0; l < NUM_LAYERS; l++) {
        char name[64];
        snprintf(name, sizeof(name), "layer_%02d.bin", l);
        const LmwEntry *eL = cuda_be_find(entries, hdr.numEntries, name);
        if (!eL) {
            munmap(base, sz);
            return -1;
        }
        CudaLayerPack *L = &ctx->layers[l];
        CUDA_CHECK(cudaMalloc(&L->dBuf, (size_t)eL->size));
        CUDA_CHECK(cudaMemcpy(L->dBuf, base + eL->offset, (size_t)eL->size,
                              cudaMemcpyHostToDevice));
        const uint8_t *hBase = base + eL->offset;
        const LayerLayout *LL = &MODEL_LAYER_LAYOUTS[l];
        if (cuda_be_load_layer(ctx, hBase, (size_t)eL->size, LL, l) != 0) {
            munmap(base, sz);
            return -1;
        }
        int bad = 0;
        if (L->kind == 0) {
            ctx->deltaIdOf[l] = nDelta++;
            ctx->attnIdOf[l] = -1;
            float *dExpA = NULL;
            float hExpA[DELTA_VH > 0 ? DELTA_VH : 1];
            const float *hALog = (const float *)(hBase + LL->aLogOff);
            for (int i = 0; i < DELTA_VH; i++) hExpA[i] = expf(hALog[i]);
            CUDA_CHECK(cudaMalloc(&dExpA, (size_t)(DELTA_VH > 0 ? DELTA_VH : 1) * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dExpA, hExpA,
                                  (size_t)(DELTA_VH > 0 ? DELTA_VH : 1) * sizeof(float),
                                  cudaMemcpyHostToDevice));
            L->aotExpALog = dExpA;
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wQkv.offset, LL->wQkv.rows,
                                    LL->wQkv.cols, &L->wQkv);
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wZ.offset, LL->wZ.rows,
                                    LL->wZ.cols, &L->wZ);
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wO.offset, LL->wO.rows,
                                    LL->wO.cols, &L->wO);
        } else {
            ctx->attnIdOf[l] = nAttn++;
            ctx->deltaIdOf[l] = -1;
            float *dAotQ = NULL;
            float hAotQ[ATTN_HD];
            const float *hQN = (const float *)(hBase + LL->qNormOff);
            for (int i = 0; i < ATTN_HD; i++) hAotQ[i] = hQN[i] * ATTN_INV_SQRT_HD;
            CUDA_CHECK(cudaMalloc(&dAotQ, (size_t)ATTN_HD * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dAotQ, hAotQ, (size_t)ATTN_HD * sizeof(float),
                                  cudaMemcpyHostToDevice));
            L->aotQNorm = dAotQ;
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wQ.offset, LL->wQ.rows,
                                    LL->wQ.cols, &L->wQ);
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wK.offset, LL->wK.rows,
                                    LL->wK.cols, &L->wK);
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wV.offset, LL->wV.rows,
                                    LL->wV.cols, &L->wV);
            bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wO.offset, LL->wO.rows,
                                    LL->wO.cols, &L->wO);
        }
        bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wGate.offset, LL->wGate.rows,
                                LL->wGate.cols, &L->wGate);
        bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wUp.offset, LL->wUp.rows,
                                LL->wUp.cols, &L->wUp);
        bad |= cuda_be_parse_sb(hBase, L->dBuf, L->bytes, LL->wDown.offset, LL->wDown.rows,
                                LL->wDown.cols, &L->wDown);
        if (bad) {
            munmap(base, sz);
            return -1;
        }
    }
    const LmwEntry *eLm = cuda_be_find(entries, hdr.numEntries, "lm_head_exact_i8.bin");
    if (!eLm) {
        munmap(base, sz);
        return -1;
    }
    CUDA_CHECK(cudaMalloc(&ctx->dLmPack, (size_t)eLm->size));
    CUDA_CHECK(cudaMemcpy(ctx->dLmPack, base + eLm->offset, (size_t)eLm->size,
                          cudaMemcpyHostToDevice));
    size_t lmOff = 8u * sizeof(uint32_t);
    ctx->dLmW = (const int8_t *)(ctx->dLmPack + lmOff);
    ctx->dLmSc = (const float *)(ctx->dLmPack + lmOff + (size_t)VOCAB * HIDDEN);
    ctx->lmTotalRows = VOCAB;
    munmap(base, sz);
    return 0;
}

static void cuda_be_forward_step(CudaEngineContext *ctx, uint32_t B, uint32_t basePos) {
    uint32_t stride = B;
    dim3 embGrid((HIDDEN + 255u) / 256u, B);
    if (ctx->embedI8) {
        cuda_embed_gather_i8<<<embGrid, 256>>>(
            (const int8_t *)(ctx->dEmbed + ctx->embedDataOff),
            (const __half *)(ctx->dEmbed + ctx->embedScaleOff), ctx->dInToks, ctx->dH, B, 128u);
    } else {
        cuda_embed_gather_f16<<<embGrid, 256>>>((const __half *)ctx->dEmbed, ctx->dInToks,
                                                ctx->dH, B);
    }
    for (int l = 0; l < NUM_LAYERS; l++) {
        const CudaLayerPack *L = &ctx->layers[l];
        cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, L->inNorm, ctx->dXnXT, HIDDEN, B, stride);
        int horizDone = 0;
        if (L->kind == 0) {
#if HAS_DELTANET
            int di = ctx->deltaIdOf[l];
            if (!horizDone) {
                cuda_sb512_gemm_exact<<<dim3((DELTA_QKV + 3u) / 4u, B), 128>>>(
                    L->wQkv.dSB, L->wQkv.dCB16, ctx->dXnXT, ctx->dQkv, DELTA_QKV, L->wQkv.nSB,
                    B, stride);
                cuda_sb512_gemm_exact<<<dim3((DELTA_VS + 3u) / 4u, B), 128>>>(
                    L->wZ.dSB, L->wZ.dCB16, ctx->dXnXT, ctx->dZ, DELTA_VS, L->wZ.nSB, B,
                    stride);
            }
            cuda_deltanet_ab_fused<<<dim3(DELTA_VH, B), 32>>>(L->wA, L->wB, ctx->dXnXT, ctx->dA,
                                                             ctx->dB, B, stride);
            cuda_deltanet_conv1d<<<(DELTA_QKV + 255u) / 256u, 256>>>(
                ctx->dQkv, L->convW, ctx->dDeltaC[di], ctx->dMixed, B);
            cuda_deltanet_qk_l2norm<<<dim3(DELTA_KH, B), 32>>>(ctx->dMixed, ctx->dQn, ctx->dKn,
                                                              B);
            cuda_deltanet_chunkwise_wy<<<DELTA_VH, DELTA_HD>>>(
                ctx->dQn, ctx->dKn, ctx->dMixed, ctx->dZ, ctx->dA, ctx->dB, L->aotExpALog,
                L->dtBias, L->headNorm, ctx->dDeltaM[di], ctx->dMixXT, B, stride);
#endif
        } else {
            int ai = ctx->attnIdOf[l];
            if (!horizDone) {
                cuda_sb512_gemm_exact<<<dim3((ATTN_QPACK + 3u) / 4u, B), 128>>>(
                    L->wQ.dSB, L->wQ.dCB16, ctx->dXnXT, ctx->dQkv, ATTN_QPACK, L->wQ.nSB, B,
                    stride);
                cuda_sb512_gemm_exact<<<dim3((ATTN_KVS + 3u) / 4u, B), 128>>>(
                    L->wK.dSB, L->wK.dCB16, ctx->dXnXT, ctx->dKraw, ATTN_KVS, L->wK.nSB, B,
                    stride);
                cuda_sb512_gemm_exact<<<dim3((ATTN_KVS + 3u) / 4u, B), 128>>>(
                    L->wV.dSB, L->wV.dCB16, ctx->dXnXT, ctx->dVraw, ATTN_KVS, L->wV.nSB, B,
                    stride);
            }
            cuda_attn_prep_kv<<<dim3(ATTN_KVH, B), ATTN_HD>>>(
                ctx->dKraw, ctx->dVraw, L->kNorm, ctx->dInvFreq, ctx->dKCache[ai],
                ctx->dVCache[ai], basePos, ctx->maxCtx, B);
            cuda_attn_flash_decode<<<dim3(ATTN_QH, B), ATTN_HD>>>(
                ctx->dQkv, L->aotQNorm, ctx->dInvFreq, ctx->dKCache[ai], ctx->dVCache[ai],
                ctx->dMixXT, basePos, ctx->maxCtx, B, stride);
        }
        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            L->wO.dSB, L->wO.dCB16, ctx->dMixXT, ctx->dH, ctx->dR, HIDDEN, L->wO.nSB, B,
            stride);
        cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dR, L->postNorm, ctx->dXnXT, HIDDEN, B, stride);
        cuda_sb512_gate_up_swiglu<<<dim3((INTER + 3u) / 4u, B), 128>>>(
            L->wGate.dSB, L->wGate.dCB16, L->wUp.dSB, L->wUp.dCB16, ctx->dXnXT, ctx->dActXT,
            INTER, L->wGate.nSB, B, stride);
        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            L->wDown.dSB, L->wDown.dCB16, ctx->dActXT, ctx->dR, ctx->dH, HIDDEN, L->wDown.nSB,
            B, stride);
    }
    cuda_rmsnorm_to_xt<<<B, 256>>>(ctx->dH, ctx->dFinalNorm, ctx->dXnXT, HIDDEN, B, stride);
    cuda_exact_lmhead_i8<<<dim3((VOCAB + 3u) / 4u, B), 128>>>(
        ctx->dLmW, ctx->dLmSc, ctx->dXnXT, ctx->dLogits, VOCAB, B, stride);
    cuda_argmax_batch<<<B, 256>>>(ctx->dLogits, ctx->dBestTok, VOCAB, B);
}

static int cuda_be_init(EngineState *st, const EngineConfig *cfg) {
    CudaEngineContext *ctx = (CudaEngineContext *)calloc(1, sizeof(CudaEngineContext));
    if (!ctx) return -1;
    st->backend = ctx;
    ctx->maxCtx = cfg->maxCtx;
    ctx->B = 1u;
    int devCount = 0;
    cudaError_t err = cudaGetDeviceCount(&devCount);
    if (err != cudaSuccess || devCount == 0) {
        fprintf(stderr, "ERROR: CUDA backend: no CUDA GPU available (%s)\n",
                cudaGetErrorString(err));
        return -1;
    }
    ctx->weightsPath = cfg->weightsDir;
    return 0;
}

static int cuda_be_load_weights(EngineState *st) {
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    if (cuda_be_load_bundle(st, ctx) != 0) return -1;
    st->usingBundle = 1;
    return 0;
}

static int cuda_be_alloc(EngineState *st) {
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    uint32_t maxB = (st->cfg.prefillB > (uint32_t)MAX_B) ? st->cfg.prefillB : (uint32_t)MAX_B;
    float hInvFreq[ROPE_HALF];
    for (int r = 0; r < ROPE_HALF; r++) {
        hInvFreq[r] = (float)(1.0 / pow(ROPE_THETA, (2.0 * r) / (double)ROPE_DIM));
    }
    CUDA_CHECK(cudaMalloc(&ctx->dInvFreq, sizeof(hInvFreq)));
    CUDA_CHECK(cudaMemcpy(ctx->dInvFreq, hInvFreq, sizeof(hInvFreq), cudaMemcpyHostToDevice));
    for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
        CUDA_CHECK(cudaMalloc(&ctx->dDeltaM[i], (size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4u));
        CUDA_CHECK(cudaMalloc(&ctx->dDeltaC[i], (size_t)DELTA_QKV * DELTA_CONV * 4u));
        CUDA_CHECK(cudaMemset(ctx->dDeltaM[i], 0, (size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4u));
        CUDA_CHECK(cudaMemset(ctx->dDeltaC[i], 0, (size_t)DELTA_QKV * DELTA_CONV * 4u));
    }
    for (int i = 0; i < NUM_FULL_ATTN_LAYERS; i++) {
        size_t kvBytes = (size_t)ATTN_KVH * ctx->maxCtx * ATTN_HD * sizeof(__half);
        CUDA_CHECK(cudaMalloc(&ctx->dKCache[i], kvBytes));
        CUDA_CHECK(cudaMalloc(&ctx->dVCache[i], kvBytes));
    }
    size_t maxQkv = ((size_t)DELTA_QKV > (size_t)ATTN_QPACK) ? (size_t)DELTA_QKV
                                                             : (size_t)ATTN_QPACK;
    size_t maxMix = ((size_t)DELTA_VS > (size_t)ATTN_OS) ? (size_t)DELTA_VS : (size_t)ATTN_OS;
    CUDA_CHECK(cudaMalloc(&ctx->dInToks, (size_t)maxB * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dH, (size_t)maxB * HIDDEN * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dR, (size_t)maxB * HIDDEN * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dQkv, (size_t)maxB * maxQkv * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dZ, (size_t)maxB * (DELTA_VS > 0 ? DELTA_VS : 1) * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dA, (size_t)maxB * (DELTA_VH > 0 ? DELTA_VH : 1) * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dB, (size_t)maxB * (DELTA_VH > 0 ? DELTA_VH : 1) * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dKraw, (size_t)maxB * ATTN_KVS * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dVraw, (size_t)maxB * ATTN_KVS * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dMixed, (size_t)maxB * (DELTA_QKV > 0 ? DELTA_QKV : 1) * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dQn, (size_t)maxB * (DELTA_KS > 0 ? DELTA_KS : 1) * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dKn, (size_t)maxB * (DELTA_KS > 0 ? DELTA_KS : 1) * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dOout, (size_t)maxB * HIDDEN * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dGate, (size_t)maxB * INTER * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dUp, (size_t)maxB * INTER * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dDown, (size_t)maxB * HIDDEN * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dLogits, (size_t)maxB * VOCAB * 4u));
    CUDA_CHECK(cudaMalloc(&ctx->dXnXT, (size_t)maxB * HIDDEN * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ctx->dMixXT, (size_t)maxB * maxMix * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ctx->dActXT, (size_t)maxB * INTER * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&ctx->dBestTok, (size_t)maxB * 4u));
    return 0;
}

static int cuda_be_prefill(EngineState *st, const PrefillRequest *req, PrefillResult *out) {
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    memset(out, 0, sizeof(*out));
    out->activeSlot = 0;
    out->activeMSlot = 0;
    uint32_t pos = req->startPos;
    while (pos < req->endPos) {
        uint32_t B = req->endPos - pos;
        if (B > st->cfg.prefillB) B = st->cfg.prefillB;
        CUDA_CHECK(cudaMemcpy(ctx->dInToks, req->tokens + pos, (size_t)B * 4u,
                              cudaMemcpyHostToDevice));
        cuda_be_forward_step(ctx, B, pos);
        pos += B;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    uint32_t pred = 0u;
    CUDA_CHECK(cudaMemcpy(&pred, ctx->dBestTok, 4u, cudaMemcpyDeviceToHost));
    out->hasPred = req->doLmHeadAtEnd ? 1 : 0;
    out->predTok = pred;
    out->logitsValid = 0;
    return 0;
}

static int cuda_be_forward(EngineState *st, const TreeRequest *req, TreeResult *out) {
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    memset(out, 0, sizeof(*out));
    if (req->source != TREE_SOURCE_MANUAL || !req->inBatch || !req->parent) {
        fprintf(stderr, "ERROR: CUDA backend does not support MTP/tree verify yet\n");
        return -1;
    }
    if (req->B == 0u || req->B > MAX_B) return -1;
    for (uint32_t b = 1u; b < req->B; b++) {
        if (req->parent[b] != (int32_t)(b - 1u)) {
            fprintf(stderr, "ERROR: CUDA backend only supports linear verify chains "
                            "(node %u has parent %d)\n",
                    b, req->parent[b]);
            return -1;
        }
    }
    CUDA_CHECK(cudaMemcpy(ctx->dInToks, req->inBatch, (size_t)req->B * 4u,
                          cudaMemcpyHostToDevice));
    cuda_be_forward_step(ctx, req->B, req->curPos);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out->outT, ctx->dBestTok, (size_t)req->B * 4u,
                          cudaMemcpyDeviceToHost));
    out->B = req->B;
    for (uint32_t b = 0; b < req->B; b++) {
        out->inBatch[b] = req->inBatch[b];
        out->parent[b] = req->parent[b];
        out->depth[b] = req->depth ? req->depth[b] : b;
        out->ancMask[b] = req->ancMask ? req->ancMask[b] : ((1u << (b + 1u)) - 1u);
    }
    out->logitsValid = 0;
    return 0;
}

static int cuda_be_mtp_draft(EngineState *st, const MtpDraftRequest *req, MtpDraftResult *out) {
    (void)st;
    (void)req;
    (void)out;
    fprintf(stderr, "ERROR: CUDA backend does not support MTP draft yet\n");
    return -1;
}

static int cuda_be_commit(EngineState *st, const CommitRequest *req) {
    (void)st;
    (void)req;
    return 0;
}

static int cuda_be_warmup(EngineState *st, const MtpWarmupRequest *req) {
    (void)st;
    (void)req;
    return 0;
}

static int cuda_be_catchup(EngineState *st, const MtpCatchupRequest *req) {
    (void)st;
    (void)req;
    return 0;
}

static int cuda_be_reset(EngineState *st) {
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
        CUDA_CHECK(cudaMemset(ctx->dDeltaM[i], 0, (size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4u));
        CUDA_CHECK(cudaMemset(ctx->dDeltaC[i], 0, (size_t)DELTA_QKV * DELTA_CONV * 4u));
    }
    return 0;
}

static int cuda_be_profile(EngineState *st) {
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    uint32_t B = 1u;
    uint32_t dummyToks[MAX_B] = { 1u };
    CUDA_CHECK(cudaMemcpy(ctx->dInToks, dummyToks, B * 4u, cudaMemcpyHostToDevice));
    cuda_be_reset(st);
    cuda_be_forward_step(ctx, B, 0u);
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int s = 0; s < 10; s++) cuda_be_forward_step(ctx, B, (uint32_t)(s * B));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("  CUDA profile (B=%u): %.3f ms/step | %.2f tok/s\n", B, ms / 10.0,
           (1000.0 * B) / (ms / 10.0));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}

static void cuda_be_shutdown(EngineState *st) {
    if (!st || !st->backend) return;
    CudaEngineContext *ctx = (CudaEngineContext *)st->backend;
    cudaDeviceSynchronize();
    free(ctx);
    st->backend = NULL;
}

const BackendOps *llm_backend_ops(void) {
    static const BackendOps ops = {
        .init = cuda_be_init,
        .load_weights = cuda_be_load_weights,
        .alloc = cuda_be_alloc,
        .tokenize = NULL,
        .prefill = cuda_be_prefill,
        .forward_tree = cuda_be_forward,
        .mtp_draft = cuda_be_mtp_draft,
        .commit_delta = cuda_be_commit,
        .warmup_mtp = cuda_be_warmup,
        .mtp_catchup = cuda_be_catchup,
        .save_prefix = NULL,
        .restore_prefix = NULL,
        .release_prefix = NULL,
        .prefix_bytes = NULL,
        .reset_state = cuda_be_reset,
        .profile = cuda_be_profile,
        .serve_stdio = NULL,
        .draft_prefill = NULL,
        .draft_propose = NULL,
        .draft_feed = NULL,
        .draft_commit = NULL,
        .trace_reset = NULL,
        .shutdown = cuda_be_shutdown,
        .supports_mtp = 0,
        .supports_draft = 0,
        .supports_prefix_cache = 0,
        .supports_sampling = 0,
        .supports_serve = 0,
        .supports_tokenizer = 0,
    };
    return &ops;
}
