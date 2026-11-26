#include "aot_constants.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int aot_constants_build(EngineContext *ctx) {
    id<MTLDevice> dev = ctx->dev;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    ctx->aotZeroUlpBytes = 0u;

    /* Exact 1/sqrt(ATTN_HD): for ATTN_HD=256 this is 0.0625f = 2^-4 (0-ULP mantissa-preserving). */
    const float attnScale = (float)(1.0 / sqrt((double)ATTN_HD));
    float *tmpQ = (float *)malloc((size_t)ATTN_HD * sizeof(float));
    if (!tmpQ) return -1;

    for (int l = 0; l < NUM_LAYERS; l++) {
        const LayerPack *L = &ctx->layers[l];
        if (L->kind == 1) {
            int ai = ctx->attnIdOf[l];
            const float *src = (const float *)((const uint8_t *)[L->buf contents] + L->qNormOff);
            for (uint32_t d = 0; d < ATTN_HD; d++) tmpQ[d] = src[d] * attnScale;
            size_t bytes = (size_t)ATTN_HD * sizeof(float);
            ctx->bufAotQNorm[ai] = [dev newBufferWithBytes:tmpQ length:bytes options:opts];
            if (!ctx->bufAotQNorm[ai]) {
                free(tmpQ);
                return -1;
            }
            ctx->aotZeroUlpBytes += bytes;
        }
#if HAS_DELTANET
        else {
            int di = ctx->deltaIdOf[l];
            float expALog[DELTA_VH > 0 ? DELTA_VH : 1];
            const float *src = (const float *)((const uint8_t *)[L->buf contents] + L->aLogOff);
            for (uint32_t hd = 0; hd < DELTA_VH; hd++) expALog[hd] = expf(src[hd]);
            size_t bytes = (size_t)DELTA_VH * sizeof(float);
            ctx->bufAotExpALog[di] = [dev newBufferWithBytes:expALog length:bytes options:opts];
            if (!ctx->bufAotExpALog[di]) {
                free(tmpQ);
                return -1;
            }
            ctx->aotZeroUlpBytes += bytes;
        }
#endif
    }

#if HAS_MTP
    if (ctx->mtp.buf) {
        const float *src = (const float *)((const uint8_t *)[ctx->mtp.buf contents] + ctx->mtp.qNormOff);
        for (uint32_t d = 0; d < ATTN_HD; d++) tmpQ[d] = src[d] * attnScale;
        size_t bytes = (size_t)ATTN_HD * sizeof(float);
        ctx->bufAotMtpQNorm = [dev newBufferWithBytes:tmpQ length:bytes options:opts];
        if (!ctx->bufAotMtpQNorm) {
            free(tmpQ);
            return -1;
        }
        ctx->aotZeroUlpBytes += bytes;
    }
#endif

    free(tmpQ);
    return 0;
}
