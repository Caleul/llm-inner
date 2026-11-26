/* Model-agnostic Exact INT8 lm_head repacker driven by generated model_config.h. */
#ifndef REPACK_AMALGAMATED
#include "../model_config.h"
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

static double repack_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

#include <errno.h>

#define C_COARSE 64u
#define MIPS_SRC_HDR_WORDS 5u

static int lm_read(FILE *f, void *dst, size_t elem, size_t n, const char *path, const char *what) {
    if (fread(dst, elem, n, f) != n) {
        fprintf(stderr, "ERROR: short read on %s (%s)\n", path, what);
        return -1;
    }
    return 0;
}

static int lm_write(FILE *f, const void *src, size_t elem, size_t n, const char *path) {
    if (fwrite(src, elem, n, f) != n) {
        fprintf(stderr, "ERROR: write failed on %s: %s\n", path, strerror(errno));
        return -1;
    }
    return 0;
}

/* Input layout: {hdr[5], totalPacked, coarseOff[C_COARSE+1], fineOff[C_FINE+1], coarse fp16
 * centroids, fine fp16 centroids, tokIds[totalPacked], fp16 rows[totalPacked][HIDDEN]}. */
static uint64_t lm_expected_input_size(uint32_t totalPacked) {
    return (uint64_t)(MIPS_SRC_HDR_WORDS + 1u + C_COARSE + 1u + C_FINE + 1u) * 4u +
           (uint64_t)(C_COARSE + C_FINE) * HIDDEN * 2u +
           (uint64_t)totalPacked * 4u + (uint64_t)totalPacked * HIDDEN * 2u;
}

static int lm_validate_index(const uint32_t *fineRowOff, const uint32_t *tokIds, uint32_t totalPacked, const char *path) {
    if (fineRowOff[0] != 0u || fineRowOff[C_FINE] != totalPacked) {
        fprintf(stderr, "ERROR: %s fine offsets span [%u, %u], expected [0, %u]\n", path, fineRowOff[0], fineRowOff[C_FINE], totalPacked);
        return -1;
    }
    for (uint32_t c = 0; c < C_FINE; c++) {
        if (fineRowOff[c + 1u] < fineRowOff[c]) {
            fprintf(stderr, "ERROR: %s fine offsets decrease at cluster %u\n", path, c);
            return -1;
        }
    }
    for (uint32_t i = 0; i < totalPacked; i++) {
        if (tokIds[i] >= VOCAB) {
            fprintf(stderr, "ERROR: %s row %u has token id %u >= VOCAB %u\n", path, i, tokIds[i], (unsigned)VOCAB);
            return -1;
        }
    }
    return 0;
}

static int repack_lmhead_main(int argc, char **argv) {
    const char *inPath = NULL;
    const char *outPath = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--in=", 5) == 0) inPath = argv[i] + 5;
        else if (strncmp(argv[i], "--out=", 6) == 0) outPath = argv[i] + 6;
        else {
            fprintf(stderr, "ERROR: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    if (!inPath || !outPath) {
        fprintf(stderr, "Usage: repack lmhead-exact-i8 --in=<mips.bin> --out=<lm_head_exact_i8.bin>\n");
        return 1;
    }
    double t0 = repack_now_ms();
    FILE *mf = fopen(inPath, "rb");
    if (!mf) { fprintf(stderr, "ERROR: cannot open %s: %s\n", inPath, strerror(errno)); return 1; }
    struct stat st;
    uint32_t mipsHdr[MIPS_SRC_HDR_WORDS], totalPacked = 0, oldCOff[C_COARSE + 1];
    if (fstat(fileno(mf), &st) != 0 ||
        lm_read(mf, mipsHdr, 4, MIPS_SRC_HDR_WORDS, inPath, "header") != 0 ||
        lm_read(mf, &totalPacked, 4, 1, inPath, "totalPacked") != 0 ||
        lm_read(mf, oldCOff, 4, C_COARSE + 1, inPath, "coarse offsets") != 0) {
        fclose(mf);
        return 1;
    }
    uint64_t wantSize = lm_expected_input_size(totalPacked);
    if (totalPacked < VOCAB || wantSize > (uint64_t)st.st_size) {
        fprintf(stderr, "ERROR: %s declares %u packed rows (%llu B expected), file has %lld B\n", inPath, totalPacked,
                (unsigned long long)wantSize, (long long)st.st_size);
        fclose(mf);
        return 1;
    }
    if (wantSize < (uint64_t)st.st_size) {
        fprintf(stderr, "WARN: %s has %llu trailing bytes; they are ignored\n", inPath,
                (unsigned long long)((uint64_t)st.st_size - wantSize));
    }

    const uint32_t CHUNK = 4096;
    uint32_t *fineRowOff = (uint32_t *)malloc((size_t)(C_FINE + 1) * 4);
    uint16_t *fineC = (uint16_t *)malloc((size_t)C_FINE * HIDDEN * 2);
    uint32_t *tokIds = (uint32_t *)malloc((size_t)totalPacked * 4);
    int8_t *wI8 = (int8_t *)calloc((size_t)VOCAB * HIDDEN, 1);
    float *scales = (float *)calloc(VOCAB, sizeof(float));
    uint8_t *seen = (uint8_t *)calloc(VOCAB, 1);
    __fp16 *tmp = (__fp16 *)malloc((size_t)CHUNK * HIDDEN * sizeof(__fp16));
    uint32_t *chunkUniqIdx = (uint32_t *)malloc(CHUNK * 4);
    uint32_t *chunkUniqTid = (uint32_t *)malloc(CHUNK * 4);
    int rc = (fineRowOff && fineC && tokIds && wI8 && scales && seen && tmp && chunkUniqIdx && chunkUniqTid) ? 0 : -1;
    if (rc != 0) fprintf(stderr, "ERROR: out of memory\n");
    if (rc == 0) rc = lm_read(mf, fineRowOff, 4, C_FINE + 1, inPath, "fine offsets");
    if (rc == 0 && fseeko(mf, (off_t)((size_t)C_COARSE * HIDDEN * 2), SEEK_CUR) != 0) rc = -1;
    if (rc == 0) rc = lm_read(mf, fineC, 2, (size_t)C_FINE * HIDDEN, inPath, "fine centroids");
    if (rc == 0) rc = lm_read(mf, tokIds, 4, totalPacked, inPath, "token ids");
    if (rc == 0) rc = lm_validate_index(fineRowOff, tokIds, totalPacked, inPath);

    for (uint32_t r0 = 0; r0 < totalPacked && rc == 0; r0 += CHUNK) {
        uint32_t cnt = (totalPacked - r0 < CHUNK) ? (totalPacked - r0) : CHUNK;
        if (lm_read(mf, tmp, sizeof(__fp16), (size_t)cnt * HIDDEN, inPath, "rows") != 0) {
            rc = -1;
            break;
        }
        uint32_t nUniq = 0;
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t tid = tokIds[r0 + i];
            if (!seen[tid]) {
                seen[tid] = 1;
                chunkUniqIdx[nUniq] = i;
                chunkUniqTid[nUniq] = tid;
                nUniq++;
            }
        }
        dispatch_apply(16, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            uint32_t a = (uint32_t)((size_t)nUniq * t / 16);
            uint32_t b = (uint32_t)((size_t)nUniq * (t + 1) / 16);
            for (uint32_t u = a; u < b; u++) {
                const __fp16 *src = tmp + (size_t)chunkUniqIdx[u] * HIDDEN;
                uint32_t tid = chunkUniqTid[u];
                int8_t *dst = wI8 + (size_t)tid * HIDDEN;
                float mx = 1e-8f;
                for (uint32_t d = 0; d < HIDDEN; d++) {
                    float v = fabsf((float)src[d]);
                    if (v > mx) mx = v;
                }
                scales[tid] = mx / 127.0f;
                float inv = 127.0f / mx;
                for (uint32_t d = 0; d < HIDDEN; d++) {
                    int q = (int)lrintf((float)src[d] * inv);
                    dst[d] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
                }
            }
        });
    }
    fclose(mf);

    if (rc == 0) {
        uint32_t nSeen = 0;
        for (uint32_t t = 0; t < VOCAB; t++) nSeen += seen[t];
        if (nSeen != VOCAB) {
            fprintf(stderr, "ERROR: missing vocab rows (%u/%u)\n", nSeen, VOCAB);
            rc = -1;
        }
    }
    FILE *of = (rc == 0) ? fopen(outPath, "wb") : NULL;
    if (rc == 0 && !of) {
        fprintf(stderr, "ERROR: cannot create %s: %s\n", outPath, strerror(errno));
        rc = -1;
    }
    size_t outSz = 0;
    if (of) {
        uint32_t outHdr[8] = { LM8_MAGIC, VOCAB, HIDDEN, C_FINE, totalPacked, 0, 0, 0 };
        rc = lm_write(of, outHdr, 4, 8, outPath);
        if (rc == 0) rc = lm_write(of, wI8, 1, (size_t)VOCAB * HIDDEN, outPath);
        if (rc == 0) rc = lm_write(of, scales, 4, VOCAB, outPath);
        if (rc == 0) rc = lm_write(of, fineC, 2, (size_t)C_FINE * HIDDEN, outPath);
        if (rc == 0) rc = lm_write(of, fineRowOff, 4, C_FINE + 1, outPath);
        if (rc == 0) rc = lm_write(of, tokIds, 4, totalPacked, outPath);
        outSz = (size_t)ftello(of);
        if (fclose(of) != 0 && rc == 0) {
            fprintf(stderr, "ERROR: close failed on %s: %s\n", outPath, strerror(errno));
            rc = -1;
        }
        if (rc != 0) remove(outPath);
    }
    if (rc == 0) {
        printf("Wrote %s (%.3f GB) for %s in %.2f s\n", outPath, outSz / 1e9, MODEL_NAME, (repack_now_ms() - t0) / 1000.0);
    }

    free(tmp); free(chunkUniqIdx); free(chunkUniqTid);
    free(wI8); free(scales); free(seen); free(fineC); free(fineRowOff); free(tokIds);
    return rc == 0 ? 0 : 1;
}

#ifndef REPACK_AMALGAMATED
int main(int argc, char **argv) {
    return repack_lmhead_main(argc, argv);
}
#endif
