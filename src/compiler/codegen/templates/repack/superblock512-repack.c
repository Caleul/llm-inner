/* Model-agnostic Superblock512 (4-bit) weight repacker driven by generated model_config.h. */
#ifndef REPACK_AMALGAMATED
#include "../model_config.h"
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

#define SB_GROUPS 8
#define SB_SRC_GROUP 64u
#define SB_SRC_HEADER_BYTES 16u
#define SB_SRC_CODEBOOK_BYTES 32u

typedef struct {
    const uint8_t *buf;
    size_t len, off;
    const char *path;
    int err;
} SbReader;

typedef struct {
    FILE *f;
    const char *path;
    uint64_t pos;
    int err;
} SbWriter;

static const uint8_t *sb_take(SbReader *r, size_t n, const char *what) {
    if (r->err) return NULL;
    if (n > r->len - r->off) {
        fprintf(stderr, "ERROR: %s: %s needs %zu B at offset %zu, file has %zu B\n", r->path, what, n, r->off, r->len);
        r->err = 1;
        return NULL;
    }
    const uint8_t *p = r->buf + r->off;
    r->off += n;
    return p;
}

static void sb_write(SbWriter *w, const void *p, size_t n) {
    if (w->err || n == 0) return;
    if (fwrite(p, 1, n, w->f) != n) {
        fprintf(stderr, "ERROR: write failed on %s: %s\n", w->path, strerror(errno));
        w->err = 1;
        return;
    }
    w->pos += n;
}

static void sb_copy_raw(SbReader *r, SbWriter *w, size_t nBytes, const char *what) {
    const uint8_t *p = sb_take(r, nBytes, what);
    if (p) sb_write(w, p, nBytes);
}

static void repack_qmat(SbReader *r, SbWriter *w, uint32_t wantRows, uint32_t wantCols, const char *what) {
    const uint8_t *hp = sb_take(r, SB_SRC_HEADER_BYTES, what);
    if (!hp) return;
    uint32_t hdr[4];
    memcpy(hdr, hp, sizeof(hdr));
    uint32_t rows = hdr[0], cols = hdr[1], gSize = hdr[2];
    if (gSize != SB_SRC_GROUP || rows != wantRows || cols != wantCols || (cols % SB_WEIGHTS) != 0) {
        fprintf(stderr, "ERROR: %s: %s is rows=%u cols=%u gSize=%u, expected %ux%u with gSize=%u\n",
                r->path, what, rows, cols, gSize, wantRows, wantCols, SB_SRC_GROUP);
        r->err = 1;
        return;
    }
    uint32_t nGrp = cols / SB_SRC_GROUP;
    uint32_t nSB = cols / SB_WEIGHTS;
    const uint8_t *cb16 = sb_take(r, SB_SRC_CODEBOOK_BYTES, what);
    const uint8_t *scales = sb_take(r, (size_t)rows * nGrp * 2u, what);
    const uint8_t *codes = sb_take(r, (size_t)rows * (cols / 2u), what);
    if (!codes) return;

    static const uint8_t pad[16];
    if (w->pos & 15u) sb_write(w, pad, (size_t)(16u - (w->pos & 15u)));
    uint32_t outHdr[4] = { rows, cols, nSB, SB_MAGIC };
    sb_write(w, outHdr, sizeof(outHdr));
    sb_write(w, cb16, SB_SRC_CODEBOOK_BYTES);

    size_t rowBytes = (size_t)nSB * SB_BYTES;
    uint8_t *rowOut = (uint8_t *)malloc(rowBytes);
    if (!rowOut) {
        fprintf(stderr, "ERROR: out of memory repacking %s\n", what);
        w->err = 1;
        return;
    }
    for (uint32_t row = 0; row < rows && !w->err; row++) {
        const uint8_t *sr = scales + (size_t)row * nGrp * 2u;
        const uint8_t *cr = codes + (size_t)row * (cols / 2u);
        for (uint32_t sb = 0; sb < nSB; sb++) {
            uint8_t *dst = rowOut + (size_t)sb * SB_BYTES;
            memcpy(dst, sr + (size_t)sb * SB_GROUPS * 2u, SB_GROUPS * 2u);
            memcpy(dst + SB_GROUPS * 2u, cr + (size_t)sb * (SB_WEIGHTS / 2u), SB_WEIGHTS / 2u);
        }
        sb_write(w, rowOut, rowBytes);
    }
    free(rowOut);
}

static uint8_t *sb_read_all(const char *path, size_t *outSz) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    uint8_t *buf = NULL;
    if (fstat(fileno(f), &st) != 0 || st.st_size <= 0) {
        fprintf(stderr, "ERROR: cannot size %s\n", path);
    } else if (!(buf = (uint8_t *)malloc((size_t)st.st_size))) {
        fprintf(stderr, "ERROR: out of memory reading %s\n", path);
    } else if (fread(buf, 1, (size_t)st.st_size, f) != (size_t)st.st_size) {
        fprintf(stderr, "ERROR: short read on %s\n", path);
        free(buf);
        buf = NULL;
    }
    fclose(f);
    *outSz = buf ? (size_t)st.st_size : 0u;
    return buf;
}

static void repack_layer_body(SbReader *r, SbWriter *w, int layer) {
    const uint8_t *hp = sb_take(r, 16, "layer header");
    if (!hp) return;
    uint32_t hdr[4];
    memcpy(hdr, hp, sizeof(hdr));
    if (hdr[0] != (uint32_t)MODEL_LAYER_TYPES[layer] || hdr[1] != (uint32_t)layer) {
        fprintf(stderr, "ERROR: %s has kind=%u index=%u, expected kind=%u index=%d\n",
                r->path, hdr[0], hdr[1], (unsigned)MODEL_LAYER_TYPES[layer], layer);
        r->err = 1;
        return;
    }
    sb_write(w, hp, 16);
    sb_copy_raw(r, w, HIDDEN * 4, "input_layernorm");
    sb_copy_raw(r, w, HIDDEN * 4, "post_attention_layernorm");
    if (hdr[0] == 0) {
        sb_copy_raw(r, w, DELTA_QKV * DELTA_CONV * 4, "conv1d");
        sb_copy_raw(r, w, DELTA_VH * 4, "A_log");
        sb_copy_raw(r, w, DELTA_VH * 4, "dt_bias");
        sb_copy_raw(r, w, DELTA_HD * 4, "norm");
        sb_copy_raw(r, w, DELTA_VH * HIDDEN * 4, "in_proj_a");
        sb_copy_raw(r, w, DELTA_VH * HIDDEN * 4, "in_proj_b");
        repack_qmat(r, w, DELTA_QKV, HIDDEN, "in_proj_qkv");
        repack_qmat(r, w, DELTA_VS, HIDDEN, "in_proj_z");
        repack_qmat(r, w, HIDDEN, DELTA_VS, "out_proj");
    } else {
        sb_copy_raw(r, w, ATTN_HD * 4, "q_norm");
        sb_copy_raw(r, w, ATTN_HD * 4, "k_norm");
        repack_qmat(r, w, ATTN_QPACK, HIDDEN, "q_proj");
        repack_qmat(r, w, ATTN_KVS, HIDDEN, "k_proj");
        repack_qmat(r, w, ATTN_KVS, HIDDEN, "v_proj");
        repack_qmat(r, w, HIDDEN, ATTN_OS, "o_proj");
    }
    repack_qmat(r, w, INTER, HIDDEN, "gate_proj");
    repack_qmat(r, w, INTER, HIDDEN, "up_proj");
    repack_qmat(r, w, HIDDEN, INTER, "down_proj");
}

#if HAS_MTP
static void repack_mtp_body(SbReader *r, SbWriter *w) {
    sb_copy_raw(r, w, 16, "mtp header");
    sb_copy_raw(r, w, HIDDEN * 4, "pre_fc_norm_embedding");
    sb_copy_raw(r, w, HIDDEN * 4, "pre_fc_norm_hidden");
    sb_copy_raw(r, w, HIDDEN * 4, "input_layernorm");
    sb_copy_raw(r, w, HIDDEN * 4, "post_attention_layernorm");
    sb_copy_raw(r, w, ATTN_HD * 4, "q_norm");
    sb_copy_raw(r, w, ATTN_HD * 4, "k_norm");
    sb_copy_raw(r, w, HIDDEN * 4, "norm");
    repack_qmat(r, w, HIDDEN, 2u * HIDDEN, "fc");
    repack_qmat(r, w, ATTN_QPACK, HIDDEN, "q_proj");
    repack_qmat(r, w, ATTN_KVS, HIDDEN, "k_proj");
    repack_qmat(r, w, ATTN_KVS, HIDDEN, "v_proj");
    repack_qmat(r, w, HIDDEN, ATTN_OS, "o_proj");
    repack_qmat(r, w, INTER, HIDDEN, "gate_proj");
    repack_qmat(r, w, INTER, HIDDEN, "up_proj");
    repack_qmat(r, w, HIDDEN, INTER, "down_proj");
}
#endif

/* Repacks one file; layer < 0 selects the MTP layout. Returns bytes written, or -1. */
static long long repack_sb512_file(const char *inDir, const char *outDir, const char *name, int layer) {
    char inPath[1024], outPath[1024];
    snprintf(inPath, sizeof(inPath), "%s/%s", inDir, name);
    snprintf(outPath, sizeof(outPath), "%s/%s", outDir, name);
    size_t sz = 0;
    uint8_t *buf = sb_read_all(inPath, &sz);
    if (!buf) return -1;
    FILE *outF = fopen(outPath, "wb");
    if (!outF) {
        fprintf(stderr, "ERROR: cannot create %s: %s\n", outPath, strerror(errno));
        free(buf);
        return -1;
    }
    SbReader r = { buf, sz, 0, inPath, 0 };
    SbWriter w = { outF, outPath, 0, 0 };
#if HAS_MTP
    if (layer < 0) repack_mtp_body(&r, &w);
    else
#endif
    repack_layer_body(&r, &w, layer);
    if (!r.err && r.off != r.len) {
        fprintf(stderr, "WARN: %s has %zu trailing bytes after the last matrix; they are not copied\n", inPath, r.len - r.off);
    }
    if (fclose(outF) != 0 && !w.err) {
        fprintf(stderr, "ERROR: close failed on %s: %s\n", outPath, strerror(errno));
        w.err = 1;
    }
    free(buf);
    if (r.err || w.err) {
        remove(outPath);
        return -1;
    }
    return (long long)w.pos;
}

static int repack_sb512_main(int argc, char **argv) {
    const char *inDir = NULL;
    const char *outDir = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--in-dir=", 9) == 0) inDir = argv[i] + 9;
        else if (strncmp(argv[i], "--out-dir=", 10) == 0) outDir = argv[i] + 10;
        else {
            fprintf(stderr, "ERROR: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    if (!inDir || !outDir) {
        fprintf(stderr, "Usage: repack superblock512 --in-dir=<src> --out-dir=<dst>\n");
        return 1;
    }
    double t0 = repack_now_ms();
    if (mkdir(outDir, 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "ERROR: cannot create %s: %s\n", outDir, strerror(errno));
        return 1;
    }

    size_t totalOut = 0;
    for (int l = 0; l < NUM_LAYERS; l++) {
        char name[64];
        snprintf(name, sizeof(name), "layer_%02d.bin", l);
        long long n = repack_sb512_file(inDir, outDir, name, l);
        if (n < 0) return 1;
        totalOut += (size_t)n;
    }

#if HAS_MTP
    long long mtpOut = repack_sb512_file(inDir, outDir, "mtp_layer.bin", -1);
    if (mtpOut < 0) return 1;
    printf("Repacked %d layers (%.3f GB) + MTP (%.3f GB) for %s in %.2f s\n",
           NUM_LAYERS, totalOut / 1e9, mtpOut / 1e9, MODEL_NAME, (repack_now_ms() - t0) / 1000.0);
#else
    printf("Repacked %d layers (%.3f GB) for %s in %.2f s\n",
           NUM_LAYERS, totalOut / 1e9, MODEL_NAME, (repack_now_ms() - t0) / 1000.0);
#endif
    return 0;
}

#ifndef REPACK_AMALGAMATED
int main(int argc, char **argv) {
    return repack_sb512_main(argc, argv);
}
#endif
