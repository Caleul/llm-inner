#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include "utils.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#include <mach/mach.h>
#else
#include <unistd.h>
#endif

double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

double get_rss_gb(void) {
#ifdef __APPLE__
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.phys_footprint / 1e9;
    }
    return 0.0;
#else
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0.0;
    char line[256];
    double rss = 0.0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long kb = 0;
        if (sscanf(line, "VmRSS: %lu kB", &kb) == 1) {
            rss = (double)kb * 1024.0 / 1e9;
            break;
        }
    }
    fclose(f);
    return rss;
#endif
}

int parse_sb_at(const uint8_t *base, size_t len, size_t o, uint32_t rows, uint32_t cols,
                const char *file, const char *what, QMatSB *out) {
    if (o > len || len - o < SB_PAYLOAD_OFF) {
        fprintf(stderr, "ERROR: %s: %s header at off=%zu is past the end (%zu B)\n", file, what, o, len);
        return -1;
    }
    uint32_t hdr[4];
    memcpy(hdr, base + o, sizeof(hdr));
    if (hdr[3] != SB_MAGIC) {
        fprintf(stderr, "ERROR: %s: %s has bad SB51 magic 0x%x at off=%zu\n", file, what, hdr[3], o);
        return -1;
    }
    if (hdr[0] != rows || hdr[1] != cols || cols % SB_WEIGHTS != 0u || hdr[2] != cols / SB_WEIGHTS) {
        fprintf(stderr, "ERROR: %s: %s is %ux%u (nSB=%u), expected %ux%u (nSB=%u)\n",
                file, what, hdr[0], hdr[1], hdr[2], rows, cols, cols / SB_WEIGHTS);
        return -1;
    }
    size_t payload = (size_t)rows * hdr[2] * SB_BYTES;
    if (len - o - SB_PAYLOAD_OFF < payload) {
        fprintf(stderr, "ERROR: %s: %s payload (%zu B at off=%zu) exceeds the file (%zu B)\n",
                file, what, payload, o + SB_PAYLOAD_OFF, len);
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->rows = hdr[0];
    out->cols = hdr[1];
    out->nSB = hdr[2];
    out->cbOff = o + SB_HEADER_BYTES;
    out->sbOff = o + SB_PAYLOAD_OFF;
    memcpy(out->codebook, base + out->cbOff, sizeof(out->codebook));
    return 0;
}

/* Parses one SB512 matrix at *off (rounded up to 16 B) and checks it against the expected shape. */
int parse_sb(const uint8_t *base, size_t len, size_t *off, uint32_t rows, uint32_t cols,
             const char *file, const char *what, QMatSB *out) {
    size_t o = (*off + 15u) & ~(size_t)15u;
    int rc = parse_sb_at(base, len, o, rows, cols, file, what, out);
    if (rc == 0) *off = out->sbOff + (size_t)rows * out->nSB * SB_BYTES;
    return rc;
}

uint8_t *read_file_all(const char *path, size_t *outLen) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return NULL;
    }
    uint8_t *buf = NULL;
    long sz = (fseeko(f, 0, SEEK_END) == 0) ? (long)ftello(f) : -1L;
    if (sz < 0 || fseeko(f, 0, SEEK_SET) != 0) {
        fprintf(stderr, "ERROR: cannot size %s\n", path);
    } else if (!(buf = (uint8_t *)malloc(sz > 0 ? (size_t)sz : 1u))) {
        fprintf(stderr, "ERROR: out of memory reading %s (%ld B)\n", path, sz);
    } else if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "ERROR: short read on %s\n", path);
        free(buf);
        buf = NULL;
    }
    fclose(f);
    if (buf) *outLen = (size_t)sz;
    return buf;
}

/* Layout: {vocabSize, blobLen, offsets[vocabSize + 1], blob[blobLen]}; offsets index into blob. */
int load_vocab_mem(const uint8_t *data, size_t len, VocabDec *out) {
    memset(out, 0, sizeof(*out));
    uint32_t hdr[2];
    if (!data || len < sizeof(hdr)) {
        fprintf(stderr, "ERROR: vocab_decode.bin is truncated (%zu B)\n", len);
        return -1;
    }
    memcpy(hdr, data, sizeof(hdr));
    uint32_t vocabSize = hdr[0], blobLen = hdr[1];
    if (vocabSize == 0u || vocabSize > VOCAB) {
        fprintf(stderr, "ERROR: vocab_decode.bin has %u entries, model vocab is %u\n", vocabSize, (unsigned)VOCAB);
        return -1;
    }
    size_t offBytes = ((size_t)vocabSize + 1u) * 4u;
    if (len - sizeof(hdr) < offBytes || len - sizeof(hdr) - offBytes < blobLen) {
        fprintf(stderr, "ERROR: vocab_decode.bin declares %zu B, has %zu B\n", sizeof(hdr) + offBytes + blobLen, len);
        return -1;
    }
    uint32_t *offsets = (uint32_t *)malloc(offBytes);
    char *blob = (char *)malloc((size_t)blobLen + 1u);
    if (!offsets || !blob) {
        fprintf(stderr, "ERROR: out of memory loading vocab_decode.bin\n");
        free(offsets);
        free(blob);
        return -1;
    }
    memcpy(offsets, data + sizeof(hdr), offBytes);
    memcpy(blob, data + sizeof(hdr) + offBytes, blobLen);
    blob[blobLen] = 0;
    for (uint32_t i = 0; i < vocabSize; i++) {
        if (offsets[i] > offsets[i + 1u] || offsets[i + 1u] > blobLen) {
            fprintf(stderr, "ERROR: vocab_decode.bin offset table is invalid at token %u\n", i);
            free(offsets);
            free(blob);
            return -1;
        }
    }
    out->vocabSize = vocabSize;
    out->blobLen = blobLen;
    out->offsets = offsets;
    out->blob = blob;
    return 0;
}

int load_vocab(const char *path, VocabDec *out) {
    size_t len = 0;
    uint8_t *buf = read_file_all(path, &len);
    if (!buf) return -1;
    int rc = load_vocab_mem(buf, len, out);
    free(buf);
    return rc;
}

void free_prompts(Prompt *ps, uint32_t n) {
    if (!ps) return;
    for (uint32_t i = 0; i < n; i++) free(ps[i].ids);
    free(ps);
}

/* Layout: {n, n x {nameLen, idsLen, name[nameLen], ids[idsLen]}}. Returns NULL on any error. */
Prompt *load_prompts_mem(const uint8_t *data, size_t len, uint32_t *outN) {
    *outN = 0;
    uint32_t n = 0;
    if (!data || len < 4u) {
        fprintf(stderr, "ERROR: holdout_prompts.bin is truncated (%zu B)\n", len);
        return NULL;
    }
    memcpy(&n, data, 4);
    size_t off = 4;
    if (n > (len - off) / 8u) {
        fprintf(stderr, "ERROR: holdout_prompts.bin declares %u prompts in %zu B\n", n, len);
        return NULL;
    }
    Prompt *ps = (Prompt *)calloc(n ? n : 1u, sizeof(Prompt));
    if (!ps) return NULL;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t lens[2];
        if (len - off < sizeof(lens)) goto truncated;
        memcpy(lens, data + off, sizeof(lens));
        off += sizeof(lens);
        uint32_t nlen = lens[0], ilen = lens[1];
        if (nlen >= sizeof(ps[i].name)) {
            fprintf(stderr, "ERROR: holdout prompt %u name is %u B (max %zu)\n", i, nlen, sizeof(ps[i].name) - 1u);
            free_prompts(ps, n);
            return NULL;
        }
        if (len - off < nlen || (len - off - nlen) / 4u < ilen) goto truncated;
        memcpy(ps[i].name, data + off, nlen);
        ps[i].name[nlen] = 0;
        off += nlen;
        ps[i].len = ilen;
        ps[i].ids = (uint32_t *)malloc(ilen ? (size_t)ilen * 4u : 4u);
        if (!ps[i].ids) {
            free_prompts(ps, n);
            return NULL;
        }
        memcpy(ps[i].ids, data + off, (size_t)ilen * 4u);
        off += (size_t)ilen * 4u;
        for (uint32_t k = 0; k < ilen; k++) {
            if (ps[i].ids[k] >= VOCAB) {
                fprintf(stderr, "ERROR: holdout prompt %u token %u is %u >= VOCAB\n", i, k, ps[i].ids[k]);
                free_prompts(ps, n);
                return NULL;
            }
        }
    }
    *outN = n;
    return ps;

truncated:
    fprintf(stderr, "ERROR: holdout_prompts.bin is truncated at offset %zu\n", off);
    free_prompts(ps, n);
    return NULL;
}

Prompt *load_prompts(const char *path, uint32_t *outN) {
    size_t len = 0;
    uint8_t *buf = read_file_all(path, &len);
    if (!buf) return NULL;
    Prompt *ps = load_prompts_mem(buf, len, outN);
    free(buf);
    return ps;
}

void json_escape_print(FILE *f, const char *s, size_t n) {
    fputc('"', f);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"') fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

int ngram_lookup(const uint32_t *hist, int hLen, uint32_t *draftOut, int maxD) {
    if (hLen < 6) return 0;
    for (int n = 4; n >= 3; n--) {
        for (int j = hLen - 2; j >= n - 1; j--) {
            int ok = 1;
            for (int k = 0; k < n; k++) {
                if (hist[j - k] != hist[hLen - 1 - k]) {
                    ok = 0;
                    break;
                }
            }
            if (ok && j + 1 < hLen - 1) {
                int cnt = 0;
                while (cnt < maxD && j + 1 + cnt < hLen) {
                    draftOut[cnt] = hist[j + 1 + cnt];
                    cnt++;
                }
                return cnt;
            }
        }
    }
    return 0;
}

static inline uint32_t pld_hash2(uint32_t a, uint32_t b) {
    uint32_t h = (a * 2654435761u) ^ (b * 2246822519u);
    return (h ^ (h >> 16)) & (PLD_HASH_SIZE - 1u);
}

void pld_reset(PldIndex *idx) {
    if (!idx || !idx->head) return;
    memset(idx->head, -1, (size_t)PLD_HASH_SIZE * sizeof(int32_t));
    idx->len = 0;
}

void pld_push_range(PldIndex *idx, const uint32_t *hist, int oldLen, int newLen) {
    if (!idx || !idx->head || !idx->prev) return;
    int start = (oldLen < 1) ? 1 : oldLen;
    if (newLen > (int)idx->cap) newLen = (int)idx->cap;
    for (int i = start; i < newLen; i++) {
        uint32_t h = pld_hash2(hist[i - 1], hist[i]);
        idx->prev[i] = idx->head[h];
        idx->head[h] = (int32_t)i;
    }
    idx->len = newLen;
}

int pld_lookup(const PldIndex *idx, const uint32_t *hist, int hLen, uint32_t *draftOut,
               int maxD, int minN, int requireUniqueOnMinN, int *outMatchLen) {
    if (outMatchLen) *outMatchLen = 0;
    if (!idx || !idx->head || !idx->prev || maxD <= 0 || hLen < minN + 1) return 0;
    if (minN < 2) minN = 2;

    uint32_t last0 = hist[hLen - 1];
    uint32_t last1 = hist[hLen - 2];
    uint32_t h = pld_hash2(last1, last0);

    int bestN = 0, bestJ = -1;
    int seenMinN = 0, ambigMinN = 0;
    uint32_t minNNextTok = 0u;

    int steps = 0;
    for (int32_t j = idx->head[h]; j >= 1 && steps < 64; j = idx->prev[j], steps++) {
        if (j >= hLen - 1) continue;
        if (hist[j] != last0 || hist[j - 1] != last1) continue;

        int n = 2;
        int nMax = (j + 1 < 8) ? (j + 1) : 8;
        if (nMax > hLen - 1) nMax = hLen - 1;
        while (n < nMax && hist[j - n] == hist[hLen - 1 - n]) n++;

        if (n >= minN) {
            if (n == minN && requireUniqueOnMinN) {
                uint32_t candNext = hist[j + 1];
                if (!seenMinN) { seenMinN = 1; minNNextTok = candNext; }
                else if (candNext != minNNextTok) { ambigMinN = 1; }
            }
            if (n > bestN) {
                bestN = n;
                bestJ = (int)j;
                if (bestN == 8) break;
            }
        }
    }

    if (bestN < minN || bestJ < 0) return 0;
    if (bestN == minN && requireUniqueOnMinN && ambigMinN) return 0;

    int cnt = 0;
    while (cnt < maxD && bestJ + 1 + cnt < hLen) {
        draftOut[cnt] = hist[bestJ + 1 + cnt];
        cnt++;
    }
    if (outMatchLen) *outMatchLen = bestN;
    return cnt;
}

uint32_t xt_stride_for_B(uint32_t B) {
    if (B <= 1u) return 1u;
    if (B <= 4u) return 4u;
    if (B <= 8u) return 8u;
    if (B <= 16u) return 16u;
    if (B <= 32u) return 32u;
    if (B <= 64u) return 64u;
    return (B + 7u) & ~7u;
}

uint32_t fnv1a_tokens(const uint32_t *toks, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        h ^= toks[i];
        h *= 16777619u;
    }
    return h;
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif
