/* Auto-generated portable C core (no Metal/Foundation). */
#include "engine.h"
/* === engine/chat_prefix.c === */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t chat_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static size_t chat_align4(size_t value) {
    return (value + 3u) & ~(size_t)3u;
}

int chat_prefix_load_mem(ChatPrefixTable *table, const uint8_t *data, size_t size) {
    if (!table || !data || size < 12u) return -1;
    memset(table, 0, sizeof(*table));
    if (chat_rd_u32(data) != CHAT_PREFIX_MAGIC ||
        chat_rd_u32(data + 4u) != CHAT_PREFIX_VERSION) {
        return -1;
    }
    uint32_t count = chat_rd_u32(data + 8u);
    if (count == 0u || count > 4096u) return -1;
    ChatPrefixEntry *entries = (ChatPrefixEntry *)calloc(count, sizeof(ChatPrefixEntry));
    if (!entries) return -1;
    size_t pos = 12u;
    for (uint32_t i = 0; i < count; i++) {
        if (pos + 12u > size) goto fail;
        uint32_t nameLen = chat_rd_u32(data + pos);
        uint32_t tokenLen = chat_rd_u32(data + pos + 4u);
        uint32_t flags = chat_rd_u32(data + pos + 8u);
        pos += 12u;
        if (nameLen < 2u || tokenLen == 0u || tokenLen > (1u << 20u) ||
            pos + nameLen > size) {
            goto fail;
        }
        const char *name = (const char *)(data + pos);
        if (name[nameLen - 1u] != '\0') goto fail;
        pos = chat_align4(pos + nameLen);
        if (pos + (size_t)tokenLen * 4u > size) goto fail;
        uint32_t *ids = (uint32_t *)malloc((size_t)tokenLen * sizeof(uint32_t));
        if (!ids) goto fail;
        for (uint32_t j = 0; j < tokenLen; j++) {
            ids[j] = chat_rd_u32(data + pos + (size_t)j * 4u);
        }
        pos += (size_t)tokenLen * 4u;
        entries[i].name = name;
        entries[i].ids = ids;
        entries[i].len = tokenLen;
        entries[i].flags = flags;
    }
    table->loaded = 1;
    table->count = count;
    table->entries = entries;
    return 0;
fail:
    for (uint32_t i = 0; i < count; i++) free(entries[i].ids);
    free(entries);
    return -1;
}

int chat_prefix_load_file(ChatPrefixTable *table, const char *path) {
    if (!table || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long end = ftell(f);
    if (end <= 0) {
        fclose(f);
        return -1;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)end);
    if (!buf) {
        fclose(f);
        return -1;
    }
    size_t got = fread(buf, 1u, (size_t)end, f);
    fclose(f);
    if (got != (size_t)end) {
        free(buf);
        return -1;
    }
    if (chat_prefix_load_mem(table, buf, got) != 0) {
        free(buf);
        return -1;
    }
    table->ownedBuf = buf;
    return 0;
}

void chat_prefix_free(ChatPrefixTable *table) {
    if (!table) return;
    for (uint32_t i = 0; i < table->count; i++) free(table->entries[i].ids);
    free(table->entries);
    free(table->ownedBuf);
    memset(table, 0, sizeof(*table));
}

const ChatPrefixEntry *chat_prefix_find(const ChatPrefixTable *table, const char *name) {
    if (!table || !table->loaded || !name) return NULL;
    for (uint32_t i = 0; i < table->count; i++) {
        if (strcmp(table->entries[i].name, name) == 0) return &table->entries[i];
    }
    return NULL;
}

uint32_t chat_prefix_longest_match(
    const ChatPrefixTable *table,
    const uint32_t *ids,
    uint32_t len,
    const ChatPrefixEntry **outEntry
) {
    const ChatPrefixEntry *best = NULL;
    uint32_t bestLen = 0u;
    if (outEntry) *outEntry = NULL;
    if (!table || !table->loaded || !ids) return 0u;
    for (uint32_t i = 0; i < table->count; i++) {
        const ChatPrefixEntry *entry = &table->entries[i];
        if (entry->len <= bestLen || entry->len > len) continue;
        if (memcmp(ids, entry->ids, (size_t)entry->len * sizeof(uint32_t)) == 0) {
            best = entry;
            bestLen = entry->len;
        }
    }
    if (outEntry) *outEntry = best;
    return bestLen;
}


/* === engine/utils.c === */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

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


/* === engine/sampler.c === */
#include <math.h>
#include <stdlib.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static int cmp_sample_cand_desc(const void *a, const void *b) {
    float va = ((const SampleCand *)a)->val;
    float vb = ((const SampleCand *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

static void select_top_k_desc(SampleCand *arr, uint32_t n, uint32_t k) {
    if (k == 0u || k >= n) return;
    uint32_t lo = 0u, hi = n - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        float pivot = arr[mid].val;
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (arr[i].val > pivot) i++;
            while (arr[j].val < pivot) {
                if (j == 0u) break;
                j--;
            }
            if (i <= j) {
                SampleCand tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
                i++;
                if (j == 0u) break;
                j--;
            }
        }
        if (k <= j) {
            hi = j;
        } else if (k >= i) {
            lo = i;
        } else {
            break;
        }
    }
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rng_uniform_f32(uint64_t *state) {
    return (float)((splitmix64_next(state) >> 40) * (1.0 / 16777216.0));
}

static float find_max_logit(const float *logits, uint32_t vocab, uint32_t *outArgmax) {
    float maxV = -1e30f;
    uint32_t argmax = 0u;
    uint32_t i = 0u;
#ifdef __ARM_NEON
    float32x4_t vm0 = vdupq_n_f32(-1e30f);
    float32x4_t vm1 = vdupq_n_f32(-1e30f);
    float32x4_t vm2 = vdupq_n_f32(-1e30f);
    float32x4_t vm3 = vdupq_n_f32(-1e30f);
    uint32_t vecEnd = vocab & ~15u;
    for (; i < vecEnd; i += 16u) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
        vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4u));
        vm2 = vmaxq_f32(vm2, vld1q_f32(logits + i + 8u));
        vm3 = vmaxq_f32(vm3, vld1q_f32(logits + i + 12u));
    }
    float32x4_t vm = vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3));
    maxV = vmaxvq_f32(vm);
    for (; i < vocab; i++) {
        if (logits[i] > maxV) maxV = logits[i];
    }
    if (outArgmax) {
        float32x4_t vTarget = vdupq_n_f32(maxV);
        uint32_t j = 0u;
        uint32_t end4 = vocab & ~3u;
        int found = 0;
        for (; j < end4; j += 4u) {
            uint32x4_t eq = vceqq_f32(vld1q_f32(logits + j), vTarget);
            if (vmaxvq_u32(eq) != 0u) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    if (logits[j + k] == maxV) {
                        argmax = j + k;
                        found = 1;
                        break;
                    }
                }
                if (found) break;
            }
        }
        if (!found) {
            for (; j < vocab; j++) {
                if (logits[j] == maxV) {
                    argmax = j;
                    break;
                }
            }
        }
        *outArgmax = argmax;
    }
#else
    for (; i < vocab; i++) {
        float v = logits[i];
        if (v > maxV) {
            maxV = v;
            argmax = i;
        }
    }
    if (outArgmax) *outArgmax = argmax;
#endif
    return maxV;
}

uint32_t sample_from_logits(
    const float *logits,
    uint32_t vocab,
    float temperature,
    float topP,
    int topK,
    uint64_t *rngState,
    SampleCand *candBuf
) {
    if (temperature <= 1e-6f || topK == 1) {
        uint32_t argmax = 0u;
        (void)find_max_logit(logits, vocab, &argmax);
        return argmax;
    }

    float maxV = find_max_logit(logits, vocab, NULL);
    float thresh = maxV - 18.0f * temperature;
    uint32_t cnt = 0u;
    uint32_t i = 0u;
#ifdef __ARM_NEON
    float32x4_t vThresh = vdupq_n_f32(thresh);
    uint32_t end4 = vocab & ~3u;
    for (; i < end4; i += 4u) {
        float32x4_t lv = vld1q_f32(logits + i);
        uint32x4_t mask = vcgeq_f32(lv, vThresh);
        if (vmaxvq_u32(mask) != 0u) {
            float lane[4];
            vst1q_f32(lane, lv);
            for (uint32_t k = 0u; k < 4u; k++) {
                if (lane[k] >= thresh) {
                    candBuf[cnt].tok = i + k;
                    candBuf[cnt].val = lane[k];
                    cnt++;
                }
            }
        }
    }
#endif
    for (; i < vocab; i++) {
        float v = logits[i];
        if (v >= thresh) {
            candBuf[cnt].tok = i;
            candBuf[cnt].val = v;
            cnt++;
        }
    }
    if (cnt == 0u) {
        uint32_t argmax = 0u;
        (void)find_max_logit(logits, vocab, &argmax);
        return argmax;
    }
    if (topK > 0 && cnt > (uint32_t)topK) {
        select_top_k_desc(candBuf, cnt, (uint32_t)topK);
        cnt = (uint32_t)topK;
    }
    if (cnt > 1u) {
        qsort(candBuf, cnt, sizeof(SampleCand), cmp_sample_cand_desc);
    }

    double sumP = 0.0;
    float invT = 1.0f / temperature;
    for (uint32_t c = 0u; c < cnt; c++) {
        float p = expf((candBuf[c].val - maxV) * invT);
        candBuf[c].val = p;
        sumP += (double)p;
    }
    if (sumP <= 0.0) return candBuf[0].tok;

    uint32_t keep = cnt;
    double truncSum = sumP;
    if (topP > 0.0f && topP < 1.0f) {
        double target = (double)topP * sumP;
        double cum = 0.0;
        keep = 0u;
        for (uint32_t c = 0u; c < cnt; c++) {
            cum += (double)candBuf[c].val;
            keep = c + 1u;
            if (cum >= target) break;
        }
        truncSum = cum;
    }

    double r = (double)rng_uniform_f32(rngState) * truncSum;
    double acc = 0.0;
    for (uint32_t c = 0u; c < keep; c++) {
        acc += (double)candBuf[c].val;
        if (r <= acc) return candBuf[c].tok;
    }
    return candBuf[keep - 1u].tok;
}


/* === engine/core/weights_asset.c === */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int core_path_is_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int core_read_file(const char *path, uint8_t **outData, size_t *outLen) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (fseeko(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    off_t size = ftello(f);
    if (size < 0 || fseeko(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)size ? (size_t)size : 1u);
    if (!buf) {
        fclose(f);
        return -1;
    }
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) {
        fprintf(stderr, "ERROR: short read on %s\n", path);
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    *outData = buf;
    *outLen = (size_t)size;
    return 0;
}

static int core_read_bundle_entry(const char *bundlePath, const char *name, uint8_t **outData,
                                  size_t *outLen) {
    FILE *f = fopen(bundlePath, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open bundle %s: %s\n", bundlePath, strerror(errno));
        return -1;
    }
    struct stat st;
    uint8_t head[LMW_PAGE_SIZE];
    if (fstat(fileno(f), &st) != 0 || (size_t)st.st_size < LMW_PAGE_SIZE) {
        fprintf(stderr, "ERROR: %s is too small to be an LMW1 bundle\n", bundlePath);
        fclose(f);
        return -1;
    }
    size_t headLen = fread(head, 1, sizeof(head), f);
    char err[256];
    if (lmw_validate_toc(head, headLen, (uint64_t)st.st_size, err, sizeof(err)) != 0) {
        fprintf(stderr, "ERROR: invalid LMW1 bundle %s: %s\n", bundlePath, err);
        fclose(f);
        return -1;
    }
    LmwHeader hdr;
    memcpy(&hdr, head, sizeof(hdr));
    for (uint32_t i = 0; i < hdr.numEntries; i++) {
        LmwEntry e;
        memcpy(&e, head + sizeof(hdr) + (size_t)i * sizeof(e), sizeof(e));
        if (strcmp(e.name, name) != 0) continue;
        uint8_t *buf = (uint8_t *)malloc(e.size ? (size_t)e.size : 1u);
        if (!buf) {
            fclose(f);
            return -1;
        }
        if (fseeko(f, (off_t)e.offset, SEEK_SET) != 0 ||
            fread(buf, 1, (size_t)e.size, f) != (size_t)e.size) {
            fprintf(stderr, "ERROR: cannot read '%s' from %s\n", name, bundlePath);
            free(buf);
            fclose(f);
            return -1;
        }
        fclose(f);
        *outData = buf;
        *outLen = (size_t)e.size;
        return 0;
    }
    fprintf(stderr, "ERROR: '%s' not found in %s\n", name, bundlePath);
    fclose(f);
    return -1;
}

int engine_read_weight_asset(const char *weightsArg, const char *name, uint8_t **outData,
                             size_t *outLen) {
    if (!weightsArg || !name || !outData || !outLen) return -1;
    char path[1024];
    char bundle[1024];
    struct stat st;
    if (stat(weightsArg, &st) == 0) {
        if (S_ISREG(st.st_mode)) return core_read_bundle_entry(weightsArg, name, outData, outLen);
        if (S_ISDIR(st.st_mode)) {
            snprintf(bundle, sizeof(bundle), "%s/model.weights", weightsArg);
            if (stat(bundle, &st) == 0 && S_ISREG(st.st_mode)) {
                return core_read_bundle_entry(bundle, name, outData, outLen);
            }
        }
    }
    snprintf(path, sizeof(path), "%s/%s", weightsArg, name);
    return core_read_file(path, outData, outLen);
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif


/* === engine/core/args.c === */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

static const char *const CORE_USAGE =
    "Usage: engine [options]\n"
    "  --weights=<bundle|dir> --shaders-dir=<dir>\n"
    "  --mode=base|mtp3|mtp4|adaptive|tree6|tree8|mtp_auto|draft|hybrid --draft-artifact=<dir> --draft-d=1..7 --lmhead=exact_i8|mips_i8|auto\n"
    "  --hybrid-mtp-d=1..7 --hybrid-pld-d=1..7 (hybrid: MTP and PLD/NGram branches in one tree)\n"
    "  --hybrid-pld-strong=0..8 (hybrid: skip MTP branch when PLD suffix match >= N; 0=always dual)\n"
    "  --spec-abort=0|1 (stop proposing drafts when observed acceptance stays below 50%)\n"
    "  --delta-mode=wy|seq --epilogue=0|1 --aot-zero-ulp=0|1\n"
    "  --mips-k=1..64 --ngram=0|1 --mitchell=0|1 --conf=<x>=0> --adapt-max=1..5\n"
    "  --max-ctx=256..16384 --prefill-b=1..MAX_PREFILL_B --prefix-cache=0..16\n"
    "  --wide-prefill=bitmask (1=64x128 GEMM, 2=64x128 res, 4=64x128e res, 8=64x128 gate; default 0)\n"
    "  --prefill-auto=0|1 (chunks de 512 para prompt >=384; default 0)\n"
    "  --rope-table=0|1 (lookup de cos/sin no prefill B>=16; default 0; decode direto)\n"
    "  --flash-gqa2=0|1 (decode: 2 GQA query heads por TG; default 0)\n"
    "  --flash-split=1..8 (decode: FlashDecoding split-K; 1=off, default 1)\n"
    "  --profile-ctx=<n> --profile-b-max=<n> (component profiler attention span / batch cap)\n"
    "  --shader-cache=0|1 (cache MTLBinaryArchive em disco após o primeiro boot; default 1)\n"
    "  --prewarm-effort[=eager|lazy|off] --no-prewarm-effort --mlock --no-mlock --mlock-kv --no-mlock-kv\n"
    "  --prefix-snapshot=fp32|fp16 (Delta snapshots; default fp32)\n"
    "  --prefix-snapshot-kv=fp16|int8 (KV snapshots; default fp16)\n"
    "  --serve-stdio | --profile | --trace | --warmup | --tokenize=<text>\n"
    "  --prompt=<text> | --raw-prompt=<text> | --prompt-ids=<id,...> | --prompt-index=<n> (holdout benchmark)\n"
    "  --system=<text> --thinking --no-thinking --effort=low|medium|high|off --stop-ids=<id,...>\n"
    "  --gen=<n> --temp=0..2 --top-p=(0,1] --top-k=<n> --seed=<u64> --out=<report.json>\n";

const char *engine_usage(void) {
    return CORE_USAGE;
}

static const char *core_resolve_default_weights(void) {
    static char resolved[1024];
    char exePath[1024];
#ifdef __APPLE__
    uint32_t sz = (uint32_t)sizeof(exePath);
    if (_NSGetExecutablePath(exePath, &sz) == 0) {
        char *slash = strrchr(exePath, '/');
        if (slash) {
            *slash = 0;
            struct stat st;
            snprintf(resolved, sizeof(resolved), "%s/../model.weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
            snprintf(resolved, sizeof(resolved), "%s/../weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
        }
    }
#else
    ssize_t n = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1u);
    if (n > 0) {
        exePath[n] = 0;
        char *slash = strrchr(exePath, '/');
        if (slash) {
            *slash = 0;
            struct stat st;
            snprintf(resolved, sizeof(resolved), "%s/../model.weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
            snprintf(resolved, sizeof(resolved), "%s/../weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
        }
    }
#endif
    struct stat st;
    if (stat("model.weights", &st) == 0) return "model.weights";
    return "weights";
}

static const char *core_opt_value(const char *arg, const char *name) {
    size_t n = strlen(name);
    return (strncmp(arg, name, n) == 0 && arg[n] == '=') ? arg + n + 1 : NULL;
}

static int core_parse_long(const char *name, const char *v, long lo, long hi, long *out) {
    char *end = NULL;
    errno = 0;
    long x = strtol(v, &end, 10);
    if (!*v || *end || errno != 0 || x < lo || x > hi) {
        fprintf(stderr, "ERROR: %s=%s: expected an integer in [%ld, %ld]\n", name, v, lo, hi);
        return -1;
    }
    *out = x;
    return 0;
}

static int core_parse_float(const char *name, const char *v, float lo, float hi, int openLo,
                            float *out) {
    char *end = NULL;
    errno = 0;
    float x = strtof(v, &end);
    if (!*v || *end || errno != 0 || !isfinite(x) || x < lo || (openLo && x == lo) || x > hi) {
        fprintf(stderr, "ERROR: %s=%s: expected a number in %s%g, %g]\n", name, v,
                openLo ? "(" : "[", lo, hi);
        return -1;
    }
    *out = x;
    return 0;
}

static int core_parse_mode(const char *v, EngineConfig *cfg) {
    static const char *const modes[] = { "base", "mtp3", "mtp4", "adaptive",
                                         "tree6", "tree8", "mtp_auto", "draft", "hybrid" };
    for (int m = 0; m < (int)(sizeof(modes) / sizeof(modes[0])); m++) {
        if (strcmp(v, modes[m]) != 0) continue;
        if (m > 0 && m != MODE_DRAFT && !HAS_MTP) {
            fprintf(stderr, "ERROR: --mode=%s needs an MTP head, %s has none\n", v, MODEL_NAME);
            return -1;
        }
        if ((m == 2 && MAX_B < 5) || (m == 4 && MAX_B < 6) || (m == 5 && MAX_B < 8) ||
            (m == MODE_HYBRID && MAX_B < 4)) {
            fprintf(stderr, "ERROR: --mode=%s requires larger MAX_B (compiled MAX_B=%d)\n", v,
                    (int)MAX_B);
            return -1;
        }
        cfg->mode = m;
        cfg->modeStr = modes[m];
        return 0;
    }
    fprintf(stderr, "ERROR: unknown --mode=%s\n", v);
    return -1;
}

static void core_default_config(EngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode = HAS_MTP ? 1 : 0;
    cfg->modeStr = HAS_MTP ? "mtp3" : "base";
    cfg->useNgram = HAS_MTP ? 1 : 0;
    cfg->useMitchell = 1;
    cfg->useDeltaWy = ENABLE_DELTANET_WY;
    cfg->useEpilogue = ENABLE_SB512_EPILOGUE;
    cfg->useWidePrefill = 0;
    cfg->useRopeTable = 0; /* opt-in: neutral on M3 Max, see F5 report */
    cfg->useShaderCache = 1;
    cfg->prefixSnapshotHalf = 0;
    cfg->prefixSnapshotKvInt8 = 0;
    cfg->useAotZeroUlp = ENABLE_AOT_ZERO_ULP;
    cfg->lmHeadMode = LMHEAD_EXACT_I8;
    cfg->prefixCacheSlots = -1;
    cfg->prewarmEffort = -1;
    cfg->mipsK = 24;
    cfg->mtpMipsK = 8;
    cfg->pldMinN = HAS_MTP ? 3 : 2;
    cfg->pldMaxD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 0;
    cfg->confThresh = 2.0f;
    cfg->adaptMaxD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 1;
    cfg->draftDepth = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 1;
    cfg->hybridMtpD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 1;
    cfg->hybridPldD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 1;
    cfg->hybridPldStrong = 0;
    cfg->specAbort = 0;
    cfg->profileCtx = 128;
    cfg->profileBMax = 512;
    cfg->flashGqa2 = 0;
    cfg->flashSplit = 1;
    cfg->genTokens = 128;
    cfg->promptFilter = -1;
    cfg->prefillB = (MAX_PREFILL_B >= 256u) ? 256u : MAX_PREFILL_B;
    cfg->prefillBAuto = 0;
    cfg->shadersDir = "src/shaders";
    cfg->topP = 1.0f;
}

static int core_parse_flag(const char *a, EngineConfig *cfg) {
    if (strcmp(a, "--mlock") == 0)                  cfg->useMlock = 1;
    else if (strcmp(a, "--no-mlock") == 0)          cfg->useMlock = 0;
    else if (strcmp(a, "--mlock-kv") == 0)          cfg->useMlockKv = 1;
    else if (strcmp(a, "--no-mlock-kv") == 0)       cfg->useMlockKv = 0;
    else if (strcmp(a, "--prewarm-effort") == 0)    cfg->prewarmEffort = PREWARM_EAGER;
    else if (strcmp(a, "--no-prewarm-effort") == 0) cfg->prewarmEffort = PREWARM_OFF;
    else if (strcmp(a, "--thinking") == 0)          cfg->enableThinking = 1;
    else if (strcmp(a, "--no-thinking") == 0)       cfg->enableThinking = 0;
    else if (strcmp(a, "--profile") == 0)           cfg->doProfile = 1;
    else if (strcmp(a, "--trace") == 0)             cfg->doTrace = 1;
    else if (strcmp(a, "--warmup") == 0)            cfg->doWarmup = 1;
    else if (strcmp(a, "--serve-stdio") == 0)       cfg->serveStdio = 1;
    else return 0;
    return 1;
}

static int core_parse_string(const char *a, EngineConfig *cfg) {
    struct { const char *name; const char **dst; } opts[] = {
        { "--weights", &cfg->weightsDir },       { "--weights-dir", &cfg->weightsDir },
        { "--shaders-dir", &cfg->shadersDir },   { "--out", &cfg->outJson },
        { "--prompt", &cfg->promptText },        { "--raw-prompt", &cfg->rawPromptText },
        { "--prompt-ids", &cfg->promptIdsArg },  { "--stop-ids", &cfg->stopIdsArg },
        { "--system", &cfg->systemPrompt },      { "--tokenize", &cfg->tokenizeText },
        { "--collapse-weights", &cfg->collapseWeightsPath },
        { "--dump-pair-io", &cfg->dumpPairIoArg },
        { "--draft-artifact", &cfg->draftArtifactDir },
    };
    for (size_t k = 0; k < sizeof(opts) / sizeof(opts[0]); k++) {
        const char *v = core_opt_value(a, opts[k].name);
        if (v) {
            *opts[k].dst = v;
            return 1;
        }
    }
    return 0;
}

static int core_parse_int(const char *a, EngineConfig *cfg, int *explicitNgram) {
    struct { const char *name; int *dst; long lo, hi; } opts[] = {
        { "--prefix-cache", &cfg->prefixCacheSlots, 0, 16 },
        { "--ngram", &cfg->useNgram, 0, 1 },
        { "--mitchell", &cfg->useMitchell, 0, 1 },
        { "--epilogue", &cfg->useEpilogue, 0, 1 },
        { "--wide-prefill", &cfg->useWidePrefill, 0, 15 },
        { "--prefill-auto", &cfg->prefillBAuto, 0, 1 },
        { "--rope-table", &cfg->useRopeTable, 0, 1 },
        { "--shader-cache", &cfg->useShaderCache, 0, 1 },
        { "--aot-zero-ulp", &cfg->useAotZeroUlp, 0, 1 },
        { "--mips-k", &cfg->mipsK, 1, MIPS_MAX_K },
        { "--mtp-mips-k", &cfg->mtpMipsK, 4, MIPS_MAX_K },
        { "--pld-min", &cfg->pldMinN, 2, 6 },
        { "--pld-max-d", &cfg->pldMaxD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--adapt-max", &cfg->adaptMaxD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--draft-d", &cfg->draftDepth, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--hybrid-mtp-d", &cfg->hybridMtpD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--hybrid-pld-d", &cfg->hybridPldD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--hybrid-pld-strong", &cfg->hybridPldStrong, 0, 8 },
        { "--spec-abort", &cfg->specAbort, 0, 1 },
        { "--profile-ctx", &cfg->profileCtx, 0, 262144 },
        { "--profile-b-max", &cfg->profileBMax, 1, MAX_PREFILL_B },
        { "--flash-gqa2", &cfg->flashGqa2, 0, 1 },
        { "--flash-split", &cfg->flashSplit, 1, 8 },
        { "--gen", &cfg->genTokens, 1, 16384 },
        { "--prompt-index", &cfg->promptFilter, 0, INT_MAX },
        { "--top-k", &cfg->topK, 0, VOCAB },
    };
    for (size_t k = 0; k < sizeof(opts) / sizeof(opts[0]); k++) {
        const char *v = core_opt_value(a, opts[k].name);
        if (!v) continue;
        long x = 0;
        if (core_parse_long(opts[k].name, v, opts[k].lo, opts[k].hi, &x) != 0) return -1;
        *opts[k].dst = (int)x;
        if (opts[k].dst == &cfg->useNgram) *explicitNgram = 1;
        return 1;
    }
    long x = 0;
    const char *v;
    if ((v = core_opt_value(a, "--max-ctx"))) {
        if (core_parse_long("--max-ctx", v, 256, 16384, &x) != 0) return -1;
        cfg->maxCtx = (uint32_t)x;
    } else if ((v = core_opt_value(a, "--prefill-b"))) {
        if (core_parse_long("--prefill-b", v, 1, MAX_PREFILL_B, &x) != 0) return -1;
        cfg->prefillB = (uint32_t)x;
        cfg->prefillBAuto = 0;
    } else {
        return 0;
    }
    return 1;
}

static int core_parse_value(const char *a, EngineConfig *cfg) {
    const char *v;
    if ((v = core_opt_value(a, "--mode"))) return core_parse_mode(v, cfg) == 0 ? 1 : -1;
    if ((v = core_opt_value(a, "--conf"))) {
        return core_parse_float("--conf", v, 0.0f, 1e6f, 0, &cfg->confThresh) == 0 ? 1 : -1;
    }
    if ((v = core_opt_value(a, "--temp"))) {
        return core_parse_float("--temp", v, 0.0f, 2.0f, 0, &cfg->temperature) == 0 ? 1 : -1;
    }
    if ((v = core_opt_value(a, "--top-p"))) {
        return core_parse_float("--top-p", v, 0.0f, 1.0f, 1, &cfg->topP) == 0 ? 1 : -1;
    }
    if ((v = core_opt_value(a, "--delta-mode"))) {
        if (strcmp(v, "wy") == 0)       cfg->useDeltaWy = HAS_DELTANET ? 1 : 0;
        else if (strcmp(v, "seq") == 0) cfg->useDeltaWy = 0;
        else { fprintf(stderr, "ERROR: unknown --delta-mode=%s (wy|seq)\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--lmhead"))) {
        if (strcmp(v, "exact_i8") == 0)     cfg->lmHeadMode = LMHEAD_EXACT_I8;
        else if (strcmp(v, "mips_i8") == 0) cfg->lmHeadMode = LMHEAD_MIPS_I8;
        else if (strcmp(v, "auto") == 0)    cfg->lmHeadMode = LMHEAD_AUTO;
        else { fprintf(stderr, "ERROR: unknown --lmhead=%s\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--prewarm-effort"))) {
        if (strcmp(v, "eager") == 0)     cfg->prewarmEffort = PREWARM_EAGER;
        else if (strcmp(v, "lazy") == 0) cfg->prewarmEffort = PREWARM_LAZY;
        else if (strcmp(v, "off") == 0)  cfg->prewarmEffort = PREWARM_OFF;
        else { fprintf(stderr, "ERROR: unknown --prewarm-effort=%s\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--prefix-snapshot"))) {
        if (strcmp(v, "fp32") == 0)      cfg->prefixSnapshotHalf = 0;
        else if (strcmp(v, "fp16") == 0) cfg->prefixSnapshotHalf = 1;
        else { fprintf(stderr, "ERROR: unknown --prefix-snapshot=%s (fp32|fp16)\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--prefix-snapshot-kv"))) {
        if (strcmp(v, "fp16") == 0)      cfg->prefixSnapshotKvInt8 = 0;
        else if (strcmp(v, "int8") == 0) cfg->prefixSnapshotKvInt8 = 1;
        else { fprintf(stderr, "ERROR: unknown --prefix-snapshot-kv=%s (fp16|int8)\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--effort"))) {
        cfg->effortArg = v;
        cfg->enableThinking = strcmp(v, "off") != 0;
        return 1;
    }
    if ((v = core_opt_value(a, "--seed"))) {
        char *end = NULL;
        errno = 0;
        unsigned long long x = strtoull(v, &end, 10);
        if (!isdigit((unsigned char)v[0]) || *end || errno != 0) {
            fprintf(stderr, "ERROR: --seed=%s: expected an unsigned 64-bit integer\n", v);
            return -1;
        }
        cfg->seed = x;
        cfg->hasSeed = 1;
        return 1;
    }
    return 0;
}

#define CORE_PREFIX_BUDGET_BYTES (2ull * 1024ull * 1024ull * 1024ull)

static int core_prefix_slots_for_budget(const EngineConfig *cfg) {
    size_t slot = prefix_cache_estimate_slot_bytes_ex(cfg->maxCtx, cfg->prefixSnapshotHalf,
                                                      cfg->prefixSnapshotKvInt8);
    if (slot == 0u) return 16;
    size_t n = (size_t)(CORE_PREFIX_BUDGET_BYTES / (unsigned long long)slot);
    if (n < 1u) n = 1u;
    if (n > 16u) n = 16u;
    return (int)n;
}

/* Returns 0 on success, 1 on a usage error, 2 after printing --help. */
int engine_parse_args(int argc, char **argv, EngineConfig *cfg) {
    core_default_config(cfg);
    int explicitNgram = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            fputs(CORE_USAGE, stdout);
            return 2;
        }
        if (core_parse_flag(a, cfg) || core_parse_string(a, cfg)) continue;
        int rc = core_parse_int(a, cfg, &explicitNgram);
        if (rc == 0) rc = core_parse_value(a, cfg);
        if (rc < 0) return 1;
        if (rc == 0) {
            fprintf(stderr, "ERROR: unknown argument '%s'\n%s", a, CORE_USAGE);
            return 1;
        }
    }
    if (cfg->draftArtifactDir && cfg->mode != MODE_DRAFT) {
        cfg->mode = MODE_DRAFT;
        cfg->modeStr = "draft";
    }
    if (cfg->mode == MODE_DRAFT && !cfg->draftArtifactDir) {
        fprintf(stderr, "ERROR: --mode=draft requires --draft-artifact=<dir>\n");
        return 1;
    }
    if (cfg->mode == 0 && !explicitNgram) cfg->useNgram = 0;
    int nSources = (cfg->promptText != NULL) + (cfg->rawPromptText != NULL) +
                   (cfg->promptIdsArg != NULL);
    if (nSources > 1) {
        fprintf(stderr, "ERROR: --prompt, --raw-prompt and --prompt-ids are mutually exclusive\n");
        return 1;
    }
    if (cfg->promptFilter >= 0 && (nSources > 0 || cfg->serveStdio)) {
        fprintf(stderr, "ERROR: --prompt-index selects a holdout benchmark prompt; it cannot be "
                        "combined with a direct prompt or --serve-stdio\n");
        return 1;
    }
    if (!cfg->weightsDir) cfg->weightsDir = core_resolve_default_weights();
    int interactive = (cfg->serveStdio || nSources > 0);
    if (cfg->prefixCacheSlots < 0) cfg->prefixCacheSlots = cfg->serveStdio ? 2 : 0;
    if (cfg->prewarmEffort < 0) {
        cfg->prewarmEffort = (cfg->serveStdio && cfg->prefixCacheSlots > 0) ? PREWARM_LAZY
                                                                           : PREWARM_OFF;
    }
    if (cfg->maxCtx == 0u) cfg->maxCtx = interactive ? DEFAULT_SERVE_CTX : DEFAULT_BATCH_CTX;
    if (cfg->doProfile && cfg->maxCtx < MAX_PREFILL_B + 256u) cfg->maxCtx = MAX_PREFILL_B + 256u;
#if MODEL_KV_INT8
    if (cfg->prefixCacheSlots > 0) {
        fprintf(stderr, "WARN: live INT8 KV prototype disables the prefix cache (snapshot path not ported)\n");
        cfg->prefixCacheSlots = 0;
    }
    cfg->prefixSnapshotKvInt8 = 1;
#endif
    if (cfg->prefixCacheSlots > 0) {
        int budgetSlots = core_prefix_slots_for_budget(cfg);
        if (cfg->prefixCacheSlots > budgetSlots) {
            fprintf(stderr,
                    "WARN: --prefix-cache=%d exceeds the 2 GB snapshot budget at maxCtx=%u "
                    "(slot ~%.0f MB); using %d slot(s)\n",
                    cfg->prefixCacheSlots, cfg->maxCtx,
                    (double)prefix_cache_estimate_slot_bytes_ex(
                        cfg->maxCtx, cfg->prefixSnapshotHalf, cfg->prefixSnapshotKvInt8) /
                        1e6,
                    budgetSlots);
            cfg->prefixCacheSlots = budgetSlots;
        }
    }
    if (cfg->temperature > 0.0f && cfg->lmHeadMode == LMHEAD_MIPS_I8) {
        fprintf(stderr, "WARN: --lmhead=mips_i8 only supports greedy decoding; --temp=%g is ignored\n",
                cfg->temperature);
    }
    return 0;
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif


/* === engine/core/prefix_policy.c === */
#include <stdlib.h>
#include <string.h>

void prefix_cache_init(EngineState *st, int maxSlots) {
    memset(&st->prefixCache, 0, sizeof(st->prefixCache));
    if (maxSlots <= 0) return;
    st->prefixCache.slots = (PrefixSnapshot *)calloc((size_t)maxSlots, sizeof(PrefixSnapshot));
    if (st->prefixCache.slots) st->prefixCache.maxSlots = maxSlots;
}

void prefix_cache_free(EngineState *st) {
    if (!st->prefixCache.slots) return;
    for (int i = 0; i < st->prefixCache.maxSlots; i++) {
        if (st->ops && st->ops->release_prefix) st->ops->release_prefix(st, i);
        free(st->prefixCache.slots[i].tokens);
    }
    free(st->prefixCache.slots);
    memset(&st->prefixCache, 0, sizeof(st->prefixCache));
}

int prefix_cache_find_best(const EngineState *st, const uint32_t *promptIds, uint32_t promptLen) {
    const PrefixCache *pc = &st->prefixCache;
    if (!pc->slots || pc->maxSlots <= 0 || promptLen <= 1u) return -1;
    int bestIdx = -1;
    uint32_t bestLen = 0u;
    for (int i = 0; i < pc->maxSlots; i++) {
        const PrefixSnapshot *s = &pc->slots[i];
        if (s->len == 0u || s->len >= promptLen || s->len <= bestLen) continue;
        if (memcmp(promptIds, s->tokens, (size_t)s->len * sizeof(uint32_t)) == 0) {
            bestLen = s->len;
            bestIdx = i;
        }
    }
    return bestIdx;
}

size_t prefix_cache_estimate_slot_bytes_ex(uint32_t maxCtx, int deltaHalf, int kvInt8) {
    size_t delta = 0u;
#if HAS_DELTANET
    delta = (size_t)NUM_DELTANET_LAYERS *
            ((size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4u + (size_t)DELTA_QKV * DELTA_CONV * 4u);
    if (deltaHalf) delta /= 2u;
#endif
    size_t kv = (size_t)NUM_FULL_ATTN_LAYERS * ATTN_KVH * maxCtx * ATTN_HD * sizeof(uint16_t) * 2u;
    if (kvInt8) kv /= 2u;
#if HAS_MTP
    size_t mtp = (size_t)ATTN_KVH * maxCtx * ATTN_HD * sizeof(uint16_t) * 2u;
#else
    size_t mtp = 0u;
#endif
    return delta + kv + mtp;
}

size_t prefix_cache_estimate_slot_bytes(uint32_t maxCtx) {
    return prefix_cache_estimate_slot_bytes_ex(maxCtx, 0, 0);
}

void prefix_cache_restore(EngineState *st, int slotIdx, float *outLastH) {
    if (slotIdx < 0 || slotIdx >= st->prefixCache.maxSlots) return;
    PrefixSnapshot *s = &st->prefixCache.slots[slotIdx];
    if (s->len == 0u || s->len > st->cfg.maxCtx) return;
    if (!st->ops->restore_prefix || st->ops->restore_prefix(st, slotIdx, outLastH) != 0) {
        fprintf(stderr, "WARN: prefix restore failed for slot %d\n", slotIdx);
        s->len = 0u;
        return;
    }
    s->lruTick = ++st->prefixCache.tick;
}

static int core_should_resize(uint32_t curCap, uint32_t needed) {
    if (curCap < needed) return 1;
    return curCap > needed + 64u && curCap > needed + (needed >> 2);
}

static int core_pick_slot(EngineState *st, const uint32_t *tokens, uint32_t len, int pinned) {
    PrefixCache *pc = &st->prefixCache;
    for (int i = 0; i < pc->maxSlots; i++) {
        PrefixSnapshot *s = &pc->slots[i];
        if (s->len == len && s->tokens &&
            memcmp(s->tokens, tokens, (size_t)len * sizeof(uint32_t)) == 0) {
            if (pinned) s->pinned = 1;
            s->lruTick = ++pc->tick;
            return -2;
        }
    }
    for (int i = 0; i < pc->maxSlots; i++) {
        if (pc->slots[i].len == 0u) return i;
    }
    int victim = -1;
    uint64_t bestTick = UINT64_MAX;
    for (int i = 0; i < pc->maxSlots; i++) {
        PrefixSnapshot *s = &pc->slots[i];
        if (s->pinned && !pinned) continue;
        if (s->lruTick < bestTick) {
            bestTick = s->lruTick;
            victim = i;
        }
    }
    if (victim < 0) {
        /* Every slot is pinned: evict the least-recently-used one instead of dropping the
         * new snapshot (the pinned flag is a hint, not a hard reservation). */
        for (int i = 0; i < pc->maxSlots; i++) {
            PrefixSnapshot *s = &pc->slots[i];
            if (s->lruTick < bestTick) {
                bestTick = s->lruTick;
                victim = i;
            }
        }
    }
    if (victim >= 0) pc->evictions++;
    return victim;
}

void prefix_cache_save(EngineState *st, const uint32_t *tokens, uint32_t len, int activeSlot,
                       int activeMSlot, const float *lastH, int pinned) {
    PrefixCache *pc = &st->prefixCache;
    if (!pc->slots || pc->maxSlots <= 0 || len == 0u || len > st->cfg.maxCtx || !tokens ||
        !lastH) {
        return;
    }
    int idx = core_pick_slot(st, tokens, len, pinned);
    if (idx < 0) {
        if (idx == -2) pc->skippedFull++;
        return;
    }
    PrefixSnapshot *s = &pc->slots[idx];
    int wasEmpty = (s->len == 0u);
    if (!s->tokens || core_should_resize(s->tokCap, len)) {
        free(s->tokens);
        s->tokens = (uint32_t *)malloc((size_t)len * sizeof(uint32_t));
        s->tokCap = s->tokens ? len : 0u;
        if (!s->tokens) {
            s->len = 0u;
            return;
        }
    }
    if (!st->ops->save_prefix ||
        st->ops->save_prefix(st, idx, len, activeSlot, activeMSlot, lastH, pinned) != 0) {
        fprintf(stderr, "WARN: prefix save failed for slot %d\n", idx);
        s->len = 0u;
        s->pinned = 0;
        return;
    }
    memcpy(s->tokens, tokens, (size_t)len * sizeof(uint32_t));
    s->len = len;
    s->pinned = pinned;
    s->lruTick = ++pc->tick;
    pc->saves++;
    if (wasEmpty) pc->count++;
}


/* === engine/core/runtime.c === */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

const uint32_t MODEL_EOS_TOKENS[MODEL_NUM_EOS_TOKENS] = MODEL_EOS_TOKENS_INIT;
const uint8_t MODEL_LAYER_TYPES[NUM_LAYERS] = MODEL_LAYER_TYPES_INIT;
const LayerLayout MODEL_LAYER_LAYOUTS[NUM_LAYERS] = { MODEL_LAYER_LAYOUT_INIT };
const MtpLayout MODEL_MTP_LAYOUT = MODEL_MTP_LAYOUT_INIT;

int use_exact_lm_for_req(const EngineConfig *cfg, int doSample) {
    if (!cfg) return 0;
    if (cfg->lmHeadMode == LMHEAD_EXACT_I8) return 1;
    if (cfg->lmHeadMode == LMHEAD_AUTO) return doSample ? 1 : 0;
    return 0;
}

static uint64_t core_random_seed(void) {
    uint64_t v = (uint64_t)time(NULL);
    v ^= ((uint64_t)getpid() << 32);
    v ^= (uint64_t)(uintptr_t)&v;
    return v * 6364136223846793005ULL + 1442695040888963407ULL;
}

void engine_trace_delta(const EngineTraceDelta *before, const EngineTraceDelta *after,
                        EngineTraceDelta *out) {
    if (!before || !after || !out) return;
    out->encodeMs = after->encodeMs - before->encodeMs;
    out->commitMs = after->commitMs - before->commitMs;
    out->waitMs = after->waitMs - before->waitMs;
    out->cbWallMs = after->cbWallMs - before->cbWallMs;
    out->gpuMs = after->gpuMs - before->gpuMs;
    out->hostMs = after->hostMs - before->hostMs;
    out->dispatches = after->dispatches - before->dispatches;
    out->setBufferCalls = after->setBufferCalls - before->setBufferCalls;
    out->setBytesCalls = after->setBytesCalls - before->setBytesCalls;
    out->pipelineCalls = after->pipelineCalls - before->pipelineCalls;
    out->commandBuffers = after->commandBuffers - before->commandBuffers;
}

void engine_trace_print_kv(FILE *stream, const char *phase, const EngineTraceDelta *delta) {
    if (!stream || !phase || !delta) return;
    double idle = delta->cbWallMs - delta->encodeMs - delta->commitMs - delta->gpuMs;
    if (idle < 0.0) idle = 0.0;
    fprintf(stream,
            " | trace %s enc=%.1f commit=%.1f wait=%.1f gpu=%.1f oth=%.1f cb=%.1f host=%.1f "
            "disp=%llu setB=%llu setBy=%llu cbs=%llu",
            phase, delta->encodeMs, delta->commitMs, delta->waitMs, delta->gpuMs, idle,
            delta->cbWallMs, delta->hostMs, (unsigned long long)delta->dispatches,
            (unsigned long long)delta->setBufferCalls, (unsigned long long)delta->setBytesCalls,
            (unsigned long long)delta->commandBuffers);
}

static int core_load_vocab(EngineState *st) {
    uint8_t *data = NULL;
    size_t len = 0;
    if (engine_read_weight_asset(st->cfg.weightsDir, "vocab_decode.bin", &data, &len) != 0) {
        fprintf(stderr, "WARN: vocab_decode.bin not available; token text will be omitted\n");
        return 0;
    }
    int rc = load_vocab_mem(data, len, &st->vocab);
    free(data);
    return rc;
}

static void core_load_chat_prefixes(EngineState *st) {
    uint8_t *data = NULL;
    size_t len = 0;
    if (engine_read_weight_asset(st->cfg.weightsDir, "chat_prefixes.bin", &data, &len) != 0) return;
    if (chat_prefix_load_mem(&st->chatPrefixes, data, len) != 0) {
        fprintf(stderr, "ERROR: chat_prefixes.bin is invalid\n");
    }
    free(data);
    if (st->chatPrefixes.loaded) {
        fprintf(stderr, "  ChatPrefix: loaded %u fixed vectors\n", st->chatPrefixes.count);
    }
}

static int core_validate_ops(const EngineState *st) {
    const BackendOps *ops = st->ops;
    if (!ops || !ops->init || !ops->prefill || !ops->forward_tree) {
        fprintf(stderr, "ERROR: backend does not provide the required BackendOps\n");
        return -1;
    }
    if (st->cfg.mode > 0 && st->cfg.mode != MODE_DRAFT && !ops->supports_mtp) {
        fprintf(stderr, "ERROR: --mode=%s is not supported by this backend (no MTP)\n",
                st->cfg.modeStr ? st->cfg.modeStr : "?");
        return -1;
    }
    if (st->cfg.mode == MODE_DRAFT && !ops->supports_draft) {
        fprintf(stderr, "ERROR: --mode=draft is not supported by this backend\n");
        return -1;
    }
    if (st->cfg.prefixCacheSlots > 0 && !ops->save_prefix) {
        fprintf(stderr, "ERROR: --prefix-cache needs a backend with save/restore_prefix\n");
        return -1;
    }
    if (st->cfg.doProfile && !ops->profile) {
        fprintf(stderr, "ERROR: --profile is not supported by this backend\n");
        return -1;
    }
    if (st->cfg.serveStdio && !ops->serve_stdio) {
        fprintf(stderr, "ERROR: --serve-stdio is not supported by this backend\n");
        return -1;
    }
    if (st->cfg.temperature > 0.0f && !ops->supports_sampling &&
        st->cfg.lmHeadMode != LMHEAD_MIPS_I8) {
        fprintf(stderr, "ERROR: this backend only supports greedy decoding\n");
        return -1;
    }
    return 0;
}

static void core_normalize_config(EngineState *st) {
    EngineConfig *cfg = &st->cfg;
#if !HAS_MTP
    if (cfg->mode > 0 && cfg->mode != MODE_DRAFT) {
        cfg->mode = 0;
        cfg->modeStr = "base";
    }
#endif
    if (st->ops && !st->ops->supports_mtp && cfg->mode > 0 && cfg->mode != MODE_DRAFT) {
        cfg->mode = 0;
        cfg->modeStr = "base";
        cfg->useNgram = 0;
    }
#if !HAS_DELTANET || !ENABLE_DELTANET_WY
    cfg->useDeltaWy = 0;
#endif
#if !ENABLE_SB512_EPILOGUE
    cfg->useEpilogue = 0;
#endif
#if !ENABLE_AOT_ZERO_ULP
    cfg->useAotZeroUlp = 0;
#endif
}

int engine_state_init(EngineState *st, const EngineConfig *cfg) {
    if (!st || !cfg) return -1;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    st->ops = llm_backend_ops();
    core_normalize_config(st);
    if (core_validate_ops(st) != 0) return -1;

    uint32_t cap = st->cfg.maxCtx + 16u;
    st->liveTokens = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    st->histBuf = (uint32_t *)calloc((size_t)cap, sizeof(uint32_t));
    st->pldIdx.head = (int32_t *)malloc((size_t)PLD_HASH_SIZE * sizeof(int32_t));
    st->pldIdx.prev = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    st->pldIdx.cap = cap;
    st->sampleCandBuf = (SampleCand *)malloc((size_t)VOCAB * sizeof(SampleCand));
    if (!st->liveTokens || !st->histBuf || !st->pldIdx.head || !st->pldIdx.prev ||
        !st->sampleCandBuf) {
        fprintf(stderr, "ERROR: out of memory allocating engine state\n");
        engine_state_free(st);
        return -1;
    }
    if (core_load_vocab(st) != 0) {
        fprintf(stderr, "ERROR: invalid vocab_decode.bin\n");
        engine_state_free(st);
        return -1;
    }
    core_load_chat_prefixes(st);
    prefix_cache_init(st, st->cfg.prefixCacheSlots);
    st->rngState = st->cfg.hasSeed ? st->cfg.seed : core_random_seed();

    if (st->ops->init(st, &st->cfg) != 0) {
        fprintf(stderr, "ERROR: backend initialization failed\n");
        engine_state_free(st);
        return -1;
    }
    if (st->ops->load_weights && st->ops->load_weights(st) != 0) {
        fprintf(stderr, "ERROR: backend weight load failed\n");
        engine_state_free(st);
        return -1;
    }
    if (st->ops->alloc && st->ops->alloc(st) != 0) {
        fprintf(stderr, "ERROR: backend allocation failed\n");
        engine_state_free(st);
        return -1;
    }
    if (st->cfg.doTrace && st->ops->trace_reset) st->ops->trace_reset(st);
    return 0;
}

void engine_state_free(EngineState *st) {
    if (!st) return;
    prefix_cache_free(st);
    if (st->ops && st->ops->shutdown) st->ops->shutdown(st);
    free(st->liveTokens);
    free(st->histBuf);
    free(st->pldIdx.head);
    free(st->pldIdx.prev);
    free(st->sampleCandBuf);
    free(st->vocab.offsets);
    free(st->vocab.blob);
    chat_prefix_free(&st->chatPrefixes);
    memset(st, 0, sizeof(*st));
}

int engine_detect_chat_prefix_len(const EngineState *st, const uint32_t *promptIds,
                                  uint32_t promptLen) {
    if (!st->bpeLoaded) return 0u;
    const ChatPrefixEntry *entry = NULL;
    uint32_t plen = chat_prefix_longest_match(&st->chatPrefixes, promptIds, promptLen, &entry);
    (void)entry;
    if (plen >= 16u && plen < promptLen) return plen;
    for (int e = 0; e < 3; e++) {
        uint32_t elen = st->effortVecLen[e];
        if (elen >= 16u && elen < promptLen &&
            memcmp(promptIds, st->effortVec[e], (size_t)elen * sizeof(uint32_t)) == 0) {
            return elen;
        }
    }
    return 0u;
}

void engine_warmup_gpu(EngineState *st) {
    if (st->ops->reset_state) st->ops->reset_state(st);
    uint32_t wTok = 0u, wOut = 0u;
    uint32_t wSlots[MAX_B];
    for (int i = 0; i < MAX_B; i++) wSlots[i] = (uint32_t)(i + 1);
    int32_t parent[MAX_B] = { -1 };
    uint32_t depth[MAX_B] = { 0 }, ancMask[MAX_B] = { 1 };
    TreeRequest req;
    memset(&req, 0, sizeof(req));
    req.source = TREE_SOURCE_MANUAL;
    req.inBatch = &wTok;
    req.parent = parent;
    req.depth = depth;
    req.ancMask = ancMask;
    req.B = 1u;
    req.activeSlot = 0;
    req.activeMSlot = 0;
    req.workSlots = wSlots;
    req.doLmHead = 1;
    req.useExactLm = use_exact_lm_for_req(&st->cfg, 0);
    TreeResult out;
    memset(&out, 0, sizeof(out));
    if (st->ops->forward_tree(st, &req, &out) == 0) wOut = out.outT[0];
    (void)wOut;
    st->liveLen = 0u;
}

int engine_prefill_prefix(EngineState *st, const uint32_t *tokens, uint32_t len,
                          int *outActiveSlot, int *outActiveMSlot, float *outLastH) {
    if (len == 0u) return 0;
    if (st->ops->reset_state) st->ops->reset_state(st);
    PrefillRequest req;
    memset(&req, 0, sizeof(req));
    req.tokens = tokens;
    req.startPos = 0u;
    req.endPos = len;
    req.matchLen = 0u;
    req.fullLen = len;
    req.activeSlot = 0;
    req.activeMSlot = 0;
    req.doLmHeadAtEnd = 0;
    req.useExactLm = 1;
    PrefillResult out;
    memset(&out, 0, sizeof(out));
    if (st->ops->prefill(st, &req, &out) != 0) return -1;
    if (outActiveSlot) *outActiveSlot = out.activeSlot;
    if (outActiveMSlot) *outActiveMSlot = out.activeMSlot;
    if (outLastH) memcpy(outLastH, out.lastH, HIDDEN * sizeof(float));
    return 0;
}

void engine_prewarm_efforts(EngineState *st) {
    PrefixCache *pc = &st->prefixCache;
    if (!st->bpeLoaded || !pc->slots || pc->maxSlots <= 0) return;
    if (st->cfg.prewarmEffort == PREWARM_OFF) return;
    if (st->cfg.prewarmEffort == PREWARM_LAZY) {
        pc->prewarmedEfforts = 0;
        pc->prewarmedPrefixes = 0;
        fprintf(stderr, "  PrefixCache: lazy mode enabled (on-demand chat-prefix caching | "
                        "slots=%d | fixed=%u | RSS=%.2f GB)\n",
                pc->maxSlots, st->chatPrefixes.count, get_rss_gb());
        fflush(stderr);
        return;
    }
    double t0 = now_ms();
    int baked = 0;
    int limit = pc->maxSlots;
    if (st->chatPrefixes.loaded) {
        for (uint32_t i = 0; i < st->chatPrefixes.count && baked < limit; i++) {
            const ChatPrefixEntry *entry = &st->chatPrefixes.entries[i];
            if (!(entry->flags & CHAT_PREFIX_FLAG_PREWARM)) continue;
            if (entry->len < 16u || entry->len >= st->cfg.maxCtx) continue;
            int activeSlot = 0, activeMSlot = 0;
            float lastH[HIDDEN];
            if (engine_prefill_prefix(st, entry->ids, entry->len, &activeSlot, &activeMSlot,
                                      lastH) != 0) {
                continue;
            }
            prefix_cache_save(st, entry->ids, entry->len, activeSlot, activeMSlot, lastH, 1);
            baked++;
        }
    }
    if (baked == 0) {
        int toBake = 3;
        if (toBake > limit) toBake = limit;
        for (int e = 0; e < toBake; e++) {
            uint32_t len = st->effortVecLen[e];
            if (len < 2u) continue;
            int activeSlot = 0, activeMSlot = 0;
            float lastH[HIDDEN];
            if (engine_prefill_prefix(st, st->effortVec[e], len, &activeSlot, &activeMSlot,
                                      lastH) != 0) {
                continue;
            }
            prefix_cache_save(st, st->effortVec[e], len, activeSlot, activeMSlot, lastH, 1);
            baked++;
        }
    }
    pc->prewarmedEfforts = baked;
    pc->prewarmedPrefixes = baked;
    st->liveLen = 0u;
    fprintf(stderr, "  PrefixCache: prewarmed %d fixed chat prefixes in %.1f ms | slots=%d | "
                    "fixed=%u | RSS=%.2f GB\n",
            baked, now_ms() - t0, pc->maxSlots, st->chatPrefixes.count, get_rss_gb());
    fflush(stderr);
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif


/* === engine/core/engine_generate.c === */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int core_is_stop_token(uint32_t tid, const uint32_t *stops, int nStops) {
    for (int i = 0; i < nStops; i++) {
        if (stops[i] == tid) return 1;
    }
    return 0;
}

#if HAS_MTP
static float core_mtp_margin_to_prob(float margin, float temp) {
    float eff = margin / ((temp > 1.0f) ? temp : 1.0f);
    float z = 0.85f * eff - 0.85f;
    if (z > 12.0f) return 0.95f;
    if (z < -12.0f) return 0.0f;
    return 0.95f / (1.0f + expf(-z));
}

static int core_adaptive_select_depth(const Top2Host *mT2, int probeD, float sampleTemp,
                                      double rateTokPerMs, uint32_t *outSaveTarget) {
    static const double kVerMs[5] = { 0.0, 58.82, 64.00, 64.44, 64.89 };
    const double kComMs = 1.52;
    double p[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < probeD && k < 3; k++) {
        p[k] = (double)core_mtp_margin_to_prob(mT2[k].val1 - mT2[k].val2, sampleTemp);
    }
    int bestD = 0;
    double bestJ = -1e18;
    uint32_t bestTarget = 0u;
    double prod = 1.0, eTok = 1.0;
    for (int d = 0; d <= probeD && d <= 3; d++) {
        if (d > 0) {
            prod *= p[d - 1];
            eTok += prod;
        }
        uint32_t modeK = 0u;
        double bestPk = -1.0, pref = 1.0;
        for (int k = 0; k <= d; k++) {
            double pk = (k < d) ? (pref * (1.0 - p[k])) : pref;
            if (pk > bestPk) {
                bestPk = pk;
                modeK = (uint32_t)k;
            }
            if (k < d) pref *= p[k];
        }
        double pCom = (d == 0) ? 0.0 : (1.0 - bestPk);
        double costMs = kVerMs[d + 1] + pCom * kComMs;
        double J = eTok - rateTokPerMs * costMs;
        if (J > bestJ) {
            bestJ = J;
            bestD = d;
            bestTarget = modeK;
        }
    }
    if (outSaveTarget) *outSaveTarget = bestTarget;
    return bestD;
}
#endif

static void core_fill_linear_tree(uint32_t *inBatch, int32_t *parent, uint32_t *depth,
                                  uint32_t *ancMask, const uint32_t *tokens, uint32_t count,
                                  uint32_t *Bout) {
    for (uint32_t k = 0; k < count; k++) {
        inBatch[1 + k] = tokens[k];
        parent[1 + k] = (int32_t)k;
        depth[1 + k] = 1u + k;
        ancMask[1 + k] = (1u << (2u + k)) - 1u;
    }
    *Bout = 1u + count;
}

#if HAS_MTP
/* Hybrid tree: one MTP chain plus one PLD/NGram chain sharing the root (and
 * merging their common prefix). Node 0 is the current token and is filled by
 * the caller; indices 1..mtpCount are the MTP chain, the remaining ones the
 * PLD branch. Every node keeps a valid parent/depth/ancMask triple so the
 * existing exact tree verification can be reused unchanged. */
static uint32_t core_fill_hybrid_tree(uint32_t *inBatch, int32_t *parent, uint32_t *depth,
                                      uint32_t *ancMask, const uint32_t *mtpToks, int mtpCount,
                                      const uint32_t *pldToks, int pldCount, int *outHasBranch,
                                      uint32_t *outPldStart) {
    uint32_t n = 1u;
    for (int k = 0; k < mtpCount; k++) {
        inBatch[n] = mtpToks[k];
        parent[n] = (int32_t)k;
        depth[n] = 1u + (uint32_t)k;
        ancMask[n] = (1u << (2u + (uint32_t)k)) - 1u;
        n++;
    }
    int cp = 0;
    while (cp < pldCount && cp < mtpCount && pldToks[cp] == mtpToks[cp]) cp++;
    if (outPldStart) *outPldStart = n;
    int hasBranch = (cp < pldCount && cp < mtpCount) ? 1 : 0;
    for (int k = cp; k < pldCount; k++) {
        uint32_t idx = n;
        int32_t par = (k == cp) ? ((cp == 0) ? 0 : (int32_t)cp) : (int32_t)(idx - 1u);
        inBatch[idx] = pldToks[k];
        parent[idx] = par;
        depth[idx] = 1u + (uint32_t)k;
        ancMask[idx] = ancMask[par] | (1u << idx);
        n++;
    }
    if (outHasBranch) *outHasBranch = hasBranch;
    return n;
}
#endif

GenerateResult engine_generate(EngineState *st, const GenerateRequest *req) {
    GenerateResult res;
    memset(&res, 0, sizeof(res));
    res.finishReason = "length";
    res.cacheMode = "none";
    int traceEnabled = st->cfg.doTrace;
    if (traceEnabled) {
        memset(&st->trace, 0, sizeof(st->trace));
        if (st->ops->trace_reset) st->ops->trace_reset(st);
    }

    uint32_t maxCtx = st->cfg.maxCtx;
    uint32_t *hist = st->histBuf;
    int activeSlot = 0, activeMSlot = 0, hLen = 0;
    uint64_t rngState = req->rngState;
    int useExactLm = use_exact_lm_for_req(&st->cfg, req->doSample);
    double tPref0 = now_ms();
    float prevLastH[HIDDEN];
    uint32_t matchLen = 0u;

    int liveHit = (st->cfg.prefixCacheSlots > 0 && st->liveLen > 0u &&
                   st->liveLen < req->promptLen &&
                   memcmp(req->promptIds, st->liveTokens,
                          (size_t)st->liveLen * sizeof(uint32_t)) == 0);
    int snapIdx = prefix_cache_find_best(st, req->promptIds, req->promptLen);
    uint32_t snapLen = (snapIdx >= 0) ? st->prefixCache.slots[snapIdx].len : 0u;

    if (liveHit && st->liveLen >= snapLen) {
        matchLen = st->liveLen;
        activeSlot = st->liveSlot;
        activeMSlot = st->liveMSlot;
        memcpy(prevLastH, st->liveLastH, HIDDEN * sizeof(float));
        res.cacheMode = "live";
        st->prefixCache.hitsLive++;
    } else if (snapIdx >= 0) {
        matchLen = snapLen;
        prefix_cache_restore(st, snapIdx, prevLastH);
        activeSlot = 0;
        activeMSlot = 0;
        res.cacheMode = "snapshot";
        st->prefixCache.hitsSnapshot++;
    } else {
        if (st->ops->reset_state) st->ops->reset_state(st);
        matchLen = 0u;
        activeSlot = 0;
        activeMSlot = 0;
        res.cacheMode = "none";
        st->prefixCache.misses++;
    }
    res.cachedPrefixTokens = matchLen;

    for (uint32_t i = 0; i < req->promptLen && (uint32_t)hLen < maxCtx; i++) {
        hist[hLen++] = req->promptIds[i];
    }
    pld_reset(&st->pldIdx);
    pld_push_range(&st->pldIdx, hist, 0, hLen);

    uint32_t newLen = req->promptLen - matchLen;
    uint32_t splitSaveLen = 0u;
    int splitPinned = 0;
    if (st->prefixCache.maxSlots > 0) {
        if (req->cachePrefixLen >= 16u && req->cachePrefixLen > matchLen &&
            req->cachePrefixLen < req->promptLen && (req->promptLen - req->cachePrefixLen) >= 9u) {
            splitSaveLen = req->cachePrefixLen;
            splitPinned = 1;
        } else if (matchLen == 0u && st->cfg.prewarmEffort == PREWARM_LAZY) {
            uint32_t eLen = engine_detect_chat_prefix_len(st, req->promptIds, req->promptLen);
            if (eLen >= 16u && (req->promptLen - eLen) >= 9u) {
                splitSaveLen = eLen;
                splitPinned = 1;
            }
        }
    }

    uint32_t segStart = matchLen;
    float midLastH[HIDDEN];
    int haveMidLastH = 0;
    PrefillResult preOut;
    memset(&preOut, 0, sizeof(preOut));
    preOut.activeSlot = activeSlot;
    preOut.activeMSlot = activeMSlot;

    if (splitSaveLen > 0u) {
        PrefillRequest pr;
        memset(&pr, 0, sizeof(pr));
        pr.tokens = req->promptIds;
        pr.startPos = segStart;
        pr.endPos = splitSaveLen;
        pr.matchLen = matchLen;
        pr.fullLen = req->promptLen;
        pr.activeSlot = activeSlot;
        pr.activeMSlot = activeMSlot;
        pr.doLmHeadAtEnd = 0;
        pr.useExactLm = useExactLm;
        pr.prevLastH = (matchLen > 0u) ? prevLastH : NULL;
        PrefillResult mid;
        memset(&mid, 0, sizeof(mid));
        if (st->ops->prefill(st, &pr, &mid) != 0) {
            res.finishReason = "error";
            res.rngState = rngState;
            return res;
        }
        activeSlot = mid.activeSlot;
        activeMSlot = mid.activeMSlot;
        memcpy(midLastH, mid.lastH, HIDDEN * sizeof(float));
        haveMidLastH = 1;
        prefix_cache_save(st, req->promptIds, splitSaveLen, activeSlot, activeMSlot, mid.lastH,
                          splitPinned);
        segStart = splitSaveLen;
    }

    PrefillRequest full;
    memset(&full, 0, sizeof(full));
    full.tokens = req->promptIds;
    full.startPos = segStart;
    full.endPos = req->promptLen;
    full.matchLen = matchLen;
    full.fullLen = req->promptLen;
    full.activeSlot = activeSlot;
    full.activeMSlot = activeMSlot;
    full.doLmHeadAtEnd = 1;
    full.useExactLm = useExactLm;
    if (haveMidLastH) {
        full.prevLastH = midLastH;
    } else if (matchLen > 0u) {
        full.prevLastH = prevLastH;
    } else {
        full.prevLastH = NULL;
    }
    if (st->ops->prefill(st, &full, &preOut) != 0) {
        res.finishReason = "error";
        res.rngState = rngState;
        return res;
    }
    activeSlot = preOut.activeSlot;
    activeMSlot = preOut.activeMSlot;
    uint32_t lastPred = preOut.predTok;
    if (req->doSample && useExactLm && preOut.logitsValid) {
        lastPred = sample_from_logits(preOut.logits, VOCAB, req->temperature, req->topP,
                                      req->topK, &rngState, st->sampleCandBuf);
    }
    float lastH64[HIDDEN];
    memcpy(lastH64, preOut.lastH, HIDDEN * sizeof(float));
    res.prefillMs = now_ms() - tPref0;
    if (traceEnabled) {
        res.tracePrefill = st->trace;
        res.tracePrefill.hostMs = res.prefillMs - res.tracePrefill.cbWallMs;
        memset(&st->trace, 0, sizeof(st->trace));
        if (st->ops->trace_reset) st->ops->trace_reset(st);
    }

    int stopped = 0;
    if (core_is_stop_token(lastPred, req->stopTokens, req->numStopTokens)) {
        stopped = 1;
        res.finishReason = "stop";
    } else {
        if (req->outTokens) req->outTokens[res.numGenerated] = lastPred;
        if (req->onToken) req->onToken(lastPred, req->onTokenUser);
        res.numGenerated++;
        if ((uint32_t)hLen < maxCtx) {
            hist[hLen++] = lastPred;
            pld_push_range(&st->pldIdx, hist, hLen - 1, hLen);
        }
    }

    if (req->promptLen <= maxCtx) {
        memcpy(st->liveTokens, req->promptIds, (size_t)req->promptLen * sizeof(uint32_t));
        st->liveLen = req->promptLen;
        st->liveSlot = activeSlot;
        st->liveMSlot = activeMSlot;
        memcpy(st->liveLastH, lastH64, HIDDEN * sizeof(float));
    } else {
        st->liveLen = 0u;
    }
    if (st->prefixCache.maxSlots > 0 && req->promptLen >= 16u && newLen >= 8u) {
        prefix_cache_save(st, req->promptIds, req->promptLen, activeSlot, activeMSlot, lastH64, 0);
    }
    if (st->cfg.mode == MODE_DRAFT && st->ops->draft_prefill && !stopped &&
        req->promptLen > 0u) {
        if (st->ops->draft_prefill(st, req->promptIds, req->promptLen) != 0) {
            fprintf(stderr, "ERROR: draft model prefill failed\n");
            res.finishReason = "error";
            res.rngState = rngState;
            return res;
        }
    }

    uint32_t curTok = lastPred;
    uint32_t curPos = req->promptLen;
    if (traceEnabled) {
        memset(&st->trace, 0, sizeof(st->trace));
        if (st->ops->trace_reset) st->ops->trace_reset(st);
    }
    double tDec0 = now_ms();
    int autoMtpD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 0;
    double adaptRateEma = 0.0255;
    int specAbort = 0;

    while (!stopped && res.numGenerated < req->maxTokens && curPos + 8u < maxCtx) {
        int rem = req->maxTokens - res.numGenerated - 1;
        int ctxRem = (int)(maxCtx - 8u - curPos) - 1;
        if (ctxRem < rem) rem = ctxRem;
        if (rem < 0) rem = 0;

        uint32_t inBatch[MAX_B];
        int32_t parent[MAX_B];
        uint32_t depth[MAX_B];
        uint32_t ancMask[MAX_B];
        uint32_t B = 1u;
        int usedNg = 0, usedDraft = 0, usedHybrid = 0, isTree = 0, draftD = 0;
        int hybridHasBranch = 0;
        uint32_t hybridPldStart = 0xFFFFFFFFu;
        uint32_t hybridChainLen = 0u;
        double tStep0 = now_ms();
        inBatch[0] = curTok;
        parent[0] = -1;
        depth[0] = 0u;
        ancMask[0] = 1u;
        for (int i = 1; i < MAX_B; i++) {
            parent[i] = -1;
            depth[i] = 0;
            ancMask[i] = 1u;
            inBatch[i] = 0;
        }

        uint32_t wSlots[MAX_B];
        int wi = 0;
        for (int s = 0; s < RING_SLOTS && wi < MAX_B; s++) {
            if (s != activeSlot) wSlots[wi++] = (uint32_t)s;
        }
        uint32_t outT[MAX_B] = { 0 };
        uint32_t savedTarget = 0xFFFFFFFFu;
        int fusedRan = 0;
        const float *verifyLogits = NULL;
        int verifyLogitsValid = 0;
        const float *verifyHidden = NULL;
        int maxAllowedD = (MAX_B > 1) ? (MAX_B - 1) : 0;
        if (maxAllowedD > rem) maxAllowedD = rem;
        if (st->cfg.specAbort && !specAbort && res.verSteps >= 6) {
            int prop = res.ngProp + res.draftProp;
            int accTot = res.ngAcc + res.draftAcc;
            if (prop >= 12 && accTot * 2 < prop) specAbort = 1;
        }
        if (specAbort) maxAllowedD = 0;

        if (st->cfg.useNgram && st->cfg.mode != MODE_HYBRID &&
            (st->cfg.mode > 0 || !HAS_MTP) && maxAllowedD > 0) {
            int maxNg = st->cfg.pldMaxD;
            if (maxNg <= 0 || maxNg > maxAllowedD) maxNg = maxAllowedD;
            uint32_t ngDraft[MAX_B];
            int matchN = 0;
            int ngCnt = pld_lookup(&st->pldIdx, hist, hLen, ngDraft, maxNg, st->cfg.pldMinN,
                                   HAS_MTP ? 1 : 0, &matchN);
            if (ngCnt > 0) {
                usedNg = 1;
                res.ngProp += ngCnt;
                core_fill_linear_tree(inBatch, parent, depth, ancMask, ngDraft, (uint32_t)ngCnt,
                                      &B);
                savedTarget = (uint32_t)ngCnt;
            }
        }

#if HAS_MTP
        if (!usedNg && st->cfg.mode == MODE_HYBRID && st->ops->mtp_draft &&
            maxAllowedD > 0) {
            int dM = st->cfg.hybridMtpD > 0 ? st->cfg.hybridMtpD : 3;
            int dP = st->cfg.hybridPldD > 0 ? st->cfg.hybridPldD : 3;
            if (dM > maxAllowedD) dM = maxAllowedD;
            if (dP > maxAllowedD) dP = maxAllowedD;
            if (1 + dM + dP > MAX_B) dP = MAX_B - 1 - dM;
            if (dP < 0) dP = 0;
            if (1 + dM + dP > MAX_B) dM = MAX_B - 1 - dP;
            uint32_t pldDraft[MAX_B];
            int pldCnt = 0;
            int pldMatchN = 0;
            if (st->cfg.useNgram && dP > 0) {
                int maxNg = st->cfg.pldMaxD;
                if (maxNg <= 0 || maxNg > dP) maxNg = dP;
                pldCnt = pld_lookup(&st->pldIdx, hist, hLen, pldDraft, maxNg,
                                    st->cfg.pldMinN, 1, &pldMatchN);
                if (pldCnt < 0) pldCnt = 0;
            }
            if (st->cfg.hybridPldStrong > 0 && pldCnt > 0 &&
                pldMatchN >= st->cfg.hybridPldStrong) {
                dM = 0; /* strong PLD repetition: the MTP branch cannot add value */
            }
            uint32_t mtpDraft[MAX_B];
            int mtpCnt = 0;
            if (dM > 0) {
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = (uint32_t)dM;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP hybrid draft failed\n");
                    res.finishReason = "error";
                    break;
                }
                res.mtpMs += now_ms() - tm0;
                mtpCnt = (int)dres.count;
                if (mtpCnt > dM) mtpCnt = dM;
                if (mtpCnt < 0) mtpCnt = 0;
                for (int k = 0; k < mtpCnt; k++) mtpDraft[k] = dres.tokens[k];
            }
            if (pldCnt > 0 || mtpCnt > 0) {
                usedHybrid = 1;
                if (1 + mtpCnt + pldCnt > MAX_B) pldCnt = MAX_B - 1 - mtpCnt;
                B = core_fill_hybrid_tree(inBatch, parent, depth, ancMask, mtpDraft, mtpCnt,
                                          pldDraft, pldCnt, &hybridHasBranch, &hybridPldStart);
                hybridChainLen = B - 1u;
                savedTarget = hybridHasBranch ? 0u : hybridChainLen;
                res.ngProp += pldCnt;
                res.draftProp += mtpCnt;
                draftD = mtpCnt;
            }
        }
#endif

        if (!usedNg && !usedHybrid && st->cfg.mode == MODE_DRAFT && st->ops->draft_propose &&
            maxAllowedD > 0) {
            int d = (st->cfg.draftDepth > 0) ? st->cfg.draftDepth : 3;
            if (d > maxAllowedD) d = maxAllowedD;
            double tm0 = now_ms();
            uint32_t dToks[MAX_B];
            int got = st->ops->draft_propose(st, curTok, curPos, (uint32_t)d, dToks);
            res.mtpMs += (now_ms() - tm0);
            if (got > 0) {
                if (got > maxAllowedD) got = maxAllowedD;
                usedDraft = 1;
                draftD = got;
                core_fill_linear_tree(inBatch, parent, depth, ancMask, dToks, (uint32_t)got, &B);
                savedTarget = (uint32_t)got;
                res.draftProp += got;
            }
        }

#if HAS_MTP
        if (!usedNg && !usedDraft && !usedHybrid && st->cfg.mode > 0 &&
            st->cfg.mode != MODE_DRAFT && st->cfg.mode != MODE_HYBRID && maxAllowedD > 0) {
            int mode = st->cfg.mode;
            if (mode == 1 || mode == 2 || mode == 6) {
                int d = (mode == 1) ? 3 : ((mode == 2) ? 4 : autoMtpD);
                if (d > maxAllowedD) d = maxAllowedD;
                draftD = d;
                B = (uint32_t)(1 + d);
                savedTarget = (uint32_t)d;
                res.draftProp += d;
                TreeRequest tr;
                memset(&tr, 0, sizeof(tr));
                tr.source = TREE_SOURCE_MTP_LINEAR;
                tr.B = (uint32_t)d;
                tr.curTok = curTok;
                tr.curPos = curPos;
                tr.mtpDepth = (uint32_t)d;
                tr.activeSlot = activeSlot;
                tr.activeMSlot = activeMSlot;
                tr.workSlots = wSlots;
                tr.doLmHead = 1;
                tr.useExactLm = useExactLm;
                tr.mSaveTarget = savedTarget;
                tr.lastH = lastH64;
                TreeResult tout;
                memset(&tout, 0, sizeof(tout));
                double tm0 = now_ms();
                if (st->ops->forward_tree(st, &tr, &tout) != 0) {
                    fprintf(stderr, "ERROR: MTP fused verify failed\n");
                    res.finishReason = "error";
                    break;
                }
                res.verMs += now_ms() - tm0;
                res.verSteps++;
                fusedRan = 1;
                B = tout.B;
                for (uint32_t b = 0; b < B && b < MAX_B; b++) {
                    inBatch[b] = tout.inBatch[b];
                    parent[b] = tout.parent[b];
                    depth[b] = tout.depth[b];
                    ancMask[b] = tout.ancMask[b];
                    outT[b] = tout.outT[b];
                }
                verifyLogits = tout.logits;
                verifyLogitsValid = tout.logitsValid;
                verifyHidden = tout.hidden;
            } else if (mode == 3) {
                int probeD = (st->cfg.adaptMaxD < maxAllowedD) ? st->cfg.adaptMaxD : maxAllowedD;
                if (probeD > 3) probeD = 3;
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = (uint32_t)probeD;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP probe failed\n");
                    res.finishReason = "error";
                    break;
                }
                int d = core_adaptive_select_depth(dres.top2, probeD,
                                                   req->doSample ? req->temperature : 0.0f,
                                                   adaptRateEma, &savedTarget);
                if (d > maxAllowedD) d = maxAllowedD;
                draftD = d;
                core_fill_linear_tree(inBatch, parent, depth, ancMask, dres.tokens,
                                      (uint32_t)d, &B);
                res.draftProp += d;
                res.mtpMs += now_ms() - tm0;
            } else if (mode == 4 && maxAllowedD >= 5) {
                isTree = 1;
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = 5u;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft == NULL) {
                    fprintf(stderr, "ERROR: mode=tree6 requires mtp_draft\n");
                    res.finishReason = "error";
                    break;
                }
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP tree6 draft failed\n");
                    res.finishReason = "error";
                    break;
                }
                inBatch[1] = dres.tokens[0]; parent[1] = 0; depth[1] = 1; ancMask[1] = 0x03u;
                inBatch[2] = dres.tokens[2]; parent[2] = 1; depth[2] = 2; ancMask[2] = 0x07u;
                inBatch[3] = dres.tokens[4]; parent[3] = 2; depth[3] = 3; ancMask[3] = 0x0Fu;
                inBatch[4] = dres.tokens[1]; parent[4] = 0; depth[4] = 1; ancMask[4] = 0x11u;
                inBatch[5] = dres.tokens[3]; parent[5] = 4; depth[5] = 2; ancMask[5] = 0x31u;
                B = 6u;
                res.draftProp += 5;
                res.mtpMs += now_ms() - tm0;
            } else if (mode == 5 && maxAllowedD >= 7) {
                isTree = 1;
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = 7u;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft == NULL) {
                    fprintf(stderr, "ERROR: mode=tree8 requires mtp_draft\n");
                    res.finishReason = "error";
                    break;
                }
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP tree8 draft failed\n");
                    res.finishReason = "error";
                    break;
                }
                inBatch[1] = dres.tokens[0]; parent[1] = 0; depth[1] = 1; ancMask[1] = 0x03u;
                inBatch[2] = dres.tokens[2]; parent[2] = 1; depth[2] = 2; ancMask[2] = 0x07u;
                inBatch[3] = dres.tokens[4]; parent[3] = 2; depth[3] = 3; ancMask[3] = 0x0Fu;
                inBatch[4] = dres.tokens[6]; parent[4] = 3; depth[4] = 4; ancMask[4] = 0x1Fu;
                inBatch[5] = dres.tokens[1]; parent[5] = 0; depth[5] = 1; ancMask[5] = 0x21u;
                inBatch[6] = dres.tokens[3]; parent[6] = 5; depth[6] = 2; ancMask[6] = 0x61u;
                inBatch[7] = dres.tokens[5]; parent[7] = 6; depth[7] = 3; ancMask[7] = 0xE1u;
                B = 8u;
                res.draftProp += 7;
                res.mtpMs += now_ms() - tm0;
            } else {
                int d = (maxAllowedD > 3) ? 3 : maxAllowedD;
                draftD = d;
                B = (uint32_t)(1 + d);
                savedTarget = (uint32_t)d;
                res.draftProp += d;
                TreeRequest tr;
                memset(&tr, 0, sizeof(tr));
                tr.source = TREE_SOURCE_MTP_LINEAR;
                tr.B = (uint32_t)d;
                tr.curTok = curTok;
                tr.curPos = curPos;
                tr.mtpDepth = (uint32_t)d;
                tr.activeSlot = activeSlot;
                tr.activeMSlot = activeMSlot;
                tr.workSlots = wSlots;
                tr.doLmHead = 1;
                tr.useExactLm = useExactLm;
                tr.mSaveTarget = savedTarget;
                tr.lastH = lastH64;
                TreeResult tout;
                memset(&tout, 0, sizeof(tout));
                double tm0 = now_ms();
                if (st->ops->forward_tree(st, &tr, &tout) != 0) {
                    fprintf(stderr, "ERROR: MTP verify failed\n");
                    res.finishReason = "error";
                    break;
                }
                res.verMs += now_ms() - tm0;
                res.verSteps++;
                fusedRan = 1;
                B = tout.B;
                for (uint32_t b = 0; b < B && b < MAX_B; b++) {
                    inBatch[b] = tout.inBatch[b];
                    parent[b] = tout.parent[b];
                    depth[b] = tout.depth[b];
                    ancMask[b] = tout.ancMask[b];
                    outT[b] = tout.outT[b];
                }
                verifyLogits = tout.logits;
                verifyLogitsValid = tout.logitsValid;
                verifyHidden = tout.hidden;
            }
        }
#endif

        if (usedHybrid && hybridHasBranch) isTree = 1;

        TreeResult vout;
        memset(&vout, 0, sizeof(vout));
        if (!fusedRan) {
            TreeRequest tr;
            memset(&tr, 0, sizeof(tr));
            tr.source = TREE_SOURCE_MANUAL;
            tr.inBatch = inBatch;
            tr.parent = parent;
            tr.depth = depth;
            tr.ancMask = ancMask;
            tr.B = B;
            tr.curTok = curTok;
            tr.curPos = curPos;
            tr.activeSlot = activeSlot;
            tr.activeMSlot = activeMSlot;
            tr.workSlots = wSlots;
            tr.doLmHead = 1;
            tr.useExactLm = useExactLm;
            tr.mSaveTarget = savedTarget;
            double tv0 = now_ms();
            if (st->ops->forward_tree(st, &tr, &vout) != 0) {
                fprintf(stderr, "ERROR: verify forward failed\n");
                res.finishReason = "error";
                break;
            }
            res.verMs += now_ms() - tv0;
            res.verSteps++;
            for (uint32_t b = 0; b < B && b < MAX_B; b++) outT[b] = vout.outT[b];
        } else {
            vout.logits = verifyLogits;
            vout.logitsValid = verifyLogitsValid;
            vout.hidden = verifyHidden;
        }

        uint32_t path[MAX_B];
        int pathLen = 1;
        path[0] = 0u;
        uint32_t curNode = 0u;
        uint32_t bonusTok = 0u;
        const float *exactLogits = vout.logitsValid ? vout.logits : NULL;
        for (;;) {
            uint32_t pred = (req->doSample && useExactLm && exactLogits)
                                ? sample_from_logits(exactLogits + (size_t)curNode * VOCAB, VOCAB,
                                                     req->temperature, req->topP, req->topK,
                                                     &rngState, st->sampleCandBuf)
                                : outT[curNode];
            int nextN = -1;
            for (uint32_t c = curNode + 1u; c < B; c++) {
                if (parent[c] == (int32_t)curNode && inBatch[c] == pred) {
                    nextN = (int)c;
                    break;
                }
            }
            if (nextN < 0) {
                bonusTok = pred;
                break;
            }
            path[pathLen++] = (uint32_t)nextN;
            curNode = (uint32_t)nextN;
        }

        int acc = pathLen - 1;
        int emitAcc = acc;
        for (int k = 1; k <= acc; k++) {
            if (res.numGenerated + (k - 1) >= req->maxTokens) {
                emitAcc = k - 1;
                break;
            }
            if (core_is_stop_token(inBatch[path[k]], req->stopTokens, req->numStopTokens)) {
                emitAcc = k;
                break;
            }
        }
        if (emitAcc < acc) {
            acc = emitAcc;
            pathLen = 1 + acc;
            curNode = path[acc];
        }

        float nodeH[HIDDEN];
        if (vout.hidden) {
            memcpy(nodeH, vout.hidden + (size_t)curNode * HIDDEN, HIDDEN * sizeof(float));
        } else {
            memcpy(nodeH, lastH64, HIDDEN * sizeof(float));
        }

        int tookAlt = 0;
        if (isTree && acc > 0) {
            for (int k = 1; k <= acc; k++) {
                if (path[k] != (uint32_t)k) {
                    tookAlt = 1;
                    break;
                }
            }
        }
        if (tookAlt) {
            res.altWins++;
            CommitRequest cr;
            memset(&cr, 0, sizeof(cr));
            cr.altWon = 1;
            cr.curPos = curPos;
            cr.pathLen = pathLen;
            for (int pi = 0; pi < pathLen; pi++) cr.path[pi] = path[pi];
            if (st->ops->commit_delta) st->ops->commit_delta(st, &cr);
        }
        if (usedHybrid) {
            uint32_t lastNode = (acc > 0) ? path[acc] : 0u;
            if (acc > 0 && lastNode >= hybridPldStart) {
                res.ngAcc += acc;
            } else {
                res.draftAcc += acc;
            }
        } else if (usedNg) {
            res.ngAcc += acc;
        } else {
            res.draftAcc += acc;
            if (st->cfg.mode == 6 && draftD > 0) {
                int maxAutoD = (MAX_B > 1) ? ((MAX_B - 1 < 5) ? (MAX_B - 1) : 5) : 0;
                if (acc == draftD && autoMtpD < maxAutoD) autoMtpD++;
                else if (acc <= 1 && autoMtpD > 2) autoMtpD--;
            }
        }

        activeSlot = (int)wSlots[curNode];
        int hasBr = 0;
        for (uint32_t bi = 1; bi < B; bi++) {
            if (parent[bi] != (int32_t)(bi - 1u)) hasBr = 1;
        }
        uint32_t effSavedTarget = (st->cfg.useDeltaWy && !hasBr && savedTarget < B)
                                      ? savedTarget
                                      : ((B == 1u || hasBr) ? 0u : (B - 1u));
        int skipCommit = (B == 1u) || (!hasBr && (uint32_t)acc == effSavedTarget) ||
                         (hasBr && pathLen == 1);
        if (skipCommit) {
            activeMSlot = 1 - activeMSlot;
        } else {
            if (st->ops->commit_delta) {
                CommitRequest cr;
                memset(&cr, 0, sizeof(cr));
                cr.record = 1;
                cr.mAct = activeMSlot;
                cr.mScr = 1 - activeMSlot;
                cr.pathLen = pathLen;
                for (int pi = 0; pi < pathLen; pi++) cr.path[pi] = path[pi];
                if (st->ops->commit_delta(st, &cr) != 0) {
                    fprintf(stderr, "ERROR: DeltaNet commit failed\n");
                    res.finishReason = "error";
                    break;
                }
            }
            activeMSlot = 1 - activeMSlot;
            res.commitSteps++;
        }
        res.bHist[(B <= MAX_B) ? (B - 1u) : (MAX_B - 1u)]++;

        int prevHLen = hLen;
        for (int k = 1; k <= acc && res.numGenerated < req->maxTokens && !stopped; k++) {
            uint32_t t = inBatch[path[k]];
            if (core_is_stop_token(t, req->stopTokens, req->numStopTokens)) {
                stopped = 1;
                res.finishReason = "stop";
                break;
            }
            if (req->outTokens) req->outTokens[res.numGenerated] = t;
            if (req->onToken) req->onToken(t, req->onTokenUser);
            res.numGenerated++;
            if ((uint32_t)hLen < maxCtx) hist[hLen++] = t;
        }
        if (!stopped && res.numGenerated < req->maxTokens) {
            if (core_is_stop_token(bonusTok, req->stopTokens, req->numStopTokens)) {
                stopped = 1;
                res.finishReason = "stop";
            } else {
                if (req->outTokens) req->outTokens[res.numGenerated] = bonusTok;
                if (req->onToken) req->onToken(bonusTok, req->onTokenUser);
                res.numGenerated++;
                if ((uint32_t)hLen < maxCtx) hist[hLen++] = bonusTok;
            }
        }
        if (hLen > prevHLen) {
            pld_push_range(&st->pldIdx, hist, prevHLen, hLen);
        }
        if (st->cfg.mode == MODE_DRAFT && st->ops->draft_commit) {
            if (usedDraft) {
                st->ops->draft_commit(st, acc, curPos + (uint32_t)(1 + acc));
            } else if (!stopped && res.numGenerated < req->maxTokens && st->ops->draft_feed) {
                uint32_t feedToks[MAX_B];
                int nFeed = 0;
                for (int k = 0; k <= acc && k < MAX_B; k++) feedToks[nFeed++] = inBatch[path[k]];
                double tm0 = now_ms();
                st->ops->draft_feed(st, feedToks, (uint32_t)nFeed, curPos);
                res.mtpMs += now_ms() - tm0;
            }
        }
#if HAS_MTP
        if ((usedNg || usedHybrid) && st->cfg.mode > 0 && st->cfg.mode != MODE_DRAFT &&
            curPos >= 1u && st->ops->mtp_catchup) {
            MtpCatchupRequest mc;
            memset(&mc, 0, sizeof(mc));
            mc.startPos = curPos - 1u;
            mc.curPos = curPos;
            mc.acc = acc;
            mc.pathLen = pathLen;
            for (uint32_t b = 0; b < B && b < MAX_B; b++) mc.inBatch[b] = inBatch[b];
            for (int pi = 0; pi < pathLen; pi++) mc.path[pi] = path[pi];
            memcpy(mc.lastH, lastH64, HIDDEN * sizeof(float));
            if (st->ops->mtp_catchup(st, &mc) != 0) {
                fprintf(stderr, "WARN: MTP KV catchup failed\n");
            }
        }
#endif
        double stepMs = now_ms() - tStep0;
        if (stepMs > 1.0) {
            adaptRateEma = 0.90 * adaptRateEma + 0.10 * ((double)(1 + acc) / stepMs);
        }
        memcpy(lastH64, nodeH, HIDDEN * sizeof(float));

        if (curPos + (uint32_t)(1 + acc) <= maxCtx) {
            for (int k = 0; k <= acc; k++) {
                st->liveTokens[curPos + (uint32_t)k] = inBatch[path[k]];
            }
            st->liveLen = curPos + (uint32_t)(1 + acc);
            st->liveSlot = activeSlot;
            st->liveMSlot = activeMSlot;
            memcpy(st->liveLastH, lastH64, HIDDEN * sizeof(float));
        } else {
            st->liveLen = 0u;
        }
        curTok = bonusTok;
        curPos += (uint32_t)(1 + acc);
    }

    if (st->ops->commit_delta) {
        CommitRequest cr;
        memset(&cr, 0, sizeof(cr));
        cr.flush = 1;
        st->ops->commit_delta(st, &cr);
    }
    res.decodeMs = now_ms() - tDec0;
    if (traceEnabled) {
        res.traceDecode = st->trace;
        res.traceDecode.hostMs = res.decodeMs - res.traceDecode.cbWallMs;
        res.hasTrace = 1;
    }
    res.rngState = rngState;
    return res;
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif


/* === engine/core/main.c === */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include <ctype.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *core_lmhead_mode_name(int mode) {
    if (mode == LMHEAD_EXACT_I8) return "exact_i8";
    if (mode == LMHEAD_AUTO) return "auto";
    return "mips_i8";
}

/* Parses "a,b,c" token ids; every id must be < VOCAB. */
static long core_parse_token_csv(const char *flag, const char *csv, uint32_t *out,
                                 uint32_t maxCount) {
    uint32_t n = 0;
    const char *p = csv;
    while (*p) {
        while (*p == ' ') p++;
        if (!isdigit((unsigned char)*p)) {
            fprintf(stderr, "ERROR: %s: expected a token id at '%.16s'\n", flag, p);
            return -1;
        }
        char *end = NULL;
        errno = 0;
        unsigned long v = strtoul(p, &end, 10);
        if (errno != 0 || v >= VOCAB) {
            fprintf(stderr, "ERROR: %s: token id %.16s is out of range (VOCAB=%u)\n", flag, p,
                    (unsigned)VOCAB);
            return -1;
        }
        if (n == maxCount) {
            fprintf(stderr, "ERROR: %s: more than %u ids\n", flag, maxCount);
            return -1;
        }
        out[n++] = (uint32_t)v;
        p = end;
        while (*p == ' ') p++;
        if (*p == ',') p++;
        else if (*p) {
            fprintf(stderr, "ERROR: %s: unexpected '%c'\n", flag, *p);
            return -1;
        }
    }
    return (long)n;
}

static char *core_decode_tokens(const VocabDec *vocab, const uint32_t *ids, int count,
                                size_t *outLen) {
    size_t cap = 16384, len = 0;
    char *txt = (char *)malloc(cap);
    if (!txt) return NULL;
    for (int i = 0; i < count; i++) {
        uint32_t tid = ids[i];
        if (!vocab->offsets || tid >= vocab->vocabSize) continue;
        uint32_t o0 = vocab->offsets[tid], o1 = vocab->offsets[tid + 1];
        size_t l = (size_t)(o1 - o0);
        while (len + l + 1 >= cap) cap *= 2;
        char *grown = (char *)realloc(txt, cap);
        if (!grown) {
            free(txt);
            return NULL;
        }
        txt = grown;
        memcpy(txt + len, vocab->blob + o0, l);
        len += l;
    }
    txt[len] = 0;
    if (outLen) *outLen = len;
    return txt;
}

static void core_stream_stdout_cb(uint32_t tid, void *userData) {
    const EngineState *st = (const EngineState *)userData;
    if (!st || !st->vocab.offsets || tid >= st->vocab.vocabSize) return;
    uint32_t o0 = st->vocab.offsets[tid], o1 = st->vocab.offsets[tid + 1];
    fwrite(st->vocab.blob + o0, 1, (size_t)(o1 - o0), stdout);
    fflush(stdout);
}

static int core_run_tokenize_only(EngineState *st) {
    if (!st->ops->tokenize) {
        fprintf(stderr, "ERROR: --tokenize is not supported by this backend\n");
        return 1;
    }
    const uint32_t cap = 65536u;
    uint32_t *ids = (uint32_t *)malloc((size_t)(cap + 1u) * sizeof(uint32_t));
    if (!ids) return 1;
    TokenizeRequest tr;
    memset(&tr, 0, sizeof(tr));
    tr.prompt = st->cfg.tokenizeText;
    tr.raw = 1;
    uint32_t n = 0;
    int rc = st->ops->tokenize(st, &tr, ids, cap + 1u, &n);
    if (rc != 0) {
        free(ids);
        return 1;
    }
    if (n > cap) fprintf(stderr, "WARN: --tokenize output truncated to %u tokens\n", cap);
    for (uint32_t i = 0; i < n && i < cap; i++) printf("%s%u", i ? "," : "", ids[i]);
    printf("\n");
    free(ids);
    return 0;
}

static int core_run_direct_prompt(EngineState *st) {
    uint32_t maxPrompt = st->cfg.maxCtx - 16u;
    uint32_t *promptIds = (uint32_t *)malloc((size_t)st->cfg.maxCtx * sizeof(uint32_t));
    if (!promptIds) return 1;
    uint32_t promptLen = 0u;
    if (st->cfg.promptIdsArg) {
        long n = core_parse_token_csv("--prompt-ids", st->cfg.promptIdsArg, promptIds, maxPrompt);
        if (n < 0) {
            free(promptIds);
            return 1;
        }
        promptLen = (uint32_t)n;
    } else if (st->cfg.promptText || st->cfg.rawPromptText) {
        if (!st->ops->tokenize) {
            fprintf(stderr, "ERROR: this backend has no native tokenizer; use --prompt-ids\n");
            free(promptIds);
            return 1;
        }
        TokenizeRequest tr;
        memset(&tr, 0, sizeof(tr));
        tr.systemPrompt = st->cfg.systemPrompt;
        tr.prompt = st->cfg.rawPromptText ? st->cfg.rawPromptText : st->cfg.promptText;
        tr.effort = st->cfg.effortArg;
        tr.enableThinking = st->cfg.enableThinking;
        tr.raw = st->cfg.rawPromptText != NULL;
        if (st->ops->tokenize(st, &tr, promptIds, maxPrompt + 1u, &promptLen) != 0) {
            free(promptIds);
            return 1;
        }
        if (promptLen > maxPrompt) {
            free(promptIds);
            fprintf(stderr, "ERROR: prompt is longer than %u tokens (--max-ctx=%u)\n", maxPrompt,
                    st->cfg.maxCtx);
            return 1;
        }
    }
    if (promptLen == 0u) {
        free(promptIds);
        fprintf(stderr, "ERROR: prompt resolved to 0 tokens\n");
        return 1;
    }
    uint32_t stopIds[16];
    int nStops = 0;
    if (st->cfg.stopIdsArg && *st->cfg.stopIdsArg) {
        long n = core_parse_token_csv("--stop-ids", st->cfg.stopIdsArg, stopIds, 16u);
        if (n < 0) {
            free(promptIds);
            return 1;
        }
        nStops = (int)n;
    } else {
        for (int i = 0; i < MODEL_NUM_EOS_TOKENS && nStops < 16; i++) {
            stopIds[nStops++] = MODEL_EOS_TOKENS[i];
        }
    }
    uint64_t rngState = st->cfg.hasSeed ? st->cfg.seed : st->rngState;
    GenerateRequest req;
    memset(&req, 0, sizeof(req));
    req.promptIds = promptIds;
    req.promptLen = promptLen;
    req.maxTokens = st->cfg.genTokens;
    req.stopTokens = stopIds;
    req.numStopTokens = nStops;
    req.temperature = st->cfg.temperature;
    req.topP = st->cfg.topP;
    req.topK = st->cfg.topK;
    req.rngState = rngState;
    req.doSample = (st->cfg.temperature > 1e-6f && st->cfg.topK != 1 &&
                    st->cfg.lmHeadMode != LMHEAD_MIPS_I8)
                       ? 1
                       : 0;
    req.onToken = core_stream_stdout_cb;
    req.onTokenUser = st;
    GenerateResult res = engine_generate(st, &req);
    if (!st->cfg.hasSeed) st->rngState = res.rngState;
    free(promptIds);
    fputc('\n', stdout);
    fflush(stdout);
    int decCount = (res.numGenerated > 1) ? (res.numGenerated - 1) : 0;
    double decTokSec =
        (decCount > 0 && res.decodeMs > 0.0) ? ((double)decCount * 1000.0 / res.decodeMs) : 0.0;
    double meanTokStep = (res.verSteps > 0) ? ((double)decCount / (double)res.verSteps) : 0.0;
    fprintf(stderr,
            "[metrics] prompt=%u tok (cached=%u %s) | gen=%d tok | prefill=%.1f ms | decode=%.1f "
            "ms (%.2f tok/s) | tok/step=%.3f | RSS=%.2f GB | Locked=%.2f GB",
            promptLen, res.cachedPrefixTokens, res.cacheMode ? res.cacheMode : "none",
            res.numGenerated, res.prefillMs, res.decodeMs, decTokSec, meanTokStep, get_rss_gb(),
            st->lockedBytes / 1e9);
    if (res.hasTrace) {
        engine_trace_print_kv(stderr, "pf", &res.tracePrefill);
        engine_trace_print_kv(stderr, "dec", &res.traceDecode);
    }
    fputc('\n', stderr);
    return 0;
}

static void core_json_trace_print(FILE *f, const char *name, const EngineTraceDelta *t) {
    if (!f || !t) return;
    double idle = t->cbWallMs - t->encodeMs - t->commitMs - t->gpuMs;
    if (idle < 0.0) idle = 0.0;
    fprintf(f,
            "\"%s\": {\"cpuEncodeMs\": %.3f, \"cpuCommitMs\": %.3f, \"waitMs\": %.3f, "
            "\"gpuMs\": %.3f, \"idleMs\": %.3f, \"cbWallMs\": %.3f, \"hostMs\": %.3f, "
            "\"dispatches\": %llu, \"setBufferCalls\": %llu, \"setBytesCalls\": %llu, "
            "\"commandBuffers\": %llu}",
            name, t->encodeMs, t->commitMs, t->waitMs, t->gpuMs, idle, t->cbWallMs, t->hostMs,
            (unsigned long long)t->dispatches, (unsigned long long)t->setBufferCalls,
            (unsigned long long)t->setBytesCalls, (unsigned long long)t->commandBuffers);
}

static int core_run_holdout_benchmark(EngineState *st) {
    uint8_t *data = NULL;
    size_t dataLen = 0;
    if (engine_read_weight_asset(st->cfg.weightsDir, "holdout_prompts.bin", &data, &dataLen) != 0) {
        fprintf(stderr, "ERROR: missing holdout_prompts.bin in weights\n");
        return 1;
    }
    uint32_t numPrompts = 0;
    Prompt *prompts = load_prompts_mem(data, dataLen, &numPrompts);
    free(data);
    if (!prompts) return 1;
    if (st->cfg.promptFilter >= (int)numPrompts) {
        fprintf(stderr, "ERROR: --prompt-index=%d but the holdout set has %u prompts\n",
                st->cfg.promptFilter, numPrompts);
        free_prompts(prompts, numPrompts);
        return 1;
    }
    const char *lmStr = core_lmhead_mode_name(st->cfg.lmHeadMode);
    FILE *jf = st->cfg.outJson ? fopen(st->cfg.outJson, "w") : NULL;
    if (st->cfg.outJson && !jf) {
        fprintf(stderr, "ERROR: cannot create %s\n", st->cfg.outJson);
        free_prompts(prompts, numPrompts);
        return 1;
    }
    if (jf) {
        fprintf(jf,
                "{\n  \"model\": \"%s\",\n  \"mode\": \"%s\",\n  \"lmhead\": \"%s\",\n  "
                "\"deltaMode\": \"%s\",\n  \"epilogue\": %d,\n  \"aotZeroUlp\": %d,\n  "
                "\"mipsK\": %d,\n  \"useNgram\": %d,\n  \"confThresh\": %.2f,\n  "
                "\"genTokens\": %d,\n  \"prompts\": [\n",
                MODEL_NAME, st->cfg.modeStr, lmStr, st->cfg.useDeltaWy ? "wy" : "seq",
                st->cfg.useEpilogue, st->cfg.useAotZeroUlp, st->cfg.mipsK, st->cfg.useNgram,
                st->cfg.confThresh, st->cfg.genTokens);
    }
    double totDecMs = 0.0, totMtpMs = 0.0, totVerMs = 0.0;
    int totDecToks = 0, totVerSteps = 0, totDraftProp = 0, totDraftAcc = 0;
    int totNgProp = 0, totNgAcc = 0, totAltWins = 0, printedPrompts = 0;
    uint32_t *genIds = (uint32_t *)malloc((size_t)(st->cfg.genTokens + 16) * sizeof(uint32_t));
    if (!genIds) {
        if (jf) fclose(jf);
        free_prompts(prompts, numPrompts);
        return 1;
    }
    for (uint32_t pi = 0; pi < numPrompts; pi++) {
        if (st->cfg.promptFilter >= 0 && (int)pi != st->cfg.promptFilter) continue;
        Prompt *P = &prompts[pi];
        GenerateRequest req;
        memset(&req, 0, sizeof(req));
        req.promptIds = P->ids;
        req.promptLen = P->len;
        req.maxTokens = st->cfg.genTokens;
        req.outTokens = genIds;
        req.rngState = st->rngState;
        GenerateResult res = engine_generate(st, &req);
        st->rngState = res.rngState;
        int decCount = (res.numGenerated > 1) ? (res.numGenerated - 1) : 1;
        double msPerTok = res.decodeMs / (double)decCount;
        double tokPerSec = 1000.0 / msPerTok;
        uint32_t tokHash = fnv1a_tokens(genIds, res.numGenerated);
        size_t txtLen = 0;
        char *genTxt = core_decode_tokens(&st->vocab, genIds, res.numGenerated, &txtLen);
        if (!genTxt) {
            genTxt = strdup("");
            txtLen = 0;
        }
        printf("\n--- Prompt [%u] %s (prompt=%u tok, gen=%d tok, hash=0x%08x) ---\n", pi, P->name,
               P->len, res.numGenerated, tokHash);
        printf("  Prefill: %.1f ms (%.1f tok/s) | Decode (%d tok): %.1f ms -> %.2f ms/tok (%.2f "
               "tok/s)\n",
               res.prefillMs, (double)P->len * 1000.0 / res.prefillMs, decCount, res.decodeMs,
               msPerTok, tokPerSec);
        printf("  Steps=%d | E[tok/step]=%.3f | MTP_acc=%d/%d | NGram_acc=%d/%d | Commits=%d | "
               "B1/2/3/4=%d/%d/%d/%d | Ver=%.2f ms/step | MTP=%.2f ms/step\n",
               res.verSteps, res.verSteps ? ((double)decCount / (double)res.verSteps) : 0.0,
               res.draftAcc, res.draftProp, res.ngAcc, res.ngProp, res.commitSteps, res.bHist[0],
               res.bHist[1], res.bHist[2], res.bHist[3],
               res.verSteps ? (res.verMs / (double)res.verSteps) : 0.0,
               res.verSteps ? (res.mtpMs / (double)res.verSteps) : 0.0);
        if (res.hasTrace) {
            printf("  Trace: enc=%.1f ms commit=%.1f ms gpu=%.1f ms wait=%.1f ms cb=%.1f ms "
                   "host=%.1f ms | dispatch=%llu (%.1f/token) setB=%llu setBy=%llu\n",
                   res.traceDecode.encodeMs, res.traceDecode.commitMs, res.traceDecode.gpuMs,
                   res.traceDecode.waitMs, res.traceDecode.cbWallMs, res.traceDecode.hostMs,
                   (unsigned long long)res.traceDecode.dispatches,
                   (double)res.traceDecode.dispatches / (double)decCount,
                   (unsigned long long)res.traceDecode.setBufferCalls,
                   (unsigned long long)res.traceDecode.setBytesCalls);
        }
        printf("  TEXT:\n%s\n", genTxt);
        if (jf) {
            if (printedPrompts > 0) fprintf(jf, ",\n");
            fprintf(jf,
                    "    {\n      \"name\": \"%s\",\n      \"tokenHash\": \"0x%08x\",\n      "
                    "\"decodeMs\": %.2f,\n      \"decodeMsPerTok\": %.2f,\n      "
                    "\"decodeTokSec\": %.2f,\n      \"verSteps\": %d,\n      "
                    "\"meanTokPerStep\": %.3f,\n      \"mtpAcc\": %d,\n      \"mtpProp\": %d,\n "
                    "     \"ngAcc\": %d,\n      \"ngProp\": %d,\n      \"altWins\": %d,\n      "
                    "\"verMsPerStep\": %.2f,\n      \"mtpMsPerStep\": %.2f,\n      ",
                    P->name, tokHash, res.decodeMs, msPerTok, tokPerSec, res.verSteps,
                    res.verSteps ? ((double)decCount / (double)res.verSteps) : 0.0, res.draftAcc,
                    res.draftProp, res.ngAcc, res.ngProp, res.altWins,
                    res.verSteps ? (res.verMs / (double)res.verSteps) : 0.0,
                    res.verSteps ? (res.mtpMs / (double)res.verSteps) : 0.0);
            if (res.hasTrace) {
                core_json_trace_print(jf, "tracePrefill", &res.tracePrefill);
                fprintf(jf, ",\n      ");
                core_json_trace_print(jf, "traceDecode", &res.traceDecode);
                fprintf(jf, ",\n      ");
            }
            fprintf(jf, "\"generatedText\": ");
            json_escape_print(jf, genTxt, txtLen);
            fprintf(jf, "\n    }");
        }
        printedPrompts++;
        totDecMs += res.decodeMs;
        totDecToks += decCount;
        totVerSteps += res.verSteps;
        totDraftProp += res.draftProp;
        totDraftAcc += res.draftAcc;
        totNgProp += res.ngProp;
        totNgAcc += res.ngAcc;
        totAltWins += res.altWins;
        totMtpMs += res.mtpMs;
        totVerMs += res.verMs;
        free(genTxt);
    }
    free(genIds);
    free_prompts(prompts, numPrompts);
    double avgMsTok = (totDecToks > 0) ? (totDecMs / (double)totDecToks) : 0.0;
    double avgTokS = (avgMsTok > 0.0) ? (1000.0 / avgMsTok) : 0.0;
    double meanTokStep = (totVerSteps > 0) ? ((double)totDecToks / (double)totVerSteps) : 0.0;
    double lmStepBytes = (st->cfg.lmHeadMode == LMHEAD_EXACT_I8) ? ((double)VOCAB * HIDDEN) : 0.073e9;
    double mtpStepCalls = (st->cfg.mode == 4) ? 3.0
                          : ((st->cfg.mode == 5)
                                 ? 4.0
                                 : (totVerSteps ? ((double)totDraftProp / (double)totVerSteps)
                                                : 0.0));
    double effReadGB = (meanTokStep > 0.0)
                           ? ((st->totalLayerBytes + lmStepBytes +
                               mtpStepCalls * (st->mtpBytes + 0.045e9)) /
                              meanTokStep / 1e9)
                           : 0.0;
    printf("\n=== SUMMARY (%s | mode=%s | lmhead=%s | delta=%s | epilogue=%d | NGram=%d) ===\n",
           MODEL_NAME, st->cfg.modeStr, lmStr, st->cfg.useDeltaWy ? "wy" : "seq",
           st->cfg.useEpilogue, st->cfg.useNgram);
    printf("  Aggregate Decode: %d tokens in %.1f ms -> %.2f ms/tok (%.2f tok/s REAL!)\n",
           totDecToks, totDecMs, avgMsTok, avgTokS);
    printf("  Mean tok/step: %.3f | Ver=%.2f ms/step | MTP=%.2f ms/step | AltWins=%d | "
           "EffRead=%.2f GB/tok | RSS=%.2f GB\n",
           meanTokStep, totVerSteps ? (totVerMs / totVerSteps) : 0.0,
           totVerSteps ? (totMtpMs / totVerSteps) : 0.0, totAltWins, effReadGB, get_rss_gb());
    if (jf) {
        fprintf(jf,
                "\n  ],\n  \"summary\": {\n    \"avgMsPerTok\": %.2f,\n    \"avgTokSec\": %.2f,\n "
                "   \"meanTokPerStep\": %.3f,\n    \"verMsPerStep\": %.2f,\n    "
                "\"mtpMsPerStep\": %.2f,\n    \"altWins\": %d,\n    \"effReadGBPerTok\": %.2f,\n "
                "   \"rssGB\": %.2f\n  }\n}\n",
                avgMsTok, avgTokS, meanTokStep, totVerSteps ? (totVerMs / totVerSteps) : 0.0,
                totVerSteps ? (totMtpMs / totVerSteps) : 0.0, totAltWins, effReadGB,
                get_rss_gb());
        if (fclose(jf) != 0) {
            fprintf(stderr, "ERROR: failed writing %s\n", st->cfg.outJson);
            return 1;
        }
    }
    return 0;
}

static void core_print_prefix_stats(EngineState *st) {
    if (!st || st->prefixCache.maxSlots <= 0) return;
    size_t bytes = (st->ops && st->ops->prefix_bytes) ? st->ops->prefix_bytes(st) : 0u;
    fprintf(stderr,
            "[prefix-cache] slots=%d count=%d saves=%llu evictions=%llu liveHits=%llu "
            "snapshotHits=%llu misses=%llu bytes=%.0f MB\n",
            st->prefixCache.maxSlots, st->prefixCache.count,
            (unsigned long long)st->prefixCache.saves,
            (unsigned long long)st->prefixCache.evictions,
            (unsigned long long)st->prefixCache.hitsLive,
            (unsigned long long)st->prefixCache.hitsSnapshot,
            (unsigned long long)st->prefixCache.misses, (double)bytes / 1e6);
    fflush(stderr);
}

#ifndef COMPILE_DRAFT_LIB
int main(int argc, char **argv) {
    EngineConfig cfg;
    int argRc = engine_parse_args(argc, argv, &cfg);
    if (argRc != 0) return argRc == 2 ? 0 : 2;
    EngineState *st = (EngineState *)calloc(1, sizeof(EngineState));
    if (!st) return 1;
    if (engine_state_init(st, &cfg) != 0) {
        free(st);
        return 1;
    }
    int rc = 0;
    if (cfg.tokenizeText) {
        rc = core_run_tokenize_only(st);
    } else {
        if (cfg.doWarmup) engine_warmup_gpu(st);
        if (cfg.doProfile) {
            rc = st->ops->profile(st);
        } else if (cfg.serveStdio) {
            rc = st->ops->serve_stdio(st);
        } else if (cfg.promptIdsArg || cfg.promptText || cfg.rawPromptText) {
            rc = core_run_direct_prompt(st);
        } else {
            rc = core_run_holdout_benchmark(st);
        }
    }
    core_print_prefix_stats(st);
    engine_state_free(st);
    free(st);
    return rc;
}
#endif /* COMPILE_DRAFT_LIB */
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif

