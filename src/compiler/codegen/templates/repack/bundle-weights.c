/* Packs a weights directory into a single 16KB page-aligned LMW1 weights bundle. */
#ifndef REPACK_AMALGAMATED
#include "../model_config.h"
#include "../common/lmw_format.h"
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
#include <unistd.h>

#define BUNDLE_IO_CHUNK (8u * 1024u * 1024u)

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static int file_exists_size(const char *path, uint64_t *outSize) {
    struct stat st;
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    *outSize = (uint64_t)st.st_size;
    return 1;
}

static int io_write(FILE *f, const void *p, size_t n, const char *path) {
    if (n > 0 && fwrite(p, 1, n, f) != n) {
        fprintf(stderr, "ERROR: write failed on %s: %s\n", path, strerror(errno));
        return -1;
    }
    return 0;
}

static int io_pad_to(FILE *f, uint64_t *pos, uint64_t target, const char *path) {
    static const uint8_t zeros[LMW_PAGE_SIZE];
    while (*pos < target) {
        size_t chunk = (target - *pos > LMW_PAGE_SIZE) ? LMW_PAGE_SIZE : (size_t)(target - *pos);
        if (io_write(f, zeros, chunk, path) != 0) return -1;
        *pos += chunk;
    }
    return 0;
}

/* Copies exactly size bytes of inPath; fails if the file is shorter. */
static int io_copy_file(FILE *of, const char *outPath, const char *inPath, uint64_t size, uint64_t *pos, uint8_t *buf) {
    FILE *inf = fopen(inPath, "rb");
    if (!inf) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", inPath, strerror(errno));
        return -1;
    }
    int rc = 0;
    for (uint64_t rem = size; rem > 0 && rc == 0;) {
        size_t chunk = (rem > BUNDLE_IO_CHUNK) ? BUNDLE_IO_CHUNK : (size_t)rem;
        if (fread(buf, 1, chunk, inf) != chunk) {
            fprintf(stderr, "ERROR: short read on %s\n", inPath);
            rc = -1;
        } else if (io_write(of, buf, chunk, outPath) != 0) {
            rc = -1;
        } else {
            rem -= chunk;
            *pos += chunk;
        }
    }
    fclose(inf);
    return rc;
}

static int io_sync(FILE *f, const char *path) {
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) {
        fprintf(stderr, "ERROR: flush/fsync failed on %s: %s\n", path, strerror(errno));
        return -1;
    }
    return 0;
}

static int io_sync_close(FILE *f, const char *path) {
    int rc = io_sync(f, path);
    if (fclose(f) != 0 && rc == 0) {
        fprintf(stderr, "ERROR: close failed on %s: %s\n", path, strerror(errno));
        rc = -1;
    }
    return rc;
}

/* Appends or replaces one entry. The payload always goes past the current end of the file and the
 * TOC is rewritten only after the payload is on disk, so an interrupted append leaves the previous
 * bundle intact. A replaced entry's old payload stays in the file as dead space. */
static int repack_append_main(int argc, char **argv) {
    const char *bundlePath = NULL;
    const char *entryName = NULL;
    const char *inPath = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--bundle=", 9) == 0) bundlePath = argv[i] + 9;
        else if (strncmp(argv[i], "--name=", 7) == 0) entryName = argv[i] + 7;
        else if (strncmp(argv[i], "--in=", 5) == 0) inPath = argv[i] + 5;
        else {
            fprintf(stderr, "ERROR: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    if (!bundlePath || !entryName || !inPath) {
        fprintf(stderr, "Usage: repack append --bundle=<model.weights> --name=<entry> --in=<file>\n");
        return 1;
    }
    if (entryName[0] == 0 || strlen(entryName) >= LMW_NAME_BYTES) {
        fprintf(stderr, "ERROR: entry name must be 1..%u bytes\n", LMW_NAME_BYTES - 1u);
        return 1;
    }
    uint64_t inSize = 0, bundleSize = 0;
    if (!file_exists_size(inPath, &inSize) || inSize == 0) {
        fprintf(stderr, "ERROR: cannot read %s\n", inPath);
        return 1;
    }
    if (!file_exists_size(bundlePath, &bundleSize)) {
        fprintf(stderr, "ERROR: cannot stat bundle %s\n", bundlePath);
        return 1;
    }
    FILE *bf = fopen(bundlePath, "r+b");
    if (!bf) {
        fprintf(stderr, "ERROR: cannot open bundle %s: %s\n", bundlePath, strerror(errno));
        return 1;
    }
    static uint8_t head[LMW_PAGE_SIZE];
    size_t headLen = fread(head, 1, sizeof(head), bf);
    char err[256];
    if (lmw_validate_toc(head, headLen, bundleSize, err, sizeof(err)) != 0) {
        fprintf(stderr, "ERROR: invalid LMW1 bundle %s: %s\n", bundlePath, err);
        fclose(bf);
        return 1;
    }
    LmwHeader hdr;
    memcpy(&hdr, head, sizeof(hdr));
    LmwEntry *entries = (LmwEntry *)(head + sizeof(hdr));

    int existingIdx = -1;
    uint64_t endOffset = align_up_u64(bundleSize, LMW_PAGE_SIZE);
    for (uint32_t i = 0; i < hdr.numEntries; i++) {
        uint64_t eEnd = align_up_u64(entries[i].offset + entries[i].size, LMW_PAGE_SIZE);
        if (strcmp(entries[i].name, entryName) == 0) existingIdx = (int)i;
        if (eEnd > endOffset) endOffset = eEnd;
    }
    if (existingIdx < 0 && hdr.numEntries >= LMW_MAX_ENTRIES) {
        fprintf(stderr, "ERROR: bundle TOC full (%u/%u)\n", hdr.numEntries, LMW_MAX_ENTRIES);
        fclose(bf);
        return 1;
    }

    uint8_t *buf = (uint8_t *)malloc(BUNDLE_IO_CHUNK);
    uint64_t pos = endOffset;
    int rc = (!buf || fseeko(bf, (off_t)endOffset, SEEK_SET) != 0) ? -1 : 0;
    if (rc == 0) rc = io_copy_file(bf, bundlePath, inPath, inSize, &pos, buf);
    if (rc == 0) rc = io_pad_to(bf, &pos, align_up_u64(pos, LMW_PAGE_SIZE), bundlePath);
    if (rc == 0) rc = io_sync(bf, bundlePath);
    free(buf);
    if (rc != 0) {
        fprintf(stderr, "ERROR: payload write failed; the bundle TOC was not modified\n");
        fclose(bf);
        return 1;
    }

    uint32_t slot = (existingIdx >= 0) ? (uint32_t)existingIdx : hdr.numEntries++;
    memset(&entries[slot], 0, sizeof(LmwEntry));
    memcpy(entries[slot].name, entryName, strlen(entryName));
    entries[slot].offset = endOffset;
    entries[slot].size = inSize;
    memcpy(head, &hdr, sizeof(hdr));
    size_t tocBytes = sizeof(hdr) + (size_t)hdr.numEntries * sizeof(LmwEntry);
    if (fseeko(bf, 0, SEEK_SET) != 0 || io_write(bf, head, tocBytes, bundlePath) != 0 ||
        io_sync_close(bf, bundlePath) != 0) {
        return 1;
    }
    printf("Appended %s (%.2f MB) at offset %llu -> %s (entries=%u)\n",
           entryName, (double)inSize / 1e6, (unsigned long long)endOffset, bundlePath, hdr.numEntries);
    return 0;
}

static int bundle_add(LmwEntry *entries, char (*paths)[1024], uint32_t *count, uint32_t maxEntries,
                      const char *inDir, const char *name, int required) {
    char p[1024];
    uint64_t sz = 0;
    snprintf(p, sizeof(p), "%s/%s", inDir, name);
    if (!file_exists_size(p, &sz)) {
        if (required) fprintf(stderr, "ERROR: missing %s\n", p);
        return required ? -1 : 0;
    }
    if (*count >= maxEntries || strlen(name) >= LMW_NAME_BYTES) {
        fprintf(stderr, "ERROR: cannot add %s to the bundle TOC\n", name);
        return -1;
    }
    memcpy(entries[*count].name, name, strlen(name));
    entries[*count].size = sz;
    memcpy(paths[*count], p, strlen(p) + 1u);
    (*count)++;
    return 0;
}

/* Writes <out>.partial and renames it over <out> only once every byte is on disk. */
static int repack_bundle_main(int argc, char **argv) {
    const char *inDir = NULL;
    const char *outPath = NULL;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--in-dir=", 9) == 0) inDir = argv[i] + 9;
        else if (strncmp(argv[i], "--out=", 6) == 0) outPath = argv[i] + 6;
        else {
            fprintf(stderr, "ERROR: unknown option %s\n", argv[i]);
            return 1;
        }
    }
    if (!inDir || !outPath) {
        fprintf(stderr, "Usage: repack bundle --in-dir=<weights-dir> --out=<model.weights>\n");
        return 1;
    }

    double t0 = repack_now_ms();
    const uint32_t maxEntries = LMW_MAX_ENTRIES;
    LmwEntry *entries = (LmwEntry *)calloc(maxEntries, sizeof(LmwEntry));
    char (*paths)[1024] = calloc(maxEntries, sizeof(*paths));
    uint8_t *ioBuf = (uint8_t *)malloc(BUNDLE_IO_CHUNK);
    if (!entries || !paths || !ioBuf) {
        fprintf(stderr, "ERROR: out of memory\n");
        free(entries); free(paths); free(ioBuf);
        return 1;
    }
    uint32_t count = 0;
    int rc = 0;

    /* Hot GPU region first (contiguous for single-syscall madvise + mlock) */
    rc |= bundle_add(entries, paths, &count, maxEntries, inDir, "final_norm.f32", 0);
    for (int l = 0; l < NUM_LAYERS && rc == 0; l++) {
        char name[LMW_NAME_BYTES];
        snprintf(name, sizeof(name), "layer_%02d.bin", l);
        rc |= bundle_add(entries, paths, &count, maxEntries, inDir, name, 1);
    }
    const char *hotSuffix[] = { "mtp_layer.bin", "lm_head_exact_i8.bin" };
    for (size_t i = 0; i < sizeof(hotSuffix) / sizeof(hotSuffix[0]) && rc == 0; i++) {
        rc |= bundle_add(entries, paths, &count, maxEntries, inDir, hotSuffix[i], 0);
    }
    /* Cold / sparse tail (vocab, bpe encoder, holdout prompts, embed_fp16) outside mlock span */
    const char *coldTail[] = { "vocab_decode.bin", "bpe_encoder.bin", "chat_prefixes.bin", "holdout_prompts.bin", "embed_i8.bin", "embed_fp16.bin" };
    for (size_t i = 0; i < sizeof(coldTail) / sizeof(coldTail[0]) && rc == 0; i++) {
        rc |= bundle_add(entries, paths, &count, maxEntries, inDir, coldTail[i], 0);
    }
    if (rc != 0) {
        free(entries); free(paths); free(ioBuf);
        return 1;
    }

    uint64_t tocBytes = sizeof(LmwHeader) + (uint64_t)count * sizeof(LmwEntry);
    uint64_t cursor = align_up_u64(tocBytes, LMW_PAGE_SIZE);
    for (uint32_t i = 0; i < count; i++) {
        entries[i].offset = cursor;
        cursor = align_up_u64(cursor + entries[i].size, LMW_PAGE_SIZE);
    }

    char tmpPath[1100];
    snprintf(tmpPath, sizeof(tmpPath), "%s.partial", outPath);
    FILE *of = fopen(tmpPath, "wb");
    if (!of) {
        fprintf(stderr, "ERROR: cannot create %s: %s\n", tmpPath, strerror(errno));
        free(entries); free(paths); free(ioBuf);
        return 1;
    }

    LmwHeader hdr = { LMW_MAGIC, LMW_VERSION, count, LMW_PAGE_SIZE };
    uint64_t written = tocBytes;
    rc = io_write(of, &hdr, sizeof(hdr), tmpPath);
    if (rc == 0) rc = io_write(of, entries, (size_t)count * sizeof(LmwEntry), tmpPath);
    for (uint32_t i = 0; i < count && rc == 0; i++) {
        rc = io_pad_to(of, &written, entries[i].offset, tmpPath);
        if (rc == 0) rc = io_copy_file(of, tmpPath, paths[i], entries[i].size, &written, ioBuf);
    }
    if (rc == 0) rc = io_pad_to(of, &written, cursor, tmpPath);
    if (rc == 0) rc = io_sync_close(of, tmpPath);
    else fclose(of);
    if (rc == 0 && rename(tmpPath, outPath) != 0) {
        fprintf(stderr, "ERROR: cannot rename %s -> %s: %s\n", tmpPath, outPath, strerror(errno));
        rc = -1;
    }
    if (rc != 0) unlink(tmpPath);
    free(ioBuf);
    free(entries);
    free(paths);
    if (rc != 0) return 1;
    printf("Bundled %u weight entries -> %s (%.3f GB) in %.2f s\n",
           count, outPath, (double)written / 1e9, (repack_now_ms() - t0) / 1000.0);
    return 0;
}

#ifdef REPACK_AMALGAMATED
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  repack superblock512 --in-dir=<src> --out-dir=<dst>\n"
                "  repack lmhead-exact-i8 --in=<mips.bin> --out=<lm_head_exact_i8.bin>\n"
                "  repack bundle --in-dir=<weights-dir> --out=<model.weights>\n"
                "  repack append --bundle=<model.weights> --name=<entry> --in=<file>\n");
        return 1;
    }
    if (strcmp(argv[1], "superblock512") == 0) {
        return repack_sb512_main(argc - 1, argv + 1);
    }
    if (strcmp(argv[1], "lmhead-exact-i8") == 0) {
        return repack_lmhead_main(argc - 1, argv + 1);
    }
    if (strcmp(argv[1], "bundle") == 0) {
        return repack_bundle_main(argc - 1, argv + 1);
    }
    if (strcmp(argv[1], "append") == 0) {
        return repack_append_main(argc - 1, argv + 1);
    }
    fprintf(stderr, "Unknown repack command: %s\n", argv[1]);
    return 1;
}
#else
int main(int argc, char **argv) {
    return repack_bundle_main(argc, argv);
}
#endif
