#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include "engine.h"
#include "lmw_format.h"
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
