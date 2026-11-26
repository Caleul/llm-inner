/* LMW1 weights bundle: one 16-byte header and a TOC of 80-byte entries inside the first page, then
 * page-aligned entry payloads. Shared by the engine (reader) and the repacker (writer). */
#ifndef LLM_INNER_LMW_FORMAT_H
#define LLM_INNER_LMW_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define LMW_MAGIC 0x31574D4Cu
#define LMW_VERSION 1u
#define LMW_PAGE_SIZE 16384u
#define LMW_NAME_BYTES 64u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t numEntries;
    uint32_t pageSize;
} LmwHeader;

typedef struct {
    char name[LMW_NAME_BYTES];
    uint64_t offset;
    uint64_t size;
} LmwEntry;

_Static_assert(sizeof(LmwHeader) == 16, "LMW1 header is 16 bytes on disk");
_Static_assert(sizeof(LmwEntry) == 80, "LMW1 TOC entry is 80 bytes on disk");

#define LMW_MAX_ENTRIES ((LMW_PAGE_SIZE - (uint32_t)sizeof(LmwHeader)) / (uint32_t)sizeof(LmwEntry))

static inline int lmw_name_valid(const char *name) {
    return name[0] != 0 && memchr(name, 0, LMW_NAME_BYTES) != NULL;
}

/* Checks the header and every TOC entry against a buffer holding at least the first page of a
 * bundle of fileSize bytes. Returns 0, or -1 with a message in err. */
static inline int lmw_validate_toc(const uint8_t *head, size_t headLen, uint64_t fileSize, char *err, size_t errLen) {
    LmwHeader hdr;
    if (headLen < sizeof(hdr)) {
        snprintf(err, errLen, "file too small for an LMW1 header");
        return -1;
    }
    memcpy(&hdr, head, sizeof(hdr));
    if (hdr.magic != LMW_MAGIC || hdr.version != LMW_VERSION) {
        snprintf(err, errLen, "bad LMW1 magic 0x%x / version %u", hdr.magic, hdr.version);
        return -1;
    }
    if (hdr.pageSize != LMW_PAGE_SIZE) {
        snprintf(err, errLen, "unsupported page size %u (want %u)", hdr.pageSize, LMW_PAGE_SIZE);
        return -1;
    }
    if (hdr.numEntries > LMW_MAX_ENTRIES) {
        snprintf(err, errLen, "TOC has %u entries, at most %u fit in the first page", hdr.numEntries, LMW_MAX_ENTRIES);
        return -1;
    }
    size_t tocEnd = sizeof(hdr) + (size_t)hdr.numEntries * sizeof(LmwEntry);
    if (tocEnd > headLen || tocEnd > fileSize) {
        snprintf(err, errLen, "TOC (%zu B) extends past the end of the file", tocEnd);
        return -1;
    }
    for (uint32_t i = 0; i < hdr.numEntries; i++) {
        LmwEntry e;
        memcpy(&e, head + sizeof(hdr) + (size_t)i * sizeof(e), sizeof(e));
        if (!lmw_name_valid(e.name)) {
            snprintf(err, errLen, "TOC entry %u has an empty or unterminated name", i);
            return -1;
        }
        if (e.offset % LMW_PAGE_SIZE != 0 || e.offset < LMW_PAGE_SIZE) {
            snprintf(err, errLen, "entry '%s' offset %llu is not a page-aligned payload offset", e.name, (unsigned long long)e.offset);
            return -1;
        }
        if (e.offset > fileSize || e.size > fileSize - e.offset) {
            snprintf(err, errLen, "entry '%s' [%llu, +%llu) extends past the file (%llu B)", e.name,
                     (unsigned long long)e.offset, (unsigned long long)e.size, (unsigned long long)fileSize);
            return -1;
        }
    }
    return 0;
}

#endif /* LLM_INNER_LMW_FORMAT_H */
