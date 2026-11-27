#ifndef LLM_INNER_QPACK_FORMAT_H
#define LLM_INNER_QPACK_FORMAT_H

#include <stdint.h>

#define QPACK_MAGIC 0x314b5051u
#define QPACK_VERSION 1u
#define QPACK_HEADER_BYTES 64u
#define QPACK_GROUP 64u
#define QPACK_SB 512u
#define QPACK_FLAG_CLUSTERED 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;
    uint32_t group;
    uint32_t levels;
    uint32_t totalPacked;
    uint32_t headerBytes;
    uint32_t cbOff;
    uint32_t dataOff;
    uint32_t fineCOff;
    uint32_t fineOffOff;
    uint32_t tokIdsOff;
    uint32_t flags;
    uint32_t reserved;
} QpackHeader;

static inline uint32_t qpack_row_bytes(uint32_t cols, uint32_t bits) {
    return (cols / QPACK_SB) * (16u + 64u * bits);
}

static inline uint32_t qpack_code_bytes(uint32_t bits) {
    return 64u * bits;
}

#endif /* LLM_INNER_QPACK_FORMAT_H */
