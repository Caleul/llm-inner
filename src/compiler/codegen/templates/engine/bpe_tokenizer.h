#ifndef LLM_INNER_BPE_TOKENIZER_H
#define LLM_INNER_BPE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#define BPE_MAGIC 0x42504531u
#define BPE_EMPTY_RANK 0xFFFFFFFFu

typedef struct {
    uint64_t pairKey;
    uint32_t rank;
    uint32_t mergedId;
} BpeMergeSlot;

/* Version 2 stores per-token flags; version 1 files are read with every added token treated as control. */
#define BPE_VERSION 2u
#define BPE_SPECIAL_CONTROL 1u /* role/turn token: only recognized in template markup */

typedef struct {
    uint32_t tokenId;
    uint32_t strOff;
    uint32_t strLen;
    uint32_t flags;
} BpeSpecialEntry;

/* A piece of prompt text. Control tokens are only recognized inside trusted (template) segments;
 * the plain text between them is pretokenized as one span across segment boundaries. */
typedef struct {
    const char *text;
    size_t len;
    int trusted;
} BpeSegment;

typedef struct {
    int loaded;
    uint32_t version;
    uint32_t tableCap;
    uint32_t numSpecial;
    uint32_t chatTemplateKind; /* 0=chatml, 1=llama3, 2=raw */
    uint32_t byteTokenId[256];
    const BpeMergeSlot *slots;
    const BpeSpecialEntry *specials;
    const uint8_t *specialBlob;
    uint8_t *ownedBuf;
} BpeEncoder;

int bpe_load_mem(BpeEncoder *enc, const uint8_t *data, size_t size);
int bpe_load_file(BpeEncoder *enc, const char *path);
void bpe_free(BpeEncoder *enc);

int bpe_effort_index(const char *effort);
const char *bpe_effort_name(int effortIdx);
/* Encodes trusted text: every added token, control tokens included, is recognized. */
uint32_t bpe_encode(const BpeEncoder *enc, const char *utf8, uint32_t *outIds, uint32_t maxIds);
uint32_t bpe_encode_segments(const BpeEncoder *enc, const BpeSegment *segs, size_t nSegs,
                             uint32_t *outIds, uint32_t maxIds);
uint32_t bpe_encode_effort_prefix(const BpeEncoder *enc, int effortIdx, uint32_t *outIds, uint32_t maxIds);
uint32_t bpe_encode_chat_fast(
    const BpeEncoder *enc,
    const uint32_t effortVec[3][64],
    const uint32_t effortLen[3],
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort,
    uint32_t *outIds,
    uint32_t maxIds
);
char *bpe_format_chat(
    uint32_t templateKind,
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort
);

#endif /* LLM_INNER_BPE_TOKENIZER_H */
