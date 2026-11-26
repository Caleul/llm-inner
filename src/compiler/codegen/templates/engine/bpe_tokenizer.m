#include "bpe_tokenizer.h"
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint64_t bpe_pair_hash(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static inline uint32_t bpe_lookup_merge(
    const BpeEncoder *enc,
    uint32_t leftId,
    uint32_t rightId,
    uint32_t *outMerged
) {
    uint64_t key = ((uint64_t)leftId << 32) | (uint64_t)rightId;
    uint32_t mask = enc->tableCap - 1u;
    uint32_t idx = (uint32_t)(bpe_pair_hash(key) & (uint64_t)mask);
    for (;;) {
        const BpeMergeSlot *s = &enc->slots[idx];
        if (s->rank == BPE_EMPTY_RANK) return BPE_EMPTY_RANK;
        if (s->pairKey == key) {
            *outMerged = s->mergedId;
            return s->rank;
        }
        idx = (idx + 1u) & mask;
    }
}

int bpe_load_mem(BpeEncoder *enc, const uint8_t *data, size_t size) {
    memset(enc, 0, sizeof(*enc));
    const size_t hdrBytes = 24u + 256u * 4u;
    if (!data || size < hdrBytes) return -1;

    uint32_t magic = 0, version = 0, tableCap = 0, numSpec = 0, blobBytes = 0, tplKind = 0;
    memcpy(&magic, data + 0, 4);
    memcpy(&version, data + 4, 4);
    memcpy(&tableCap, data + 8, 4);
    memcpy(&numSpec, data + 12, 4);
    memcpy(&blobBytes, data + 16, 4);
    memcpy(&tplKind, data + 20, 4);
    if (magic != BPE_MAGIC || (version != 1u && version != BPE_VERSION) ||
        tableCap == 0u || (tableCap & (tableCap - 1u)) != 0u || tableCap > (1u << 28)) {
        return -1;
    }
    size_t slotsBytes = (size_t)tableCap * sizeof(BpeMergeSlot);
    size_t specsBytes = (size_t)numSpec * sizeof(BpeSpecialEntry);
    if (numSpec > 65536u || hdrBytes + slotsBytes + specsBytes + (size_t)blobBytes > size) return -1;
    const BpeSpecialEntry *specials = (const BpeSpecialEntry *)(data + hdrBytes + slotsBytes);
    for (uint32_t s = 0; s < numSpec; s++) {
        if ((uint64_t)specials[s].strOff + specials[s].strLen > blobBytes) return -1;
    }
    int hasEmpty = 0;
    const BpeMergeSlot *slots = (const BpeMergeSlot *)(data + hdrBytes);
    for (uint32_t i = 0; i < tableCap && !hasEmpty; i++) hasEmpty = (slots[i].rank == BPE_EMPTY_RANK);
    if (!hasEmpty) return -1; /* bpe_lookup_merge probes until it finds an empty slot */

    memcpy(enc->byteTokenId, data + 24, 256u * 4u);
    enc->version = version;
    enc->tableCap = tableCap;
    enc->numSpecial = numSpec;
    enc->chatTemplateKind = tplKind;
    enc->slots = slots;
    enc->specials = specials;
    enc->specialBlob = data + hdrBytes + slotsBytes + specsBytes;
    enc->loaded = 1;
    return 0;
}

static uint32_t bpe_special_flags(const BpeEncoder *enc, uint32_t s) {
    return (enc->version >= 2u) ? enc->specials[s].flags : BPE_SPECIAL_CONTROL;
}

int bpe_load_file(BpeEncoder *enc, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return -1;
    }
    fclose(f);
    if (bpe_load_mem(enc, buf, (size_t)sz) != 0) {
        free(buf);
        return -1;
    }
    enc->ownedBuf = buf;
    return 0;
}

void bpe_free(BpeEncoder *enc) {
    if (enc && enc->ownedBuf) {
        free(enc->ownedBuf);
        enc->ownedBuf = NULL;
    }
}

static NSRegularExpression *bpe_pre_regex(void) {
    static NSRegularExpression *re = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSString *pat =
            @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
            @"|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
            @"|\\p{N}"
            @"| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
            @"|\\s*[\\r\\n]+"
            @"|\\s+(?!\\S)"
            @"|\\s+";
        NSError *err = nil;
        re = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:&err];
    });
    return re;
}

static uint32_t bpe_merge_piece(
    const BpeEncoder *enc,
    const uint8_t *bytes,
    size_t len,
    uint32_t *outIds,
    uint32_t outCap
) {
    if (len == 0u) return 0u;
    uint32_t stackBuf[256];
    uint32_t *word = (len <= 256u) ? stackBuf : (uint32_t *)malloc(len * sizeof(uint32_t));
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t id = enc->byteTokenId[bytes[i]];
        if (id != BPE_EMPTY_RANK) word[n++] = id;
    }
    while (n > 1u) {
        uint32_t bestRank = BPE_EMPTY_RANK;
        uint32_t bestA = 0, bestB = 0, bestMerged = 0;
        for (size_t i = 0; i + 1u < n; i++) {
            uint32_t mId = 0;
            uint32_t r = bpe_lookup_merge(enc, word[i], word[i + 1u], &mId);
            if (r < bestRank) {
                bestRank = r;
                bestA = word[i];
                bestB = word[i + 1u];
                bestMerged = mId;
            }
        }
        if (bestRank == BPE_EMPTY_RANK) break;
        size_t w = 0;
        for (size_t i = 0; i < n; i++) {
            if (i + 1u < n && word[i] == bestA && word[i + 1u] == bestB) {
                word[w++] = bestMerged;
                i++;
            } else {
                word[w++] = word[i];
            }
        }
        n = w;
    }
    uint32_t emitted = 0u;
    for (size_t i = 0; i < n && emitted < outCap; i++) {
        outIds[emitted++] = word[i];
    }
    if (word != stackBuf) free(word);
    return emitted;
}

static uint32_t bpe_encode_normal_span(
    const BpeEncoder *enc,
    const char *span,
    size_t spanLen,
    uint32_t *outIds,
    uint32_t outCap
) {
    if (spanLen == 0u || outCap == 0u) return 0u;
    @autoreleasepool {
        NSString *ns = [[NSString alloc] initWithBytes:span length:spanLen encoding:NSUTF8StringEncoding];
        if (!ns) {
            return bpe_merge_piece(enc, (const uint8_t *)span, spanLen, outIds, outCap);
        }
        NSString *norm = [ns precomposedStringWithCanonicalMapping];
        NSRegularExpression *re = bpe_pre_regex();
        NSArray<NSTextCheckingResult *> *matches =
            [re matchesInString:norm options:0 range:NSMakeRange(0, norm.length)];
        uint32_t total = 0u;
        for (NSTextCheckingResult *m in matches) {
            if (total >= outCap) break;
            NSString *sub = [norm substringWithRange:m.range];
            NSData *utf8Data = [sub dataUsingEncoding:NSUTF8StringEncoding];
            if (!utf8Data || utf8Data.length == 0) continue;
            total += bpe_merge_piece(
                enc,
                (const uint8_t *)utf8Data.bytes,
                (size_t)utf8Data.length,
                outIds + total,
                outCap - total
            );
        }
        return total;
    }
}

/* `trusted` marks bytes that come from template markup; NULL means the whole text is trusted. */
static uint32_t bpe_encode_masked(const BpeEncoder *enc, const char *utf8, size_t totalLen, const uint8_t *trusted,
                                  uint32_t *outIds, uint32_t maxIds) {
    uint32_t count = 0u;
    size_t spanStart = 0u;
    size_t pos = 0u;

    while (pos < totalLen && count < maxIds) {
        int matchedIdx = -1;
        for (uint32_t s = 0; s < enc->numSpecial; s++) {
            uint32_t sLen = enc->specials[s].strLen;
            if (sLen == 0u || pos + sLen > totalLen) continue;
            if (memcmp(utf8 + pos, enc->specialBlob + enc->specials[s].strOff, sLen) != 0) continue;
            if (trusted && (bpe_special_flags(enc, s) & BPE_SPECIAL_CONTROL) != 0u) {
                int allTrusted = 1;
                for (uint32_t k = 0; k < sLen && allTrusted; k++) allTrusted = trusted[pos + k];
                if (!allTrusted) continue;
            }
            matchedIdx = (int)s;
            break;
        }
        if (matchedIdx >= 0) {
            if (pos > spanStart) {
                count += bpe_encode_normal_span(
                    enc, utf8 + spanStart, pos - spanStart, outIds + count, maxIds - count
                );
            }
            if (count < maxIds) outIds[count++] = enc->specials[matchedIdx].tokenId;
            pos += enc->specials[matchedIdx].strLen;
            spanStart = pos;
        } else {
            pos++;
        }
    }
    if (pos > spanStart && count < maxIds) {
        count += bpe_encode_normal_span(
            enc, utf8 + spanStart, pos - spanStart, outIds + count, maxIds - count
        );
    }
    return count;
}

uint32_t bpe_encode(const BpeEncoder *enc, const char *utf8, uint32_t *outIds, uint32_t maxIds) {
    if (!enc || !enc->loaded || !utf8 || !outIds || maxIds == 0u) return 0u;
    return bpe_encode_masked(enc, utf8, strlen(utf8), NULL, outIds, maxIds);
}

uint32_t bpe_encode_segments(const BpeEncoder *enc, const BpeSegment *segs, size_t nSegs,
                             uint32_t *outIds, uint32_t maxIds) {
    if (!enc || !enc->loaded || !segs || !outIds || maxIds == 0u) return 0u;
    size_t total = 0u;
    for (size_t i = 0; i < nSegs; i++) total += segs[i].len;
    char *text = (char *)malloc(total + 1u);
    uint8_t *trusted = (uint8_t *)malloc(total + 1u);
    if (!text || !trusted) {
        free(text);
        free(trusted);
        return 0u;
    }
    size_t off = 0u;
    for (size_t i = 0; i < nSegs; i++) {
        memcpy(text + off, segs[i].text, segs[i].len);
        memset(trusted + off, segs[i].trusted ? 1 : 0, segs[i].len);
        off += segs[i].len;
    }
    text[total] = 0;
    uint32_t n = bpe_encode_masked(enc, text, total, trusted, outIds, maxIds);
    free(text);
    free(trusted);
    return n;
}

int bpe_effort_index(const char *effort) {
    if (!effort) return -1;
    if (strcmp(effort, "low") == 0) return 0;
    if (strcmp(effort, "medium") == 0) return 1;
    if (strcmp(effort, "high") == 0) return 2;
    return -1;
}

const char *bpe_effort_name(int effortIdx) {
    static const char *kNames[3] = { "low", "medium", "high" };
    return (effortIdx >= 0 && effortIdx < 3) ? kNames[effortIdx] : "off";
}

static const char *effort_hint_by_idx(int effortIdx) {
    static const char *kHints[3] = {
        "Keep internal reasoning brief and direct (a few concise steps) before answering.",
        "Think carefully through the key steps before giving a clear final answer.",
        "Reason thoroughly, verify edge cases and alternatives deeply before concluding."
    };
    return (effortIdx >= 0 && effortIdx < 3) ? kHints[effortIdx] : NULL;
}

static const char *effort_hint_c(const char *effort) {
    return effort_hint_by_idx(bpe_effort_index(effort));
}

uint32_t bpe_encode_effort_prefix(const BpeEncoder *enc, int effortIdx, uint32_t *outIds, uint32_t maxIds) {
    if (!enc || !enc->loaded || !outIds || maxIds == 0u) return 0u;
    const char *hint = effort_hint_by_idx(effortIdx);
    if (!hint) return 0u;
    char buf[512];
    if (enc->chatTemplateKind == 1u) {
        snprintf(buf, sizeof(buf),
                 "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|>",
                 hint);
    } else if (enc->chatTemplateKind == 2u) {
        snprintf(buf, sizeof(buf), "%s\n\n", hint);
    } else {
        snprintf(buf, sizeof(buf), "<|im_start|>system\n%s<|im_end|>\n", hint);
    }
    return bpe_encode(enc, buf, outIds, maxIds);
}

#define CHAT_MAX_SEGS 16

typedef struct {
    BpeSegment segs[CHAT_MAX_SEGS];
    size_t n;
} ChatSegments;

static void chat_add(ChatSegments *c, const char *text, int trusted) {
    if (!text || !*text || c->n >= CHAT_MAX_SEGS) return;
    c->segs[c->n].text = text;
    c->segs[c->n].len = strlen(text);
    c->segs[c->n].trusted = trusted;
    c->n++;
}

#define CHAT_MARKUP(c, s) chat_add((c), (s), 1)
#define CHAT_CONTENT(c, s) chat_add((c), (s), 0)

/* System block body: the caller's system prompt (untrusted) followed by the engine's effort hint. */
static void chat_add_system_body(ChatSegments *c, const char *systemPrompt, const char *hint) {
    int hasSys = systemPrompt && *systemPrompt;
    CHAT_CONTENT(c, systemPrompt);
    if (hasSys && hint) CHAT_MARKUP(c, "\n\n");
    CHAT_MARKUP(c, hint);
}

/* Builds the prompt for one user turn. With skipSystem the system block is omitted (it was encoded
 * separately as an effort prefix). */
static void chat_build(ChatSegments *c, uint32_t templateKind, const char *systemPrompt, const char *userPrompt,
                       int enableThinking, const char *effort, int skipSystem) {
    memset(c, 0, sizeof(*c));
    const char *u = userPrompt ? userPrompt : "";
    const char *hint = enableThinking ? effort_hint_c(effort) : NULL;
    int hasSystem = !skipSystem && ((systemPrompt && *systemPrompt) || hint);
    if (templateKind == 1u) {
        /* Llama-3 */
        if (!skipSystem) CHAT_MARKUP(c, "<|begin_of_text|>");
        if (hasSystem) {
            CHAT_MARKUP(c, "<|start_header_id|>system<|end_header_id|>\n\n");
            chat_add_system_body(c, systemPrompt, hint);
            CHAT_MARKUP(c, "<|eot_id|>");
        }
        CHAT_MARKUP(c, "<|start_header_id|>user<|end_header_id|>\n\n");
        CHAT_CONTENT(c, u);
        CHAT_MARKUP(c, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    } else if (templateKind == 2u) {
        /* Raw */
        if (hasSystem) {
            chat_add_system_body(c, systemPrompt, hint);
            CHAT_MARKUP(c, "\n\n");
        }
        CHAT_CONTENT(c, u);
    } else {
        /* ChatML (default, Qwen3.8) */
        if (hasSystem) {
            CHAT_MARKUP(c, "<|im_start|>system\n");
            chat_add_system_body(c, systemPrompt, hint);
            CHAT_MARKUP(c, "<|im_end|>\n");
        }
        CHAT_MARKUP(c, "<|im_start|>user\n");
        CHAT_CONTENT(c, u);
        CHAT_MARKUP(c, "<|im_end|>\n<|im_start|>assistant\n");
        if (!enableThinking) CHAT_MARKUP(c, "<think>\n\n</think>\n\n");
    }
}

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
) {
    if (!enc || !enc->loaded || !outIds || maxIds == 0u) return 0u;
    ChatSegments c;
    int eIdx = enableThinking ? bpe_effort_index(effort) : -1;
    if ((!systemPrompt || !*systemPrompt) && eIdx >= 0 && effortLen[eIdx] > 0u && effortLen[eIdx] < maxIds) {
        /* The system block is exactly the cached effort prefix. */
        uint32_t pLen = effortLen[eIdx];
        memcpy(outIds, effortVec[eIdx], (size_t)pLen * sizeof(uint32_t));
        chat_build(&c, enc->chatTemplateKind, NULL, userPrompt, enableThinking, effort, 1);
        return pLen + bpe_encode_segments(enc, c.segs, c.n, outIds + pLen, maxIds - pLen);
    }
    chat_build(&c, enc->chatTemplateKind, systemPrompt, userPrompt, enableThinking, effort, 0);
    return bpe_encode_segments(enc, c.segs, c.n, outIds, maxIds);
}

char *bpe_format_chat(
    uint32_t templateKind,
    const char *systemPrompt,
    const char *userPrompt,
    int enableThinking,
    const char *effort
) {
    ChatSegments c;
    chat_build(&c, templateKind, systemPrompt, userPrompt, enableThinking, effort, 0);
    size_t total = 0u;
    for (size_t i = 0; i < c.n; i++) total += c.segs[i].len;
    char *out = (char *)malloc(total + 1u);
    if (!out) return NULL;
    size_t off = 0u;
    for (size_t i = 0; i < c.n; i++) {
        memcpy(out + off, c.segs[i].text, c.segs[i].len);
        off += c.segs[i].len;
    }
    out[total] = 0;
    return out;
}
