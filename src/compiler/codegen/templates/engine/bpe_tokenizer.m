#include "bpe_tokenizer.h"
#import <CoreFoundation/CoreFoundation.h>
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
    if (magic != BPE_MAGIC || version < 1u || version > BPE_VERSION ||
        tableCap == 0u || (tableCap & (tableCap - 1u)) != 0u || tableCap > (1u << 28)) {
        return -1;
    }
    size_t slotsBytes = (size_t)tableCap * sizeof(BpeMergeSlot);
    size_t specsBytes = (size_t)numSpec * sizeof(BpeSpecialEntry);
    size_t planOff = hdrBytes + slotsBytes + specsBytes + (size_t)blobBytes;
    if (numSpec > 65536u || planOff > size || (version >= 3u && size - planOff < 16u)) return -1;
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
    enc->pretokenizerId = BPE_PRETOK_CUSTOM;
    enc->normalizerId = BPE_NORM_NFC;
    if (version >= 3u) {
        uint32_t pt = 0, norm = 0, patLen = 0, reserved = 0;
        memcpy(&pt, data + planOff + 0, 4);
        memcpy(&norm, data + planOff + 4, 4);
        memcpy(&patLen, data + planOff + 8, 4);
        memcpy(&reserved, data + planOff + 12, 4);
        (void)reserved;
        if (pt > BPE_PRETOK_NONE || norm > BPE_NORM_NFKC || 16u + (size_t)patLen > size - planOff) {
            return -1;
        }
        enc->pretokenizerId = pt;
        enc->normalizerId = norm;
        enc->pretokenizerPattern = (const char *)(data + planOff + 16);
        enc->pretokenizerPatternLen = patLen;
    }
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

/* ---- UTF-8 classification used by the Qwen2/Llama3 scanners ---- */

static size_t bpe_utf8_next(const uint8_t *s, size_t len, size_t pos, uint32_t *cp) {
    uint8_t c = s[pos];
    if (c < 0x80u) {
        *cp = c;
        return 1u;
    }
    size_t need = (c >= 0xF0u) ? 3u : (c >= 0xE0u) ? 2u : (c >= 0xC0u) ? 1u : 0u;
    if (need == 0u || pos + need >= len) {
        *cp = c;
        return 1u;
    }
    uint32_t v = (need == 1u) ? (c & 0x1Fu) : (need == 2u) ? (c & 0x0Fu) : (c & 0x07u);
    for (size_t i = 1u; i <= need; i++) v = (v << 6) | (s[pos + i] & 0x3Fu);
    *cp = v;
    return need + 1u;
}

static int bpe_cs_has(CFCharacterSetRef set, uint32_t cp) {
    return CFCharacterSetIsLongCharacterMember(set, (UTF32Char)cp) ? 1 : 0;
}

static int bpe_is_mark(uint32_t cp) {
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetNonBase), cp);
}

/* CoreFoundation's Letter set includes combining marks; strip them for \p{L}. */
static int bpe_is_letter(uint32_t cp) {
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetLetter), cp) && !bpe_is_mark(cp);
}

static int bpe_is_number(uint32_t cp) {
    if (bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetDecimalDigit), cp)) return 1;
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetAlphaNumeric), cp) &&
           !bpe_is_letter(cp) && !bpe_is_mark(cp);
}

static int bpe_is_space(uint32_t cp) {
    return bpe_cs_has(CFCharacterSetGetPredefined(kCFCharacterSetWhitespaceAndNewline), cp);
}

static int bpe_is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

static int bpe_contraction(const uint8_t *s, size_t len, size_t pos, int llama3, size_t *end) {
    if (pos + 1u >= len || s[pos] != '\'') return 0;
    uint8_t c = (uint8_t)(s[pos + 1u] | 0x20u);
    if (llama3) {
        if (c == 's' || c == 't' || c == 'm' || c == 'd') {
            *end = pos + 2u;
            return 1;
        }
        if ((c == 'r' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
            (c == 'v' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
            (c == 'l' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'l')) {
            *end = pos + 3u;
            return 1;
        }
        return 0;
    }
    if ((c == 'r' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
        (c == 'v' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'e') ||
        (c == 'l' && pos + 2u < len && (s[pos + 2u] | 0x20u) == 'l')) {
        *end = pos + 3u;
        return 1;
    }
    if (c == 's' || c == 't' || c == 'm' || c == 'd') {
        *end = pos + 2u;
        return 1;
    }
    return 0;
}

static size_t bpe_run(const uint8_t *s, size_t len, size_t pos, int marks) {
    while (pos < len) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, pos, &cp);
        if (!bpe_is_letter(cp) && !(marks && bpe_is_mark(cp))) break;
        pos += n;
    }
    return pos;
}

static size_t bpe_numbers(const uint8_t *s, size_t len, size_t pos, uint32_t maxCount) {
    uint32_t count = 0;
    while (pos < len && count < maxCount) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, pos, &cp);
        if (!bpe_is_number(cp)) break;
        pos += n;
        count++;
    }
    return pos;
}

static size_t bpe_punct(const uint8_t *s, size_t len, size_t pos, int marks) {
    size_t p = (pos < len && s[pos] == ' ') ? pos + 1u : pos;
    size_t start = p;
    while (p < len) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, p, &cp);
        if (bpe_is_space(cp) || bpe_is_letter(cp) || bpe_is_number(cp) ||
            (marks && bpe_is_mark(cp))) {
            break;
        }
        p += n;
    }
    if (p == start) return pos;
    while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
    return p;
}

static size_t bpe_whitespace_run(const uint8_t *s, size_t len, size_t pos, size_t *lastStart) {
    size_t p = pos;
    size_t last = pos;
    while (p < len) {
        uint32_t cp = 0;
        size_t n = bpe_utf8_next(s, len, p, &cp);
        if (!bpe_is_space(cp)) break;
        last = p;
        p += n;
    }
    *lastStart = last;
    return p;
}

/* Match the first scanning alternative at pos; returns new byte offset. */
static size_t bpe_scan_one(const uint8_t *s, size_t len, size_t pos, int llama3) {
    size_t end = pos;
    if (bpe_contraction(s, len, pos, llama3, &end)) return end;
    uint32_t cp = 0;
    size_t n = bpe_utf8_next(s, len, pos, &cp);
    if (bpe_is_letter(cp) || (!llama3 && bpe_is_mark(cp))) {
        return bpe_run(s, len, pos, !llama3);
    }
    if (!llama3 && bpe_is_number(cp)) return pos + n;
    if (llama3 && bpe_is_number(cp)) return bpe_numbers(s, len, pos, 3u);
    if (!bpe_is_newline(cp) && !bpe_is_letter(cp) && !bpe_is_number(cp) &&
        pos + n < len) {
        uint32_t nextCp = 0;
        size_t nextLen = bpe_utf8_next(s, len, pos + n, &nextCp);
        if (bpe_is_letter(nextCp) || (!llama3 && bpe_is_mark(nextCp))) {
            return bpe_run(s, len, pos + n, !llama3);
        }
        (void)nextLen;
    }
    end = bpe_punct(s, len, pos, !llama3);
    if (end > pos) return end;
    size_t lastWs = pos;
    size_t ws = bpe_whitespace_run(s, len, pos, &lastWs);
    if (ws > pos) {
        size_t lastNl = pos;
        for (size_t i = pos; i < ws; i++) {
            if (s[i] == '\r' || s[i] == '\n') lastNl = i + 1u;
        }
        if (lastNl > pos) return lastNl;
        if (ws == len) return ws;
        return (lastWs > pos) ? lastWs : ws;
    }
    return pos + n;
}

static uint32_t bpe_scan_span(
    const BpeEncoder *enc,
    const uint8_t *bytes,
    size_t len,
    int llama3,
    uint32_t *outIds,
    uint32_t outCap
) {
    uint32_t total = 0u;
    size_t pos = 0u;
    while (pos < len && total < outCap) {
        size_t end = bpe_scan_one(bytes, len, pos, llama3);
        if (end <= pos) end = pos + 1u;
        total += bpe_merge_piece(enc, bytes + pos, end - pos, outIds + total, outCap - total);
        pos = end;
    }
    return total;
}

static uint32_t bpe_encode_regex_span(
    const BpeEncoder *enc,
    NSString *norm,
    uint32_t *outIds,
    uint32_t outCap
) {
    NSRegularExpression *re = bpe_pre_regex();
    if (enc->pretokenizerId == BPE_PRETOK_CUSTOM && enc->pretokenizerPatternLen > 0u) {
        NSString *pat = [[NSString alloc] initWithBytes:enc->pretokenizerPattern
                                                 length:enc->pretokenizerPatternLen
                                               encoding:NSUTF8StringEncoding];
        NSError *err = nil;
        if (pat) re = [NSRegularExpression regularExpressionWithPattern:pat options:0 error:&err];
    }
    if (!re) return 0u;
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
        NSString *norm = ns;
        if (enc->normalizerId == BPE_NORM_NFC) {
            norm = [ns precomposedStringWithCanonicalMapping];
        } else if (enc->normalizerId == BPE_NORM_NFKC) {
            norm = [ns precomposedStringWithCompatibilityMapping];
        }
        NSData *utf8Data = [norm dataUsingEncoding:NSUTF8StringEncoding];
        if (!utf8Data) {
            return bpe_merge_piece(enc, (const uint8_t *)span, spanLen, outIds, outCap);
        }
        const uint8_t *bytes = (const uint8_t *)utf8Data.bytes;
        size_t len = (size_t)utf8Data.length;
        if (enc->pretokenizerId == BPE_PRETOK_QWEN2) {
            return bpe_scan_span(enc, bytes, len, 0, outIds, outCap);
        }
        if (enc->pretokenizerId == BPE_PRETOK_LLAMA3) {
            return bpe_scan_span(enc, bytes, len, 1, outIds, outCap);
        }
        if (enc->pretokenizerId == BPE_PRETOK_NONE) {
            return bpe_merge_piece(enc, bytes, len, outIds, outCap);
        }
        return bpe_encode_regex_span(enc, norm, outIds, outCap);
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
