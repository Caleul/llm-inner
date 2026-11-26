#include "serve_stdio.h"
#include "forward_pass.h"
#include "prefix_cache.h"
#include "utils.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void emit_token_cb(uint32_t tid, void *userData) {
    const char *idCStr = (const char *)userData;
    fprintf(stdout, "{\"type\":\"token\",\"id\":");
    json_escape_print(stdout, idCStr, strlen(idCStr));
    fprintf(stdout, ",\"tokenId\":%u}\n", tid);
    fflush(stdout);
}

static void emit_error(const char *idCStr, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void emit_error(const char *idCStr, const char *fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    fprintf(stdout, "{\"type\":\"error\",\"id\":");
    json_escape_print(stdout, idCStr, strlen(idCStr));
    fprintf(stdout, ",\"message\":");
    json_escape_print(stdout, msg, strlen(msg));
    fprintf(stdout, "}\n");
    fflush(stdout);
}

static int json_is_number(id v) {
    return [v isKindOfClass:[NSNumber class]] && CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID();
}

/* Optional numeric field: 0 when absent or null, 1 when a finite number, -1 otherwise. */
static int json_double(NSDictionary *d, NSString *key, double *out) {
    id v = d[key];
    if (!v || v == [NSNull null]) return 0;
    if (!json_is_number(v) || !isfinite([v doubleValue])) return -1;
    *out = [v doubleValue];
    return 1;
}

/* Optional integer field in [lo, hi]; same return convention as json_double. */
static int json_uint(NSDictionary *d, NSString *key, double lo, double hi, uint64_t *out) {
    id v = d[key];
    if (!v || v == [NSNull null]) return 0;
    if (!json_is_number(v)) return -1;
    if (!CFNumberIsFloatType((__bridge CFNumberRef)v)) {
        if ([v compare:@0] == NSOrderedAscending) return -1;
        uint64_t x = [v unsignedLongLongValue];
        if ((double)x < lo || (double)x > hi) return -1;
        *out = x;
        return 1;
    }
    double x = [v doubleValue];
    if (!isfinite(x) || x != floor(x) || x < lo || x > hi || x >= 18446744073709551616.0) return -1;
    *out = (uint64_t)x;
    return 1;
}

/* Every element must be an integer token id in [0, VOCAB). Returns the count, or -1 with the
 * offending index in *bad (maxCount when the array is too long). */
static long json_token_array(NSArray *arr, uint32_t *out, NSUInteger maxCount, NSUInteger *bad) {
    if ([arr count] > maxCount) {
        *bad = maxCount;
        return -1;
    }
    for (NSUInteger i = 0; i < [arr count]; i++) {
        id v = arr[i];
        double x = json_is_number(v) ? [v doubleValue] : -1.0;
        if (x != floor(x) || x < 0.0 || x >= (double)VOCAB) {
            *bad = i;
            return -1;
        }
        out[i] = (uint32_t)x;
    }
    return (long)[arr count];
}

static const char *serve_lmhead_str(int mode) {
    if (mode == LMHEAD_EXACT_I8) return "exact_i8";
    if (mode == LMHEAD_AUTO) return "auto";
    return "mips_i8";
}

/* Validates one request into req (promptIds/stopIds are caller buffers). Returns 0, or -1 after
 * emitting an error event. */
static int parse_request(EngineContext *ctx, NSDictionary *d, const char *idCStr, GenerateRequest *req,
                         uint32_t **outPrompt, uint32_t *stopIds, int *outExplicitSeed) {
    NSArray *tokArr = [d[@"tokens"] isKindOfClass:[NSArray class]] ? d[@"tokens"] : nil;
    if (!tokArr) {
        emit_error(idCStr, "\"tokens\" must be an array of token ids");
        return -1;
    }
    NSUInteger maxPrompt = ctx->cfg.maxCtx - 16u;
    if ([tokArr count] == 0 || [tokArr count] > maxPrompt) {
        emit_error(idCStr, "Prompt length %lu out of bounds for maxCtx=%u", (unsigned long)[tokArr count], ctx->cfg.maxCtx);
        return -1;
    }

    uint64_t maxTokens = 512u, cachePrefixLen = 0u, topK = 0u, seed = 0u;
    double temp = 0.0, topP = 1.0;
    int hasSeed = 0;
    const char *bad = NULL;
    if (json_uint(d, @"maxTokens", 1.0, (double)INT32_MAX, &maxTokens) < 0) bad = "maxTokens must be a positive integer";
    else if (json_uint(d, @"cachePrefixLen", 0.0, (double)[tokArr count], &cachePrefixLen) < 0) bad = "cachePrefixLen must be an integer in [0, len(tokens)]";
    else if (json_uint(d, @"topK", 0.0, (double)INT32_MAX, &topK) < 0) bad = "topK must be a non-negative integer";
    else if ((hasSeed = json_uint(d, @"seed", 0.0, 18446744073709551615.0, &seed)) < 0) bad = "seed must be a non-negative 64-bit integer";
    else if (json_double(d, @"temperature", &temp) < 0 || temp < 0.0 || temp > 2.0) bad = "temperature must be a number in [0, 2]";
    else if (json_double(d, @"topP", &topP) < 0 || topP <= 0.0 || topP > 1.0) bad = "topP must be a number in (0, 1]";
    if (bad) {
        emit_error(idCStr, "%s", bad);
        return -1;
    }
    int doSample = (temp > 1e-6 && topK != 1u) ? 1 : 0;
    if (doSample && ctx->cfg.lmHeadMode == LMHEAD_MIPS_I8) {
        emit_error(idCStr, "temperature > 0 needs --lmhead=exact_i8 or auto; this engine runs mips_i8, which is greedy-only");
        return -1;
    }

    id rawStops = d[@"stopTokens"];
    if (rawStops == [NSNull null]) rawStops = nil;
    if (rawStops && ![rawStops isKindOfClass:[NSArray class]]) {
        emit_error(idCStr, "stopTokens must be an array of token ids");
        return -1;
    }
    NSUInteger badIdx = 0;
    int nStops = 0;
    if (rawStops && [(NSArray *)rawStops count] > 0) {
        long n = json_token_array((NSArray *)rawStops, stopIds, 16u, &badIdx);
        if (n < 0) {
            emit_error(idCStr, "stopTokens[%lu] is not a token id in [0, %u), or there are more than 16",
                       (unsigned long)badIdx, (unsigned)VOCAB);
            return -1;
        }
        nStops = (int)n;
    } else {
        for (int si = 0; si < MODEL_NUM_EOS_TOKENS && nStops < 16; si++) stopIds[nStops++] = MODEL_EOS_TOKENS[si];
    }

    uint32_t promptLen = (uint32_t)[tokArr count];
    uint32_t *promptIds = (uint32_t *)malloc((size_t)promptLen * sizeof(uint32_t));
    if (!promptIds) {
        emit_error(idCStr, "out of memory");
        return -1;
    }
    if (json_token_array(tokArr, promptIds, promptLen, &badIdx) < 0) {
        emit_error(idCStr, "tokens[%lu] is not a token id in [0, %u)", (unsigned long)badIdx, (unsigned)VOCAB);
        free(promptIds);
        return -1;
    }

    if (outExplicitSeed) *outExplicitSeed = (hasSeed > 0) ? 1 : 0;
    uint64_t rngState = (hasSeed > 0) ? seed : ctx->rngState;
    memset(req, 0, sizeof(*req));
    req->promptIds = promptIds;
    req->promptLen = promptLen;
    req->cachePrefixLen = (uint32_t)cachePrefixLen;
    req->maxTokens = (int)maxTokens;
    req->stopTokens = stopIds;
    req->numStopTokens = nStops;
    req->temperature = (float)temp;
    req->topP = (float)topP;
    req->topK = (int)(topK > VOCAB ? VOCAB : topK);
    req->rngState = rngState;
    req->doSample = doSample;
    *outPrompt = promptIds;
    return 0;
}

int engine_serve_stdio(EngineContext *ctx) {
    double tWarm0 = now_ms();
    engine_warmup_gpu(ctx);
    prefix_cache_prewarm_efforts(ctx);
    double totalLoadSec = (ctx->loadMs + (now_ms() - tWarm0)) / 1000.0;

    fprintf(stdout,
            "{\"type\":\"ready\",\"model\":\"%s\",\"mode\":\"%s\",\"lmhead\":\"%s\",\"maxCtx\":%u,\"prefillB\":%u,\"mlock\":%s,\"lockedGB\":%.2f,\"prefixCacheSlots\":%d,\"prewarmedEfforts\":%d,\"prewarmedPrefixes\":%d,\"residency\":\"%s\",\"weights\":\"%s\",\"rssGB\":%.2f,\"loadSec\":%.2f}\n",
            MODEL_NAME,
            ctx->cfg.modeStr,
            serve_lmhead_str(ctx->cfg.lmHeadMode),
            ctx->cfg.maxCtx,
            ctx->cfg.prefillB,
            ctx->cfg.useMlock ? "true" : "false",
            ctx->lockedBytes / 1e9,
            ctx->prefixCache.maxSlots,
            ctx->prefixCache.prewarmedEfforts,
            ctx->prefixCache.prewarmedPrefixes,
            ctx->residencySet ? "pinned" : "standard",
            ctx->usingBundle ? "bundle" : "dir",
            get_rss_gb(),
            totalLoadSec);
    fflush(stdout);

    char *line = NULL;
    size_t lineCap = 0;
    ssize_t lineLen = 0;

    while ((lineLen = getline(&line, &lineCap, stdin)) != -1) {
        @autoreleasepool {
            if (lineLen <= 0) continue;
            NSData *rawData = [NSData dataWithBytes:line length:(NSUInteger)lineLen];
            NSError *jErr = nil;
            id parsed = [NSJSONSerialization JSONObjectWithData:rawData options:0 error:&jErr];
            if (![parsed isKindOfClass:[NSDictionary class]]) {
                emit_error("", "Invalid JSON request");
                continue;
            }
            NSDictionary *reqDict = (NSDictionary *)parsed;
            id rawId = reqDict[@"id"];
            if (rawId && ![rawId isKindOfClass:[NSString class]]) {
                emit_error("", "\"id\" must be a string");
                continue;
            }
            const char *idCStr = rawId ? [(NSString *)rawId UTF8String] : "";

            GenerateRequest genReq;
            uint32_t *promptIds = NULL;
            uint32_t stopIds[16];
            int explicitSeed = 0;
            if (parse_request(ctx, reqDict, idCStr, &genReq, &promptIds, stopIds, &explicitSeed) != 0) continue;
            genReq.onToken = emit_token_cb;
            genReq.onTokenUser = (void *)idCStr;
            genReq.outTokens = NULL;

            GenerateResult res = engine_generate(ctx, &genReq);
            if (!explicitSeed) ctx->rngState = res.rngState;
            uint32_t promptLen = genReq.promptLen;
            free(promptIds);

            int decCount = (res.numGenerated > 1) ? (res.numGenerated - 1) : 0;
            double decTokSec = (decCount > 0 && res.decodeMs > 0.0) ? ((double)decCount * 1000.0 / res.decodeMs) : 0.0;
            double meanTokStep = (res.verSteps > 0) ? ((double)decCount / (double)res.verSteps) : 0.0;

            fprintf(stdout, "{\"type\":\"done\",\"id\":");
            json_escape_print(stdout, idCStr, strlen(idCStr));
            fprintf(stdout,
                    ",\"finishReason\":\"%s\",\"promptTokens\":%u,\"cachedTokens\":%u,\"cacheMode\":\"%s\",\"completionTokens\":%d,\"prefillMs\":%.2f,\"decodeMs\":%.2f,\"decodeTokSec\":%.2f,\"meanTokPerStep\":%.3f,\"rssGB\":%.2f}\n",
                    res.finishReason, promptLen, res.cachedPrefixTokens,
                    res.cacheMode ? res.cacheMode : "none",
                    res.numGenerated, res.prefillMs, res.decodeMs,
                    decTokSec, meanTokStep, get_rss_gb());
            fflush(stdout);
        }
    }
    free(line);
    return 0;
}
