#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include "engine.h"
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
