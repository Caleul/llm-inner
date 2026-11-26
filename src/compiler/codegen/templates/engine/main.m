#include "bpe_tokenizer.h"
#include "engine_types.h"
#include "forward_pass.h"
#include "metal_runtime.h"
#include "prefix_cache.h"
#include "profiler.h"
#include "serve_stdio.h"
#include "utils.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <libgen.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *lmhead_mode_name(int mode) {
    if (mode == LMHEAD_EXACT_I8) return "exact_i8";
    if (mode == LMHEAD_AUTO) return "auto";
    return "mips_i8";
}

static const char *resolve_default_weights(void) {
    static char resolved[1024];
    char exePath[1024];
    uint32_t sz = (uint32_t)sizeof(exePath);
    if (_NSGetExecutablePath(exePath, &sz) == 0) {
        char copy[1024];
        strncpy(copy, exePath, sizeof(copy) - 1);
        copy[sizeof(copy) - 1] = 0;
        const char *dir = dirname(copy);
        struct stat st;
        snprintf(resolved, sizeof(resolved), "%s/../model.weights", dir);
        if (stat(resolved, &st) == 0) return resolved;
        snprintf(resolved, sizeof(resolved), "%s/../weights", dir);
        if (stat(resolved, &st) == 0) return resolved;
    }
    struct stat st;
    if (stat("model.weights", &st) == 0) return "model.weights";
    return "weights";
}

static const char *const USAGE =
    "Usage: engine [options]\n"
    "  --weights=<bundle|dir> --shaders-dir=<dir>\n"
    "  --mode=base|mtp3|mtp4|adaptive|tree6|tree8|mtp_auto|draft --draft-artifact=<dir> --draft-d=1..7 --lmhead=exact_i8|mips_i8|auto\n"
    "  --delta-mode=wy|seq --epilogue=0|1 --aot-zero-ulp=0|1\n"
    "  --mips-k=1..64 --ngram=0|1 --mitchell=0|1 --conf=<x>=0> --adapt-max=1..5\n"
    "  --max-ctx=256..16384 --prefill-b=1..MAX_PREFILL_B --prefix-cache=0..16\n"
    "  --prewarm-effort[=eager|lazy|off] --no-prewarm-effort --mlock --no-mlock --mlock-kv --no-mlock-kv\n"
    "  --serve-stdio | --profile | --tokenize=<text>\n"
    "  --prompt=<text> | --raw-prompt=<text> | --prompt-ids=<id,...> | --prompt-index=<n> (holdout benchmark)\n"
    "  --system=<text> --thinking --no-thinking --effort=low|medium|high|off --stop-ids=<id,...>\n"
    "  --gen=<n> --temp=0..2 --top-p=(0,1] --top-k=<n> --seed=<u64> --out=<report.json>\n";

/* Returns the value of "--name=value", or NULL when arg is a different option. */
static const char *opt_value(const char *arg, const char *name) {
    size_t n = strlen(name);
    return (strncmp(arg, name, n) == 0 && arg[n] == '=') ? arg + n + 1 : NULL;
}

static int parse_long_arg(const char *name, const char *v, long lo, long hi, long *out) {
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

static int parse_float_arg(const char *name, const char *v, float lo, float hi, int openLo, float *out) {
    char *end = NULL;
    errno = 0;
    float x = strtof(v, &end);
    if (!*v || *end || errno != 0 || !isfinite(x) || x < lo || (openLo && x == lo) || x > hi) {
        fprintf(stderr, "ERROR: %s=%s: expected a number in %s%g, %g]\n", name, v, openLo ? "(" : "[", lo, hi);
        return -1;
    }
    *out = x;
    return 0;
}

static int parse_mode(const char *v, EngineConfig *cfg) {
    static const char *const kModes[] = { "base", "mtp3", "mtp4", "adaptive", "tree6", "tree8", "mtp_auto", "draft" };
    for (int m = 0; m < (int)(sizeof(kModes) / sizeof(kModes[0])); m++) {
        if (strcmp(v, kModes[m]) != 0) continue;
        if (m > 0 && m != MODE_DRAFT && !HAS_MTP) {
            fprintf(stderr, "ERROR: --mode=%s needs an MTP head, %s has none\n", v, MODEL_NAME);
            return -1;
        }
        if ((m == 2 && MAX_B < 5) || (m == 4 && MAX_B < 6) || (m == 5 && MAX_B < 8)) {
            fprintf(stderr, "ERROR: --mode=%s requires larger MAX_B (compiled MAX_B=%d)\n", v, (int)MAX_B);
            return -1;
        }
        cfg->mode = m;
        cfg->modeStr = kModes[m];
        return 0;
    }
    fprintf(stderr, "ERROR: unknown --mode=%s\n", v);
    return -1;
}

static void set_default_config(EngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode = HAS_MTP ? 1 : 0;
    cfg->modeStr = HAS_MTP ? "mtp3" : "base";
    cfg->useNgram = HAS_MTP ? 1 : 0;
    cfg->useMitchell = 1;
    cfg->useDeltaWy = ENABLE_DELTANET_WY;
    cfg->useEpilogue = ENABLE_SB512_EPILOGUE;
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
    cfg->genTokens = 128;
    cfg->promptFilter = -1;
    cfg->prefillB = (MAX_PREFILL_B >= 256u) ? 256u : MAX_PREFILL_B;
    cfg->shadersDir = "src/shaders";
    cfg->topP = 1.0f;
}

static int parse_flag(const char *a, EngineConfig *cfg) {
    if (strcmp(a, "--mlock") == 0)                 cfg->useMlock = 1;
    else if (strcmp(a, "--no-mlock") == 0)         cfg->useMlock = 0;
    else if (strcmp(a, "--mlock-kv") == 0)         cfg->useMlockKv = 1;
    else if (strcmp(a, "--no-mlock-kv") == 0)      cfg->useMlockKv = 0;
    else if (strcmp(a, "--prewarm-effort") == 0)   cfg->prewarmEffort = PREWARM_EAGER;
    else if (strcmp(a, "--no-prewarm-effort") == 0) cfg->prewarmEffort = PREWARM_OFF;
    else if (strcmp(a, "--thinking") == 0)         cfg->enableThinking = 1;
    else if (strcmp(a, "--no-thinking") == 0)      cfg->enableThinking = 0;
    else if (strcmp(a, "--profile") == 0)          cfg->doProfile = 1;
    else if (strcmp(a, "--serve-stdio") == 0)      cfg->serveStdio = 1;
    else return 0;
    return 1;
}

static int parse_string_opt(const char *a, EngineConfig *cfg) {
    struct { const char *name; const char **dst; } kStrings[] = {
        { "--weights", &cfg->weightsDir },       { "--weights-dir", &cfg->weightsDir },
        { "--shaders-dir", &cfg->shadersDir },   { "--out", &cfg->outJson },
        { "--prompt", &cfg->promptText },        { "--raw-prompt", &cfg->rawPromptText },
        { "--prompt-ids", &cfg->promptIdsArg },  { "--stop-ids", &cfg->stopIdsArg },
        { "--system", &cfg->systemPrompt },      { "--tokenize", &cfg->tokenizeText },
        { "--collapse-weights", &cfg->collapseWeightsPath }, { "--dump-pair-io", &cfg->dumpPairIoArg },
        { "--draft-artifact", &cfg->draftArtifactDir },
    };
    for (size_t k = 0; k < sizeof(kStrings) / sizeof(kStrings[0]); k++) {
        const char *v = opt_value(a, kStrings[k].name);
        if (v) {
            *kStrings[k].dst = v;
            return 1;
        }
    }
    return 0;
}

/* Returns 1 when a matched, 0 when a is not an integer option, -1 on a bad value. */
static int parse_int_opt(const char *a, EngineConfig *cfg, int *explicitNgram) {
    struct { const char *name; int *dst; long lo, hi; } kInts[] = {
        { "--prefix-cache", &cfg->prefixCacheSlots, 0, 16 },
        { "--ngram", &cfg->useNgram, 0, 1 },
        { "--mitchell", &cfg->useMitchell, 0, 1 },
        { "--epilogue", &cfg->useEpilogue, 0, 1 },
        { "--aot-zero-ulp", &cfg->useAotZeroUlp, 0, 1 },
        { "--mips-k", &cfg->mipsK, 1, MIPS_MAX_K },
        { "--mtp-mips-k", &cfg->mtpMipsK, 4, MIPS_MAX_K },
        { "--pld-min", &cfg->pldMinN, 2, 6 },
        { "--pld-max-d", &cfg->pldMaxD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--adapt-max", &cfg->adaptMaxD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--draft-d", &cfg->draftDepth, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--gen", &cfg->genTokens, 1, 16384 },
        { "--prompt-index", &cfg->promptFilter, 0, INT_MAX },
        { "--top-k", &cfg->topK, 0, VOCAB },
    };
    for (size_t k = 0; k < sizeof(kInts) / sizeof(kInts[0]); k++) {
        const char *v = opt_value(a, kInts[k].name);
        if (!v) continue;
        long x = 0;
        if (parse_long_arg(kInts[k].name, v, kInts[k].lo, kInts[k].hi, &x) != 0) return -1;
        *kInts[k].dst = (int)x;
        if (kInts[k].dst == &cfg->useNgram) *explicitNgram = 1;
        return 1;
    }
    long x = 0;
    const char *v;
    if ((v = opt_value(a, "--max-ctx"))) {
        if (parse_long_arg("--max-ctx", v, 256, 16384, &x) != 0) return -1;
        cfg->maxCtx = (uint32_t)x;
    } else if ((v = opt_value(a, "--prefill-b"))) {
        if (parse_long_arg("--prefill-b", v, 1, MAX_PREFILL_B, &x) != 0) return -1;
        cfg->prefillB = (uint32_t)x;
    } else {
        return 0;
    }
    return 1;
}

/* Returns 1 when a matched, 0 when a is not one of these options, -1 on a bad value. */
static int parse_value_opt(const char *a, EngineConfig *cfg) {
    const char *v;
    if ((v = opt_value(a, "--mode"))) return parse_mode(v, cfg) == 0 ? 1 : -1;
    if ((v = opt_value(a, "--conf"))) return parse_float_arg("--conf", v, 0.0f, 1e6f, 0, &cfg->confThresh) == 0 ? 1 : -1;
    if ((v = opt_value(a, "--temp"))) return parse_float_arg("--temp", v, 0.0f, 2.0f, 0, &cfg->temperature) == 0 ? 1 : -1;
    if ((v = opt_value(a, "--top-p"))) return parse_float_arg("--top-p", v, 0.0f, 1.0f, 1, &cfg->topP) == 0 ? 1 : -1;
    if ((v = opt_value(a, "--delta-mode"))) {
        if (strcmp(v, "wy") == 0)       cfg->useDeltaWy = HAS_DELTANET ? 1 : 0;
        else if (strcmp(v, "seq") == 0) cfg->useDeltaWy = 0;
        else { fprintf(stderr, "ERROR: unknown --delta-mode=%s (wy|seq)\n", v); return -1; }
        return 1;
    }
    if ((v = opt_value(a, "--lmhead"))) {
        if (strcmp(v, "exact_i8") == 0)     cfg->lmHeadMode = LMHEAD_EXACT_I8;
        else if (strcmp(v, "mips_i8") == 0) cfg->lmHeadMode = LMHEAD_MIPS_I8;
        else if (strcmp(v, "auto") == 0)    cfg->lmHeadMode = LMHEAD_AUTO;
        else { fprintf(stderr, "ERROR: unknown --lmhead=%s\n", v); return -1; }
        return 1;
    }
    if ((v = opt_value(a, "--prewarm-effort"))) {
        if (strcmp(v, "eager") == 0)     cfg->prewarmEffort = PREWARM_EAGER;
        else if (strcmp(v, "lazy") == 0) cfg->prewarmEffort = PREWARM_LAZY;
        else if (strcmp(v, "off") == 0)  cfg->prewarmEffort = PREWARM_OFF;
        else { fprintf(stderr, "ERROR: unknown --prewarm-effort=%s\n", v); return -1; }
        return 1;
    }
    if ((v = opt_value(a, "--effort"))) {
        if (strcmp(v, "off") != 0 && bpe_effort_index(v) < 0) {
            fprintf(stderr, "ERROR: unknown --effort=%s (low|medium|high|off)\n", v);
            return -1;
        }
        cfg->effortArg = v;
        cfg->enableThinking = strcmp(v, "off") != 0;
        return 1;
    }
    if ((v = opt_value(a, "--seed"))) {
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

/* Returns 0 on success, 1 on a usage error, 2 after printing --help. */
static int parse_args(int argc, char **argv, EngineConfig *cfg) {
    set_default_config(cfg);
    int explicitNgram = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            fputs(USAGE, stdout);
            return 2;
        }
        if (parse_flag(a, cfg) || parse_string_opt(a, cfg)) continue;
        int rc = parse_int_opt(a, cfg, &explicitNgram);
        if (rc == 0) rc = parse_value_opt(a, cfg);
        if (rc < 0) return 1;
        if (rc == 0) {
            fprintf(stderr, "ERROR: unknown argument '%s'\n%s", a, USAGE);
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
    int nSources = (cfg->promptText != NULL) + (cfg->rawPromptText != NULL) + (cfg->promptIdsArg != NULL);
    if (nSources > 1) {
        fprintf(stderr, "ERROR: --prompt, --raw-prompt and --prompt-ids are mutually exclusive\n");
        return 1;
    }
    if (cfg->promptFilter >= 0 && (nSources > 0 || cfg->serveStdio)) {
        fprintf(stderr, "ERROR: --prompt-index selects a holdout benchmark prompt; it cannot be combined with a direct prompt or --serve-stdio\n");
        return 1;
    }

    if (!cfg->weightsDir) cfg->weightsDir = resolve_default_weights();
    int interactive = (cfg->serveStdio || nSources > 0);
    if (cfg->prefixCacheSlots < 0) cfg->prefixCacheSlots = cfg->serveStdio ? 5 : 0;
    if (cfg->prewarmEffort < 0) {
        cfg->prewarmEffort = (cfg->serveStdio && cfg->prefixCacheSlots > 0) ? PREWARM_LAZY : PREWARM_OFF;
    }
    if (cfg->maxCtx == 0u) cfg->maxCtx = interactive ? DEFAULT_SERVE_CTX : DEFAULT_BATCH_CTX;
    if (cfg->doProfile && cfg->maxCtx < MAX_PREFILL_B + 256u) cfg->maxCtx = MAX_PREFILL_B + 256u;
    if (cfg->temperature > 0.0f && cfg->lmHeadMode == LMHEAD_MIPS_I8) {
        fprintf(stderr, "WARN: --lmhead=mips_i8 only supports greedy decoding; --temp=%g is ignored\n", cfg->temperature);
    }
    return 0;
}

static int load_bundle_bpe(const char *path, BpeEncoder *enc) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return -1;
    }
    static uint8_t head[LMW_PAGE_SIZE];
    struct stat st;
    char err[256];
    size_t headLen = fread(head, 1, sizeof(head), f);
    if (fstat(fileno(f), &st) != 0 || lmw_validate_toc(head, headLen, (uint64_t)st.st_size, err, sizeof(err)) != 0) {
        fprintf(stderr, "ERROR: invalid LMW1 bundle %s: %s\n", path, err);
        fclose(f);
        return -1;
    }
    LmwHeader hdr;
    memcpy(&hdr, head, sizeof(hdr));
    int rc = -1;
    for (uint32_t i = 0; i < hdr.numEntries; i++) {
        LmwEntry e;
        memcpy(&e, head + sizeof(hdr) + (size_t)i * sizeof(e), sizeof(e));
        if (strcmp(e.name, "bpe_encoder.bin") != 0) continue;
        uint8_t *buf = (uint8_t *)malloc(e.size ? (size_t)e.size : 1u);
        if (buf && fseeko(f, (off_t)e.offset, SEEK_SET) == 0 && fread(buf, 1, (size_t)e.size, f) == (size_t)e.size &&
            bpe_load_mem(enc, buf, (size_t)e.size) == 0) {
            enc->ownedBuf = buf;
            rc = 0;
        } else {
            free(buf);
            fprintf(stderr, "ERROR: bpe_encoder.bin in %s is unreadable or invalid\n", path);
        }
        fclose(f);
        return rc;
    }
    fclose(f);
    fprintf(stderr, "ERROR: bpe_encoder.bin not found in %s\n", path);
    return -1;
}

static int run_tokenize_only(const EngineConfig *cfg) {
    BpeEncoder enc;
    memset(&enc, 0, sizeof(enc));
    struct stat st;
    if (stat(cfg->weightsDir, &st) == 0 && S_ISREG(st.st_mode)) {
        if (load_bundle_bpe(cfg->weightsDir, &enc) != 0) return 1;
    } else {
        char path[1024];
        snprintf(path, sizeof(path), "%s/bpe_encoder.bin", cfg->weightsDir);
        if (bpe_load_file(&enc, path) != 0) {
            fprintf(stderr, "ERROR: cannot load %s\n", path);
            return 1;
        }
    }
    const uint32_t cap = 65536u;
    uint32_t *ids = (uint32_t *)malloc((size_t)(cap + 1u) * sizeof(uint32_t));
    if (!ids) {
        bpe_free(&enc);
        return 1;
    }
    uint32_t n = bpe_encode(&enc, cfg->tokenizeText, ids, cap + 1u);
    if (n > cap) fprintf(stderr, "WARN: --tokenize output truncated to %u tokens\n", cap);
    for (uint32_t i = 0; i < n && i < cap; i++) {
        printf("%s%u", i ? "," : "", ids[i]);
    }
    printf("\n");
    free(ids);
    bpe_free(&enc);
    return 0;
}

static char *decode_tokens_to_text(const VocabDec *vocab, const uint32_t *ids, int count, size_t *outLen) {
    size_t cap = 16384, len = 0;
    char *txt = (char *)malloc(cap);
    if (!txt) return NULL;
    for (int i = 0; i < count; i++) {
        uint32_t tid = ids[i];
        if (tid >= vocab->vocabSize) continue;
        uint32_t o0 = vocab->offsets[tid], o1 = vocab->offsets[tid + 1];
        size_t l = o1 - o0;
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

/* Parses "a,b,c" token ids; every id must be < VOCAB and at most maxCount ids are accepted.
 * Returns the count, or -1 after printing why. */
static long parse_token_csv(const char *flag, const char *csv, uint32_t *out, uint32_t maxCount) {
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
            fprintf(stderr, "ERROR: %s: token id %.16s is out of range (VOCAB=%u)\n", flag, p, (unsigned)VOCAB);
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

static void stream_stdout_cb(uint32_t tid, void *userData) {
    const VocabDec *vocab = (const VocabDec *)userData;
    if (tid >= vocab->vocabSize) return;
    uint32_t o0 = vocab->offsets[tid], o1 = vocab->offsets[tid + 1];
    fwrite(vocab->blob + o0, 1, (size_t)(o1 - o0), stdout);
    fflush(stdout);
}

static int run_direct_prompt(EngineContext *ctx) {
    uint32_t maxPrompt = ctx->cfg.maxCtx - 16u;
    uint32_t *promptIds = (uint32_t *)malloc((size_t)ctx->cfg.maxCtx * sizeof(uint32_t));
    uint32_t promptLen = 0u;
    if (!promptIds) return 1;

    if (ctx->cfg.promptIdsArg) {
        long n = parse_token_csv("--prompt-ids", ctx->cfg.promptIdsArg, promptIds, maxPrompt);
        if (n < 0) {
            free(promptIds);
            return 1;
        }
        promptLen = (uint32_t)n;
    } else if (ctx->cfg.promptText || ctx->cfg.rawPromptText) {
        if (!ctx->bpe.loaded) {
            free(promptIds);
            fprintf(stderr, "ERROR: native BPE tokenizer (bpe_encoder.bin) not present in weights\n");
            return 1;
        }
        if (ctx->cfg.rawPromptText) {
            promptLen = bpe_encode(&ctx->bpe, ctx->cfg.rawPromptText, promptIds, maxPrompt + 1u);
        } else {
            promptLen = bpe_encode_chat_fast(
                &ctx->bpe,
                ctx->effortVec,
                ctx->effortVecLen,
                ctx->cfg.systemPrompt,
                ctx->cfg.promptText,
                ctx->cfg.enableThinking,
                ctx->cfg.effortArg,
                promptIds,
                maxPrompt + 1u
            );
        }
        if (promptLen > maxPrompt) {
            free(promptIds);
            fprintf(stderr, "ERROR: prompt is longer than %u tokens (--max-ctx=%u)\n", maxPrompt, ctx->cfg.maxCtx);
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
    if (ctx->cfg.stopIdsArg && *ctx->cfg.stopIdsArg) {
        long n = parse_token_csv("--stop-ids", ctx->cfg.stopIdsArg, stopIds, 16u);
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

    uint64_t rngState = ctx->cfg.hasSeed ? ctx->cfg.seed : ctx->rngState;
    GenerateRequest req;
    memset(&req, 0, sizeof(req));
    req.promptIds = promptIds;
    req.promptLen = promptLen;
    req.maxTokens = ctx->cfg.genTokens;
    req.stopTokens = stopIds;
    req.numStopTokens = nStops;
    req.temperature = ctx->cfg.temperature;
    req.topP = ctx->cfg.topP;
    req.topK = ctx->cfg.topK;
    req.rngState = rngState;
    req.doSample = (ctx->cfg.temperature > 1e-6f && ctx->cfg.topK != 1 && ctx->cfg.lmHeadMode != LMHEAD_MIPS_I8) ? 1 : 0;
    req.onToken = stream_stdout_cb;
    req.onTokenUser = (void *)&ctx->vocab;

    GenerateResult res = engine_generate(ctx, &req);
    if (!ctx->cfg.hasSeed) ctx->rngState = res.rngState;
    free(promptIds);
    fputc('\n', stdout);
    fflush(stdout);

    int decCount = (res.numGenerated > 1) ? (res.numGenerated - 1) : 0;
    double decTokSec = (decCount > 0 && res.decodeMs > 0.0) ? ((double)decCount * 1000.0 / res.decodeMs) : 0.0;
    double meanTokStep = (res.verSteps > 0) ? ((double)decCount / (double)res.verSteps) : 0.0;
    fprintf(stderr,
            "[metrics] prompt=%u tok (cached=%u %s) | gen=%d tok | prefill=%.1f ms | decode=%.1f ms (%.2f tok/s) | tok/step=%.3f | RSS=%.2f GB | Locked=%.2f GB\n",
            promptLen, res.cachedPrefixTokens, res.cacheMode ? res.cacheMode : "none",
            res.numGenerated, res.prefillMs, res.decodeMs, decTokSec,
            meanTokStep, get_rss_gb(), ctx->lockedBytes / 1e9);
    return 0;
}

static int run_holdout_benchmark(EngineContext *ctx) {
    uint32_t numPrompts = 0;
    Prompt *prompts = NULL;
    if (ctx->usingBundle) {
        const LmwEntry *pe = bundle_find_entry(ctx, "holdout_prompts.bin");
        if (!pe) {
            fprintf(stderr, "ERROR: missing holdout_prompts.bin in weights bundle\n");
            return 1;
        }
        prompts = load_prompts_mem(ctx->bundleBase + pe->offset, (size_t)pe->size, &numPrompts);
    } else {
        char promptPath[1024];
        snprintf(promptPath, sizeof(promptPath), "%s/holdout_prompts.bin", ctx->cfg.weightsDir);
        prompts = load_prompts(promptPath, &numPrompts);
    }
    if (!prompts) return 1;
    if (ctx->cfg.promptFilter >= (int)numPrompts) {
        fprintf(stderr, "ERROR: --prompt-index=%d but the holdout set has %u prompts\n", ctx->cfg.promptFilter, numPrompts);
        free_prompts(prompts, numPrompts);
        return 1;
    }

    const char *lmStr = lmhead_mode_name(ctx->cfg.lmHeadMode);
    FILE *jf = ctx->cfg.outJson ? fopen(ctx->cfg.outJson, "w") : NULL;
    if (ctx->cfg.outJson && !jf) {
        fprintf(stderr, "ERROR: cannot create %s\n", ctx->cfg.outJson);
        free_prompts(prompts, numPrompts);
        return 1;
    }
    if (jf) {
        fprintf(jf,
                "{\n  \"model\": \"%s\",\n  \"mode\": \"%s\",\n  \"lmhead\": \"%s\",\n  \"deltaMode\": \"%s\",\n  \"epilogue\": %d,\n  \"aotZeroUlp\": %d,\n  \"mipsK\": %d,\n  \"useNgram\": %d,\n  \"confThresh\": %.2f,\n  \"genTokens\": %d,\n  \"prompts\": [\n",
                MODEL_NAME, ctx->cfg.modeStr, lmStr,
                ctx->cfg.useDeltaWy ? "wy" : "seq", ctx->cfg.useEpilogue, ctx->cfg.useAotZeroUlp,
                ctx->cfg.mipsK, ctx->cfg.useNgram, ctx->cfg.confThresh, ctx->cfg.genTokens);
    }

    double totDecMs = 0.0, totMtpMs = 0.0, totVerMs = 0.0;
    int totDecToks = 0, totVerSteps = 0, totDraftProp = 0, totDraftAcc = 0;
    int totNgProp = 0, totNgAcc = 0, totAltWins = 0, printedPrompts = 0;
    uint32_t *genIds = (uint32_t *)malloc((size_t)(ctx->cfg.genTokens + 16) * sizeof(uint32_t));
    if (!genIds) {
        if (jf) fclose(jf);
        free_prompts(prompts, numPrompts);
        return 1;
    }

    for (uint32_t pi = 0; pi < numPrompts; pi++) {
        if (ctx->cfg.promptFilter >= 0 && (int)pi != ctx->cfg.promptFilter) continue;
        Prompt *P = &prompts[pi];

        GenerateRequest req;
        memset(&req, 0, sizeof(req));
        req.promptIds = P->ids;
        req.promptLen = P->len;
        req.maxTokens = ctx->cfg.genTokens;
        req.stopTokens = NULL;
        req.numStopTokens = 0;
        req.outTokens = genIds;
        req.rngState = ctx->rngState;

        GenerateResult res = engine_generate(ctx, &req);
        ctx->rngState = res.rngState;
        int decCount = (res.numGenerated > 1) ? (res.numGenerated - 1) : 1;
        double msPerTok = res.decodeMs / (double)decCount;
        double tokPerSec = 1000.0 / msPerTok;
        uint32_t tokHash = fnv1a_tokens(genIds, res.numGenerated);
        size_t txtLen = 0;
        char *genTxt = decode_tokens_to_text(&ctx->vocab, genIds, res.numGenerated, &txtLen);
        if (!genTxt) {
            genTxt = strdup("");
            txtLen = 0;
        }

        printf("\n--- Prompt [%u] %s (prompt=%u tok, gen=%d tok, hash=0x%08x) ---\n",
               pi, P->name, P->len, res.numGenerated, tokHash);
        printf("  Prefill: %.1f ms (%.1f tok/s) | Decode (%d tok): %.1f ms -> %.2f ms/tok (%.2f tok/s)\n",
               res.prefillMs, (double)P->len * 1000.0 / res.prefillMs,
               decCount, res.decodeMs, msPerTok, tokPerSec);
        printf("  Steps=%d | E[tok/step]=%.3f | MTP_acc=%d/%d | NGram_acc=%d/%d | Commits=%d | B1/2/3/4=%d/%d/%d/%d | Ver=%.2f ms/step | MTP=%.2f ms/step\n",
               res.verSteps,
               res.verSteps ? ((double)decCount / (double)res.verSteps) : 0.0,
               res.draftAcc, res.draftProp, res.ngAcc, res.ngProp, res.commitSteps,
               res.bHist[0], res.bHist[1], res.bHist[2], res.bHist[3],
               res.verSteps ? (res.verMs / (double)res.verSteps) : 0.0,
               res.verSteps ? (res.mtpMs / (double)res.verSteps) : 0.0);
        printf("  TEXT:\n%s\n", genTxt);

        if (jf) {
            if (printedPrompts > 0) fprintf(jf, ",\n");
            fprintf(jf,
                    "    {\n      \"name\": \"%s\",\n      \"tokenHash\": \"0x%08x\",\n      \"decodeMs\": %.2f,\n      \"decodeMsPerTok\": %.2f,\n      \"decodeTokSec\": %.2f,\n      \"verSteps\": %d,\n      \"meanTokPerStep\": %.3f,\n      \"mtpAcc\": %d,\n      \"mtpProp\": %d,\n      \"ngAcc\": %d,\n      \"ngProp\": %d,\n      \"altWins\": %d,\n      \"verMsPerStep\": %.2f,\n      \"mtpMsPerStep\": %.2f,\n      \"generatedText\": ",
                    P->name, tokHash, res.decodeMs, msPerTok, tokPerSec, res.verSteps,
                    res.verSteps ? ((double)decCount / (double)res.verSteps) : 0.0,
                    res.draftAcc, res.draftProp, res.ngAcc, res.ngProp, res.altWins,
                    res.verSteps ? (res.verMs / (double)res.verSteps) : 0.0,
                    res.verSteps ? (res.mtpMs / (double)res.verSteps) : 0.0);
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
    double avgTokS  = (avgMsTok > 0.0) ? (1000.0 / avgMsTok) : 0.0;
    double meanTokStep = (totVerSteps > 0) ? ((double)totDecToks / (double)totVerSteps) : 0.0;
    double lmStepBytes = (ctx->cfg.lmHeadMode == LMHEAD_EXACT_I8) ? ((double)VOCAB * HIDDEN) : 0.073e9;
    double mtpStepCalls = (ctx->cfg.mode == 4) ? 3.0 :
                          ((ctx->cfg.mode == 5) ? 4.0 :
                          (totVerSteps ? ((double)totDraftProp / (double)totVerSteps) : 0.0));
    double effReadGB = (meanTokStep > 0.0)
        ? ((ctx->totalLayerBytes + lmStepBytes + mtpStepCalls * (ctx->mtpBytes + 0.045e9)) / meanTokStep / 1e9)
        : 0.0;

    printf("\n=== SUMMARY (%s | mode=%s | lmhead=%s | delta=%s | epilogue=%d | NGram=%d) ===\n",
           MODEL_NAME, ctx->cfg.modeStr, lmStr,
           ctx->cfg.useDeltaWy ? "wy" : "seq", ctx->cfg.useEpilogue, ctx->cfg.useNgram);
    printf("  Aggregate Decode: %d tokens in %.1f ms -> %.2f ms/tok (%.2f tok/s REAL!)\n",
           totDecToks, totDecMs, avgMsTok, avgTokS);
    printf("  Mean tok/step: %.3f | Ver=%.2f ms/step | MTP=%.2f ms/step | AltWins=%d | EffRead=%.2f GB/tok | RSS=%.2f GB\n",
           meanTokStep,
           totVerSteps ? (totVerMs / totVerSteps) : 0.0,
           totVerSteps ? (totMtpMs / totVerSteps) : 0.0,
           totAltWins, effReadGB, get_rss_gb());
    if (jf) {
        fprintf(jf,
                "\n  ],\n  \"summary\": {\n    \"avgMsPerTok\": %.2f,\n    \"avgTokSec\": %.2f,\n    \"meanTokPerStep\": %.3f,\n    \"verMsPerStep\": %.2f,\n    \"mtpMsPerStep\": %.2f,\n    \"altWins\": %d,\n    \"effReadGBPerTok\": %.2f,\n    \"rssGB\": %.2f\n  }\n}\n",
                avgMsTok, avgTokS, meanTokStep,
                totVerSteps ? (totVerMs / totVerSteps) : 0.0,
                totVerSteps ? (totMtpMs / totVerSteps) : 0.0,
                totAltWins, effReadGB, get_rss_gb());
        if (fclose(jf) != 0) {
            fprintf(stderr, "ERROR: failed writing %s\n", ctx->cfg.outJson);
            return 1;
        }
    }
    return 0;
}

#ifndef COMPILE_DRAFT_LIB
int main(int argc, char **argv) {
    @autoreleasepool {
        EngineConfig cfg;
        int argRc = parse_args(argc, argv, &cfg);
        if (argRc != 0) return argRc == 2 ? 0 : 2;
        if (cfg.tokenizeText) {
            return run_tokenize_only(&cfg);
        }
        EngineContext *ctx = (EngineContext *)calloc(1, sizeof(EngineContext));
        if (!ctx) return 1;
        if (engine_init(ctx, &cfg) != 0) {
            free(ctx);
            return 1;
        }
        int rc = 0;
        if (cfg.doProfile) {
            engine_run_profile(ctx);
        } else if (cfg.serveStdio) {
            rc = engine_serve_stdio(ctx);
        } else if (cfg.promptIdsArg || cfg.promptText || cfg.rawPromptText) {
            rc = run_direct_prompt(ctx);
        } else {
            rc = run_holdout_benchmark(ctx);
        }
        engine_free(ctx);
        free(ctx);
        return rc;
    }
}
#endif /* COMPILE_DRAFT_LIB */
