#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include "engine.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

static const char *const CORE_USAGE =
    "Usage: engine [options]\n"
    "  --weights=<bundle|dir> --shaders-dir=<dir>\n"
    "  --mode=base|mtp3|mtp4|adaptive|tree6|tree8|mtp_auto|draft|hybrid --draft-artifact=<dir> --draft-d=1..7 --lmhead=exact_i8|mips_i8|auto\n"
    "  --hybrid-mtp-d=1..7 --hybrid-pld-d=1..7 (hybrid: MTP and PLD/NGram branches in one tree)\n"
    "  --hybrid-pld-strong=0..8 (hybrid: skip MTP branch when PLD suffix match >= N; 0=always dual)\n"
    "  --spec-abort=0|1 (stop proposing drafts when observed acceptance stays below 50%)\n"
    "  --delta-mode=wy|seq --epilogue=0|1 --aot-zero-ulp=0|1\n"
    "  --mips-k=1..64 --ngram=0|1 --mitchell=0|1 --conf=<x>=0> --adapt-max=1..5\n"
    "  --max-ctx=256..16384 --prefill-b=1..MAX_PREFILL_B --prefix-cache=0..16\n"
    "  --wide-prefill=bitmask (1=64x128 GEMM, 2=64x128 res, 4=64x128e res, 8=64x128 gate; default 0)\n"
    "  --prefill-auto=0|1 (chunks de 512 para prompt >=384; default 0)\n"
    "  --rope-table=0|1 (lookup de cos/sin no prefill B>=16; default 0; decode direto)\n"
    "  --flash-gqa2=0|1 (decode: 2 GQA query heads por TG; default 0)\n"
    "  --flash-split=1..8 (decode: FlashDecoding split-K; 1=off, default 1)\n"
    "  --profile-ctx=<n> --profile-b-max=<n> (component profiler attention span / batch cap)\n"
    "  --shader-cache=0|1 (cache MTLBinaryArchive em disco após o primeiro boot; default 1)\n"
    "  --prewarm-effort[=eager|lazy|off] --no-prewarm-effort --mlock --no-mlock --mlock-kv --no-mlock-kv\n"
    "  --prefix-snapshot=fp32|fp16 (Delta snapshots; default fp32)\n"
    "  --prefix-snapshot-kv=fp16|int8 (KV snapshots; default fp16)\n"
    "  --serve-stdio | --profile | --trace | --warmup | --tokenize=<text>\n"
    "  --prompt=<text> | --raw-prompt=<text> | --prompt-ids=<id,...> | --prompt-index=<n> (holdout benchmark)\n"
    "  --system=<text> --thinking --no-thinking --effort=low|medium|high|off --stop-ids=<id,...>\n"
    "  --gen=<n> --temp=0..2 --top-p=(0,1] --top-k=<n> --seed=<u64> --out=<report.json>\n";

const char *engine_usage(void) {
    return CORE_USAGE;
}

static const char *core_resolve_default_weights(void) {
    static char resolved[1024];
    char exePath[1024];
#ifdef __APPLE__
    uint32_t sz = (uint32_t)sizeof(exePath);
    if (_NSGetExecutablePath(exePath, &sz) == 0) {
        char *slash = strrchr(exePath, '/');
        if (slash) {
            *slash = 0;
            struct stat st;
            snprintf(resolved, sizeof(resolved), "%s/../model.weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
            snprintf(resolved, sizeof(resolved), "%s/../weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
        }
    }
#else
    ssize_t n = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1u);
    if (n > 0) {
        exePath[n] = 0;
        char *slash = strrchr(exePath, '/');
        if (slash) {
            *slash = 0;
            struct stat st;
            snprintf(resolved, sizeof(resolved), "%s/../model.weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
            snprintf(resolved, sizeof(resolved), "%s/../weights", exePath);
            if (stat(resolved, &st) == 0) return resolved;
        }
    }
#endif
    struct stat st;
    if (stat("model.weights", &st) == 0) return "model.weights";
    return "weights";
}

static const char *core_opt_value(const char *arg, const char *name) {
    size_t n = strlen(name);
    return (strncmp(arg, name, n) == 0 && arg[n] == '=') ? arg + n + 1 : NULL;
}

static int core_parse_long(const char *name, const char *v, long lo, long hi, long *out) {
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

static int core_parse_float(const char *name, const char *v, float lo, float hi, int openLo,
                            float *out) {
    char *end = NULL;
    errno = 0;
    float x = strtof(v, &end);
    if (!*v || *end || errno != 0 || !isfinite(x) || x < lo || (openLo && x == lo) || x > hi) {
        fprintf(stderr, "ERROR: %s=%s: expected a number in %s%g, %g]\n", name, v,
                openLo ? "(" : "[", lo, hi);
        return -1;
    }
    *out = x;
    return 0;
}

static int core_parse_mode(const char *v, EngineConfig *cfg) {
    static const char *const modes[] = { "base", "mtp3", "mtp4", "adaptive",
                                         "tree6", "tree8", "mtp_auto", "draft", "hybrid" };
    for (int m = 0; m < (int)(sizeof(modes) / sizeof(modes[0])); m++) {
        if (strcmp(v, modes[m]) != 0) continue;
        if (m > 0 && m != MODE_DRAFT && !HAS_MTP) {
            fprintf(stderr, "ERROR: --mode=%s needs an MTP head, %s has none\n", v, MODEL_NAME);
            return -1;
        }
        if ((m == 2 && MAX_B < 5) || (m == 4 && MAX_B < 6) || (m == 5 && MAX_B < 8) ||
            (m == MODE_HYBRID && MAX_B < 4)) {
            fprintf(stderr, "ERROR: --mode=%s requires larger MAX_B (compiled MAX_B=%d)\n", v,
                    (int)MAX_B);
            return -1;
        }
        cfg->mode = m;
        cfg->modeStr = modes[m];
        return 0;
    }
    fprintf(stderr, "ERROR: unknown --mode=%s\n", v);
    return -1;
}

static void core_default_config(EngineConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode = HAS_MTP ? 1 : 0;
    cfg->modeStr = HAS_MTP ? "mtp3" : "base";
    cfg->useNgram = HAS_MTP ? 1 : 0;
    cfg->useMitchell = 1;
    cfg->useDeltaWy = ENABLE_DELTANET_WY;
    cfg->useEpilogue = ENABLE_SB512_EPILOGUE;
    cfg->useWidePrefill = 0;
    cfg->useRopeTable = 0; /* opt-in: neutral on M3 Max, see F5 report */
    cfg->useShaderCache = 1;
    cfg->prefixSnapshotHalf = 0;
    cfg->prefixSnapshotKvInt8 = 0;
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
    cfg->hybridMtpD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 1;
    cfg->hybridPldD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 1;
    cfg->hybridPldStrong = 0;
    cfg->specAbort = 0;
    cfg->profileCtx = 128;
    cfg->profileBMax = 512;
    cfg->flashGqa2 = 0;
    cfg->flashSplit = 1;
    cfg->genTokens = 128;
    cfg->promptFilter = -1;
    cfg->prefillB = (MAX_PREFILL_B >= 256u) ? 256u : MAX_PREFILL_B;
    cfg->prefillBAuto = 0;
    cfg->shadersDir = "src/shaders";
    cfg->topP = 1.0f;
}

static int core_parse_flag(const char *a, EngineConfig *cfg) {
    if (strcmp(a, "--mlock") == 0)                  cfg->useMlock = 1;
    else if (strcmp(a, "--no-mlock") == 0)          cfg->useMlock = 0;
    else if (strcmp(a, "--mlock-kv") == 0)          cfg->useMlockKv = 1;
    else if (strcmp(a, "--no-mlock-kv") == 0)       cfg->useMlockKv = 0;
    else if (strcmp(a, "--prewarm-effort") == 0)    cfg->prewarmEffort = PREWARM_EAGER;
    else if (strcmp(a, "--no-prewarm-effort") == 0) cfg->prewarmEffort = PREWARM_OFF;
    else if (strcmp(a, "--thinking") == 0)          cfg->enableThinking = 1;
    else if (strcmp(a, "--no-thinking") == 0)       cfg->enableThinking = 0;
    else if (strcmp(a, "--profile") == 0)           cfg->doProfile = 1;
    else if (strcmp(a, "--trace") == 0)             cfg->doTrace = 1;
    else if (strcmp(a, "--warmup") == 0)            cfg->doWarmup = 1;
    else if (strcmp(a, "--serve-stdio") == 0)       cfg->serveStdio = 1;
    else return 0;
    return 1;
}

static int core_parse_string(const char *a, EngineConfig *cfg) {
    struct { const char *name; const char **dst; } opts[] = {
        { "--weights", &cfg->weightsDir },       { "--weights-dir", &cfg->weightsDir },
        { "--shaders-dir", &cfg->shadersDir },   { "--out", &cfg->outJson },
        { "--prompt", &cfg->promptText },        { "--raw-prompt", &cfg->rawPromptText },
        { "--prompt-ids", &cfg->promptIdsArg },  { "--stop-ids", &cfg->stopIdsArg },
        { "--system", &cfg->systemPrompt },      { "--tokenize", &cfg->tokenizeText },
        { "--collapse-weights", &cfg->collapseWeightsPath },
        { "--dump-pair-io", &cfg->dumpPairIoArg },
        { "--draft-artifact", &cfg->draftArtifactDir },
    };
    for (size_t k = 0; k < sizeof(opts) / sizeof(opts[0]); k++) {
        const char *v = core_opt_value(a, opts[k].name);
        if (v) {
            *opts[k].dst = v;
            return 1;
        }
    }
    return 0;
}

static int core_parse_int(const char *a, EngineConfig *cfg, int *explicitNgram) {
    struct { const char *name; int *dst; long lo, hi; } opts[] = {
        { "--prefix-cache", &cfg->prefixCacheSlots, 0, 16 },
        { "--ngram", &cfg->useNgram, 0, 1 },
        { "--mitchell", &cfg->useMitchell, 0, 1 },
        { "--epilogue", &cfg->useEpilogue, 0, 1 },
        { "--wide-prefill", &cfg->useWidePrefill, 0, 15 },
        { "--prefill-auto", &cfg->prefillBAuto, 0, 1 },
        { "--rope-table", &cfg->useRopeTable, 0, 1 },
        { "--shader-cache", &cfg->useShaderCache, 0, 1 },
        { "--aot-zero-ulp", &cfg->useAotZeroUlp, 0, 1 },
        { "--mips-k", &cfg->mipsK, 1, MIPS_MAX_K },
        { "--mtp-mips-k", &cfg->mtpMipsK, 4, MIPS_MAX_K },
        { "--pld-min", &cfg->pldMinN, 2, 6 },
        { "--pld-max-d", &cfg->pldMaxD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--adapt-max", &cfg->adaptMaxD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--draft-d", &cfg->draftDepth, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--hybrid-mtp-d", &cfg->hybridMtpD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--hybrid-pld-d", &cfg->hybridPldD, 1, (MAX_B > 1) ? (MAX_B - 1) : 1 },
        { "--hybrid-pld-strong", &cfg->hybridPldStrong, 0, 8 },
        { "--spec-abort", &cfg->specAbort, 0, 1 },
        { "--profile-ctx", &cfg->profileCtx, 0, 262144 },
        { "--profile-b-max", &cfg->profileBMax, 1, MAX_PREFILL_B },
        { "--flash-gqa2", &cfg->flashGqa2, 0, 1 },
        { "--flash-split", &cfg->flashSplit, 1, 8 },
        { "--gen", &cfg->genTokens, 1, 16384 },
        { "--prompt-index", &cfg->promptFilter, 0, INT_MAX },
        { "--top-k", &cfg->topK, 0, VOCAB },
    };
    for (size_t k = 0; k < sizeof(opts) / sizeof(opts[0]); k++) {
        const char *v = core_opt_value(a, opts[k].name);
        if (!v) continue;
        long x = 0;
        if (core_parse_long(opts[k].name, v, opts[k].lo, opts[k].hi, &x) != 0) return -1;
        *opts[k].dst = (int)x;
        if (opts[k].dst == &cfg->useNgram) *explicitNgram = 1;
        return 1;
    }
    long x = 0;
    const char *v;
    if ((v = core_opt_value(a, "--max-ctx"))) {
        if (core_parse_long("--max-ctx", v, 256, 16384, &x) != 0) return -1;
        cfg->maxCtx = (uint32_t)x;
    } else if ((v = core_opt_value(a, "--prefill-b"))) {
        if (core_parse_long("--prefill-b", v, 1, MAX_PREFILL_B, &x) != 0) return -1;
        cfg->prefillB = (uint32_t)x;
        cfg->prefillBAuto = 0;
    } else {
        return 0;
    }
    return 1;
}

static int core_parse_value(const char *a, EngineConfig *cfg) {
    const char *v;
    if ((v = core_opt_value(a, "--mode"))) return core_parse_mode(v, cfg) == 0 ? 1 : -1;
    if ((v = core_opt_value(a, "--conf"))) {
        return core_parse_float("--conf", v, 0.0f, 1e6f, 0, &cfg->confThresh) == 0 ? 1 : -1;
    }
    if ((v = core_opt_value(a, "--temp"))) {
        return core_parse_float("--temp", v, 0.0f, 2.0f, 0, &cfg->temperature) == 0 ? 1 : -1;
    }
    if ((v = core_opt_value(a, "--top-p"))) {
        return core_parse_float("--top-p", v, 0.0f, 1.0f, 1, &cfg->topP) == 0 ? 1 : -1;
    }
    if ((v = core_opt_value(a, "--delta-mode"))) {
        if (strcmp(v, "wy") == 0)       cfg->useDeltaWy = HAS_DELTANET ? 1 : 0;
        else if (strcmp(v, "seq") == 0) cfg->useDeltaWy = 0;
        else { fprintf(stderr, "ERROR: unknown --delta-mode=%s (wy|seq)\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--lmhead"))) {
        if (strcmp(v, "exact_i8") == 0)     cfg->lmHeadMode = LMHEAD_EXACT_I8;
        else if (strcmp(v, "mips_i8") == 0) cfg->lmHeadMode = LMHEAD_MIPS_I8;
        else if (strcmp(v, "auto") == 0)    cfg->lmHeadMode = LMHEAD_AUTO;
        else { fprintf(stderr, "ERROR: unknown --lmhead=%s\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--prewarm-effort"))) {
        if (strcmp(v, "eager") == 0)     cfg->prewarmEffort = PREWARM_EAGER;
        else if (strcmp(v, "lazy") == 0) cfg->prewarmEffort = PREWARM_LAZY;
        else if (strcmp(v, "off") == 0)  cfg->prewarmEffort = PREWARM_OFF;
        else { fprintf(stderr, "ERROR: unknown --prewarm-effort=%s\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--prefix-snapshot"))) {
        if (strcmp(v, "fp32") == 0)      cfg->prefixSnapshotHalf = 0;
        else if (strcmp(v, "fp16") == 0) cfg->prefixSnapshotHalf = 1;
        else { fprintf(stderr, "ERROR: unknown --prefix-snapshot=%s (fp32|fp16)\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--prefix-snapshot-kv"))) {
        if (strcmp(v, "fp16") == 0)      cfg->prefixSnapshotKvInt8 = 0;
        else if (strcmp(v, "int8") == 0) cfg->prefixSnapshotKvInt8 = 1;
        else { fprintf(stderr, "ERROR: unknown --prefix-snapshot-kv=%s (fp16|int8)\n", v); return -1; }
        return 1;
    }
    if ((v = core_opt_value(a, "--effort"))) {
        cfg->effortArg = v;
        cfg->enableThinking = strcmp(v, "off") != 0;
        return 1;
    }
    if ((v = core_opt_value(a, "--seed"))) {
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

#define CORE_PREFIX_BUDGET_BYTES (2ull * 1024ull * 1024ull * 1024ull)

static int core_prefix_slots_for_budget(const EngineConfig *cfg) {
    size_t slot = prefix_cache_estimate_slot_bytes_ex(cfg->maxCtx, cfg->prefixSnapshotHalf,
                                                      cfg->prefixSnapshotKvInt8);
    if (slot == 0u) return 16;
    size_t n = (size_t)(CORE_PREFIX_BUDGET_BYTES / (unsigned long long)slot);
    if (n < 1u) n = 1u;
    if (n > 16u) n = 16u;
    return (int)n;
}

/* Returns 0 on success, 1 on a usage error, 2 after printing --help. */
int engine_parse_args(int argc, char **argv, EngineConfig *cfg) {
    core_default_config(cfg);
    int explicitNgram = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            fputs(CORE_USAGE, stdout);
            return 2;
        }
        if (core_parse_flag(a, cfg) || core_parse_string(a, cfg)) continue;
        int rc = core_parse_int(a, cfg, &explicitNgram);
        if (rc == 0) rc = core_parse_value(a, cfg);
        if (rc < 0) return 1;
        if (rc == 0) {
            fprintf(stderr, "ERROR: unknown argument '%s'\n%s", a, CORE_USAGE);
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
    int nSources = (cfg->promptText != NULL) + (cfg->rawPromptText != NULL) +
                   (cfg->promptIdsArg != NULL);
    if (nSources > 1) {
        fprintf(stderr, "ERROR: --prompt, --raw-prompt and --prompt-ids are mutually exclusive\n");
        return 1;
    }
    if (cfg->promptFilter >= 0 && (nSources > 0 || cfg->serveStdio)) {
        fprintf(stderr, "ERROR: --prompt-index selects a holdout benchmark prompt; it cannot be "
                        "combined with a direct prompt or --serve-stdio\n");
        return 1;
    }
    if (!cfg->weightsDir) cfg->weightsDir = core_resolve_default_weights();
    int interactive = (cfg->serveStdio || nSources > 0);
    if (cfg->prefixCacheSlots < 0) cfg->prefixCacheSlots = cfg->serveStdio ? 2 : 0;
    if (cfg->prewarmEffort < 0) {
        cfg->prewarmEffort = (cfg->serveStdio && cfg->prefixCacheSlots > 0) ? PREWARM_LAZY
                                                                           : PREWARM_OFF;
    }
    if (cfg->maxCtx == 0u) cfg->maxCtx = interactive ? DEFAULT_SERVE_CTX : DEFAULT_BATCH_CTX;
    if (cfg->doProfile && cfg->maxCtx < MAX_PREFILL_B + 256u) cfg->maxCtx = MAX_PREFILL_B + 256u;
#if MODEL_KV_INT8
    if (cfg->prefixCacheSlots > 0) {
        fprintf(stderr, "WARN: live INT8 KV prototype disables the prefix cache (snapshot path not ported)\n");
        cfg->prefixCacheSlots = 0;
    }
    cfg->prefixSnapshotKvInt8 = 1;
#endif
    if (cfg->prefixCacheSlots > 0) {
        int budgetSlots = core_prefix_slots_for_budget(cfg);
        if (cfg->prefixCacheSlots > budgetSlots) {
            fprintf(stderr,
                    "WARN: --prefix-cache=%d exceeds the 2 GB snapshot budget at maxCtx=%u "
                    "(slot ~%.0f MB); using %d slot(s)\n",
                    cfg->prefixCacheSlots, cfg->maxCtx,
                    (double)prefix_cache_estimate_slot_bytes_ex(
                        cfg->maxCtx, cfg->prefixSnapshotHalf, cfg->prefixSnapshotKvInt8) /
                        1e6,
                    budgetSlots);
            cfg->prefixCacheSlots = budgetSlots;
        }
    }
    if (cfg->temperature > 0.0f && cfg->lmHeadMode == LMHEAD_MIPS_I8) {
        fprintf(stderr, "WARN: --lmhead=mips_i8 only supports greedy decoding; --temp=%g is ignored\n",
                cfg->temperature);
    }
    return 0;
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif
