/* Portable-core contract driver: CLI parse, sampler, prefix policy, generation. */
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

static void check(int ok, const char *label) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", label);
    if (!ok) failures++;
}

static EngineConfig contract_cfg(int mode, int prefixSlots) {
    EngineConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mode = mode;
    cfg.modeStr = mode == 0 ? "base" : "mtp3";
    cfg.useNgram = 0;
    cfg.useMitchell = 1;
    cfg.useDeltaWy = 1;
    cfg.useEpilogue = 1;
    cfg.useAotZeroUlp = 1;
    cfg.lmHeadMode = LMHEAD_EXACT_I8;
    cfg.prefixCacheSlots = prefixSlots;
    cfg.prewarmEffort = PREWARM_OFF;
    cfg.mipsK = 24;
    cfg.genTokens = 8;
    cfg.promptFilter = -1;
    cfg.maxCtx = 512u;
    cfg.prefillB = 64u;
    cfg.weightsDir = "/tmp/llm-inner-core-contract-nonexistent";
    cfg.shadersDir = "src/shaders";
    cfg.topP = 1.0f;
    cfg.hasSeed = 1;
    cfg.seed = 12345u;
    return cfg;
}

static int run_gen(const EngineConfig *cfg, const uint32_t *prompt, uint32_t promptLen,
                   uint32_t *out, GenerateResult *resOut) {
    EngineState *st = (EngineState *)calloc(1, sizeof(EngineState));
    if (!st) return -1;
    if (engine_state_init(st, cfg) != 0) {
        free(st);
        return -1;
    }
    GenerateRequest req;
    memset(&req, 0, sizeof(req));
    req.promptIds = prompt;
    req.promptLen = promptLen;
    req.maxTokens = cfg->genTokens;
    req.outTokens = out;
    req.rngState = cfg->seed;
    req.doSample = 0;
    GenerateResult res = engine_generate(st, &req);
    if (resOut) *resOut = res;
    engine_state_free(st);
    free(st);
    return 0;
}

static void test_cli(void) {
    EngineConfig cfg;
    char *okArgs[] = { "engine", "--prompt-ids=1,2", "--gen=3", "--mode=base" };
    int rc = engine_parse_args(4, okArgs, &cfg);
    check(rc == 0 && cfg.genTokens == 3 && cfg.mode == 0, "cli: --prompt-ids/--gen/--mode");
    char *helpArgs[] = { "engine", "--help" };
    check(engine_parse_args(2, helpArgs, &cfg) == 2, "cli: --help exits 2");
    char *badArgs[] = { "engine", "--not-an-option" };
    check(engine_parse_args(2, badArgs, &cfg) == 1, "cli: unknown option rejected");
}

static void test_sampler(void) {
    float logits[16];
    for (int i = 0; i < 16; i++) logits[i] = (float)(i == 7 ? 9 : -1);
    SampleCand cand[16];
    uint64_t rng = 42u;
    uint32_t a = sample_from_logits(logits, 16, 0.0f, 1.0f, 0, &rng, cand);
    check(a == 7u, "sampler: temperature 0 picks the argmax");
    uint64_t r1 = 99u, r2 = 99u;
    uint32_t s1 = sample_from_logits(logits, 16, 0.8f, 1.0f, 0, &r1, cand);
    uint32_t s2 = sample_from_logits(logits, 16, 0.8f, 1.0f, 0, &r2, cand);
    check(s1 == s2 && r1 == r2, "sampler: deterministic with the same RNG state");
}

static void test_generation(void) {
    uint32_t prompt[24];
    for (int i = 0; i < 24; i++) prompt[i] = (uint32_t)(i + 1);
    uint32_t a[16], b[16];
    EngineConfig cfg = contract_cfg(0, 0);
    GenerateResult ra, rb;
    check(run_gen(&cfg, prompt, 24, a, &ra) == 0 && ra.numGenerated == 8,
          "generation: base emits maxTokens");
    check(run_gen(&cfg, prompt, 24, b, &rb) == 0, "generation: second run");
    check(memcmp(a, b, sizeof(uint32_t) * 8) == 0, "generation: deterministic tokens");
    cfg = contract_cfg(1, 0);
    cfg.genTokens = 4;
    check(run_gen(&cfg, prompt, 24, a, &ra) == 0 && ra.numGenerated == 4,
          "generation: mtp3 BackendOps path");
}

static void test_prefix(void) {
    uint32_t prompt[22];
    for (int i = 0; i < 22; i++) prompt[i] = (uint32_t)(i + 100);
    EngineState *st = (EngineState *)calloc(1, sizeof(EngineState));
    EngineConfig cfg = contract_cfg(0, 2);
    cfg.genTokens = 2;
    if (!st || engine_state_init(st, &cfg) != 0) {
        check(0, "prefix: init");
        free(st);
        return;
    }
    uint32_t out[8];
    GenerateRequest req;
    memset(&req, 0, sizeof(req));
    req.promptIds = prompt;
    req.promptLen = 20;
    req.maxTokens = 2;
    req.outTokens = out;
    req.rngState = cfg.seed;
    GenerateResult first = engine_generate(st, &req);
    memset(&req, 0, sizeof(req));
    req.promptIds = prompt;
    req.promptLen = 22;
    req.maxTokens = 2;
    req.outTokens = out;
    req.rngState = cfg.seed;
    GenerateResult second = engine_generate(st, &req);
    check(first.cachedPrefixTokens == 0u, "prefix: first request is a miss");
    check(second.cachedPrefixTokens == 20u, "prefix: second request restores 20 tokens");
    engine_state_free(st);
    free(st);
}

int main(void) {
    test_cli();
    test_sampler();
    test_generation();
    test_prefix();
    printf("core-contract: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
