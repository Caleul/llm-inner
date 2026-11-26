#include "metal_runtime.h"
#include "aot_constants.h"
#include "prefix_cache.h"
#include "utils.h"
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static size_t max_sz(size_t a, size_t b) {
    return (a > b) ? a : b;
}

static size_t align_page_sz(size_t sz) {
    size_t pgSz = (size_t)getpagesize();
    size_t aligned = (sz + pgSz - 1u) & ~(pgSz - 1u);
    return (aligned == 0u) ? pgSz : aligned;
}

static void try_mlock_range(void *ptr, size_t len, int enabled, size_t *lockedAcc) {
    if (!enabled || !ptr || len == 0u) return;
    if (mlock(ptr, len) == 0 && lockedAcc) {
        *lockedAcc += len;
    }
}

const LmwEntry *bundle_find_entry(const EngineContext *ctx, const char *name) {
    if (!ctx->usingBundle || !ctx->bundleEntries) return NULL;
    for (uint32_t i = 0; i < ctx->bundleCount; i++) {
        if (strcmp(ctx->bundleEntries[i].name, name) == 0) {
            return &ctx->bundleEntries[i];
        }
    }
    return NULL;
}

static int try_open_bundle(EngineContext *ctx, const char *weightsArg) {
    char candidate[1024];
    struct stat st;
    if (stat(weightsArg, &st) != 0) return 0;

    const char *bundlePath = NULL;
    if (S_ISREG(st.st_mode)) {
        bundlePath = weightsArg;
    } else if (S_ISDIR(st.st_mode)) {
        snprintf(candidate, sizeof(candidate), "%s/model.weights", weightsArg);
        if (stat(candidate, &st) == 0 && S_ISREG(st.st_mode)) {
            bundlePath = candidate;
        }
    }
    if (!bundlePath) return 0;

    int fd = open(bundlePath, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open weights bundle %s\n", bundlePath);
        return -1;
    }
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(LmwHeader)) {
        close(fd);
        fprintf(stderr, "ERROR: invalid weights bundle %s\n", bundlePath);
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        fprintf(stderr, "ERROR: mmap failed for weights bundle %s (%zu B)\n", bundlePath, sz);
        return -1;
    }
    char err[256];
    if (lmw_validate_toc(base, sz < LMW_PAGE_SIZE ? sz : LMW_PAGE_SIZE, sz, err, sizeof(err)) != 0) {
        munmap(base, sz);
        close(fd);
        fprintf(stderr, "ERROR: invalid weights bundle %s: %s\n", bundlePath, err);
        return -1;
    }
    LmwHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    ctx->usingBundle = 1;
    ctx->bundleFd = fd;
    ctx->bundleBase = base;
    ctx->bundleSize = sz;
    ctx->bundleCount = hdr.numEntries;
    ctx->bundleEntries = (const LmwEntry *)(base + sizeof(LmwHeader));
    return 1;
}

static id<MTLBuffer> load_file_to_mtl(id<MTLDevice> dev, const char *path, int useMlock, size_t *outSize, size_t *lockedAcc) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return nil;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        fprintf(stderr, "ERROR: fstat failed %s\n", path);
        return nil;
    }
    size_t sz = (size_t)st.st_size;
    size_t aligned = align_page_sz(sz);

    void *ptr = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "ERROR: mmap failed for %s (%zu B)\n", path, aligned);
        return nil;
    }
    madvise(ptr, aligned, MADV_WILLNEED);
    try_mlock_range(ptr, aligned, useMlock, lockedAcc);

    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                               length:aligned
                                              options:MTLResourceStorageModeShared
                                          deallocator:^(void *p, NSUInteger len) { munmap(p, len); }];
    if (!buf) {
        if (useMlock) munlock(ptr, aligned);
        munmap(ptr, aligned);
        fprintf(stderr, "ERROR: zero-copy MTLBuffer failed for %s (%zu B)\n", path, aligned);
        return nil;
    }
    if (outSize) *outSize = sz;
    return buf;
}

static id<MTLBuffer> load_named_weight(
    EngineContext *ctx,
    const char *name,
    int hotWeight,
    size_t *outSize,
    size_t *hotMinOff,
    size_t *hotMaxEnd
) {
    if (ctx->usingBundle) {
        const LmwEntry *e = bundle_find_entry(ctx, name);
        if (!e) {
            fprintf(stderr, "ERROR: missing bundle entry '%s'\n", name);
            return nil;
        }
        size_t aligned = align_page_sz((size_t)e->size);
        if ((size_t)e->offset + aligned > ctx->bundleSize) {
            fprintf(stderr, "ERROR: bundle entry '%s' out of bounds\n", name);
            return nil;
        }
        if (hotWeight) {
            if ((size_t)e->offset < *hotMinOff) *hotMinOff = (size_t)e->offset;
            if ((size_t)e->offset + aligned > *hotMaxEnd) *hotMaxEnd = (size_t)e->offset + aligned;
        }
        id<MTLBuffer> buf = [ctx->dev newBufferWithBytesNoCopy:(ctx->bundleBase + e->offset)
                                                        length:aligned
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        if (!buf) {
            fprintf(stderr, "ERROR: zero-copy bundle MTLBuffer failed for '%s'\n", name);
            return nil;
        }
        if (outSize) *outSize = (size_t)e->size;
        return buf;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", ctx->cfg.weightsDir, name);
    return load_file_to_mtl(ctx->dev, path, hotWeight ? ctx->cfg.useMlock : 0, outSize, &ctx->lockedBytes);
}

static int weight_exists(EngineContext *ctx, const char *name) {
    if (ctx->usingBundle) {
        return bundle_find_entry(ctx, name) != NULL;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", ctx->cfg.weightsDir, name);
    return access(path, R_OK) == 0;
}

static void pin_weight_residency(EngineContext *ctx) {
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = (NSUInteger)(NUM_LAYERS + DELTANET_BUF_SLOTS * 3 +
            NUM_FULL_ATTN_LAYERS +
            (ctx->cfg.useMlockKv ? (ATTN_KV_TOTAL_SLOTS * 2) : 0) + 32);
        NSError *err = nil;
        id<MTLResidencySet> resSet = [ctx->dev newResidencySetWithDescriptor:desc error:&err];
        if (!resSet) {
            fprintf(stderr, "WARN: MTLResidencySet creation failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return;
        }
        [resSet addAllocation:ctx->bufFinalNorm];
        [resSet addAllocation:ctx->bufLmPack];
        for (int l = 0; l < NUM_LAYERS; l++) {
            [resSet addAllocation:ctx->layers[l].buf];
        }
        for (int ai = 0; ai < NUM_FULL_ATTN_LAYERS; ai++) {
            if (ctx->bufAotQNorm[ai]) [resSet addAllocation:ctx->bufAotQNorm[ai]];
        }
#if HAS_MTP
        if (ctx->mtp.buf) [resSet addAllocation:ctx->mtp.buf];
        if (ctx->bufAotMtpQNorm) [resSet addAllocation:ctx->bufAotMtpQNorm];
#endif
        if (ctx->cfg.useMlockKv) {
            for (int i = 0; i < ATTN_KV_TOTAL_SLOTS; i++) {
                [resSet addAllocation:ctx->bufKCache[i]];
                [resSet addAllocation:ctx->bufVCache[i]];
            }
        }
#if HAS_DELTANET
        for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
            [resSet addAllocation:ctx->bufDeltaM[i]];
            [resSet addAllocation:ctx->bufDeltaC[i]];
            if (ctx->bufAotExpALog[i]) [resSet addAllocation:ctx->bufAotExpALog[i]];
        }
#endif
        [resSet commit];
        [resSet requestResidency];
        [ctx->queue addResidencySet:resSet];
        ctx->residencySet = resSet;
    }
}

static id<MTLLibrary> load_shader_library(id<MTLDevice> dev, const char *shadersDir) {
    NSMutableString *src = [NSMutableString stringWithCapacity:65536];
    [src appendFormat:@"#define M_HIDDEN %uu\n", (unsigned)HIDDEN];
    [src appendFormat:@"#define M_VOCAB %uu\n", (unsigned)VOCAB];
    [src appendFormat:@"#define M_RMS_EPS (%.9ef)\n", (double)(RMS_EPS)];
    [src appendFormat:@"#define M_L2_EPS (%.9ef)\n", (double)(L2_EPS)];
    [src appendFormat:@"#define M_DELTA_KH %uu\n", (unsigned)(DELTA_KH > 0 ? DELTA_KH : 1)];
    [src appendFormat:@"#define M_DELTA_VH %uu\n", (unsigned)(DELTA_VH > 0 ? DELTA_VH : 1)];
    [src appendFormat:@"#define M_DELTA_V_PER_K %uu\n", (unsigned)(DELTA_V_PER_K > 0 ? DELTA_V_PER_K : 1)];
    [src appendFormat:@"#define M_DELTA_QKV %uu\n", (unsigned)(DELTA_QKV > 0 ? DELTA_QKV : 1)];
    [src appendFormat:@"#define M_DELTA_KS %uu\n", (unsigned)(DELTA_KS > 0 ? DELTA_KS : 1)];
    [src appendFormat:@"#define M_DELTA_VS %uu\n", (unsigned)(DELTA_VS > 0 ? DELTA_VS : 1)];
    [src appendFormat:@"#define M_ATTN_GRP %uu\n", (unsigned)(ATTN_GRP > 0 ? ATTN_GRP : 1)];
    [src appendFormat:@"#define M_ATTN_INV_SQRT_HD (%.9ef)\n", (double)(ATTN_INV_SQRT_HD)];
    [src appendFormat:@"#define M_ATTN_KVS %uu\n", (unsigned)ATTN_KVS];
    [src appendFormat:@"#define M_ATTN_QPACK %uu\n", (unsigned)ATTN_QPACK];
    [src appendFormat:@"#define M_C_FINE %uu\n", (unsigned)C_FINE];
    [src appendFormat:@"#define M_PWL_ACT_MODE %d\n", (int)PWL_ACT_MODE];
    [src appendFormat:@"#define M_ENABLE_HORIZONTAL_FUSION %d\n", (int)ENABLE_HORIZONTAL_FUSION];
    [src appendFormat:@"#define M_ENABLE_CROSS_LAYER_COLLAPSE %d\n", (int)ENABLE_CROSS_LAYER_COLLAPSE];
    [src appendFormat:@"#define M_ENABLE_VERTICAL_SRAM_MEGABLOCK %d\n", (int)ENABLE_VERTICAL_SRAM_MEGABLOCK];
    [src appendFormat:@"#define M_MEGABLOCK_MAX_SRAM_B %d\n\n", (int)MEGABLOCK_MAX_SRAM_B];

#ifdef EMBEDDED_METAL_SHADERS
    (void)shadersDir;
    [src appendString:[NSString stringWithUTF8String:EMBEDDED_METAL_SHADERS]];
#else
    const char *files[] = {
        "01_common_math.metal",
        "02a_quant_sb512_core.metal",
        "02b_quant_sb512_epilogue.metal",
        "02c_small_gemv_ab.metal",
        "02d_experiments_metal.metal",
#if HAS_DELTANET
        "03a_deltanet_ops.metal",
        "03b_deltanet_wy.metal",
#endif
        "04_attention_flash.metal",
        "05_lmhead_i8.metal",
    };
    size_t nFiles = sizeof(files) / sizeof(files[0]);

    for (size_t i = 0; i < nFiles; i++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", shadersDir, files[i]);
        NSError *rErr = nil;
        NSString *part = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path]
                                                   encoding:NSUTF8StringEncoding
                                                      error:&rErr];
        if (!part) {
            fprintf(stderr, "ERROR: cannot read shader %s: %s\n",
                    path, [[rErr localizedDescription] UTF8String]);
            return nil;
        }
        [src appendString:part];
        [src appendString:@"\n"];
    }
#endif

    /* Fast math lets the compiler reassociate per call site, which breaks the
     * B=1 vs B=k bit-identity of the batched kernels. */
    MTLCompileOptions *opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "Metal shader compile error: %s\n",
                [[err localizedDescription] UTF8String]);
        return nil;
    }
    return lib;
}

static id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "ERROR: missing Metal kernel '%s'\n", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        fprintf(stderr, "ERROR: pipeline '%s': %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return p;
}

static int init_pipelines(EngineContext *ctx, id<MTLLibrary> lib) {
    id<MTLDevice> dev = ctx->dev;
    EnginePipelines *P = &ctx->pipe;
    P->pRms         = make_pipe(dev, lib, @"rmsnorm_to_xt");
    P->pRmsInv      = make_pipe(dev, lib, @"rmsnorm_inv");
    P->pResRms      = make_pipe(dev, lib, @"res_add_rmsnorm_to_xt");
    P->pResRmsInv   = make_pipe(dev, lib, @"res_add_rmsnorm_inv");
    P->pScaleXT     = make_pipe(dev, lib, @"scale_to_xt_tiled");
    P->pCopyF32     = make_pipe(dev, lib, @"copy_f32");
    P->pAdd         = make_pipe(dev, lib, @"vec_add_f32");
    P->pAdd4        = make_pipe(dev, lib, @"vec_add_f32_v4");
    P->pSwiglu      = make_pipe(dev, lib, @"swiglu_to_xt");
    P->pSwigluTiled = make_pipe(dev, lib, @"swiglu_to_xt_tiled");
    P->pEmbGath     = make_pipe(dev, lib, @"embed_gather_f32");
    P->pEmbGathI8   = make_pipe(dev, lib, @"embed_gather_i8");
    P->pMtpCat      = make_pipe(dev, lib, @"mtp_concat_norm_gpu");
    P->pMtpCatI8    = make_pipe(dev, lib, @"mtp_concat_norm_gpu_i8");
    P->pSbK1        = make_pipe(dev, lib, @"sb512_k1_match");
    P->pSbB4        = make_pipe(dev, lib, @"sb512_xt_b4_4r");
    P->pSbB6        = make_pipe(dev, lib, @"sb512_xt_b6_4r");
    P->pSbB8        = make_pipe(dev, lib, @"sb512_xt_b8_4r");
    P->pSbB16       = make_pipe(dev, lib, @"sb512_mma_b16_64r");
    P->pSbB32       = make_pipe(dev, lib, @"sb512_mma_b32_64r");
    P->pSbB64       = make_pipe(dev, lib, @"sb512_mma_b64_64r");
    P->pSbResK1     = make_pipe(dev, lib, @"sb512_res_rm_k1");
    P->pSbResB4     = make_pipe(dev, lib, @"sb512_res_rm_b4");
    P->pSbResB6     = make_pipe(dev, lib, @"sb512_res_rm_b6");
    P->pSbResB8     = make_pipe(dev, lib, @"sb512_res_rm_b8");
    P->pSbResB16    = make_pipe(dev, lib, @"sb512_res_rm_b16");
    P->pSbResB32    = make_pipe(dev, lib, @"sb512_res_rm_b32");
    P->pSbResB64    = make_pipe(dev, lib, @"sb512_res_rm_b64");
    P->pSbGateUpK1  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_k1");
    P->pSbGateUpB4  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b4");
    P->pSbGateUpB6  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b6");
    P->pSbGateUpB8  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b8");
    P->pSbGateUpB16 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b16");
    P->pSbGateUpB32 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b32");
    P->pSbGateUpB64 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b64");
    P->pSmallMv     = make_pipe(dev, lib, @"gemv_f32_small_xt");
    P->pSmallAbMma  = make_pipe(dev, lib, @"gemm_f32_ab_mma");
    P->pSmallAbFused = make_pipe(dev, lib, @"gemv_f32_ab_fused_xt");
#if HAS_DELTANET
    P->pDConv       = make_pipe(dev, lib, @"deltanet_conv_tree");
    P->pDQK         = make_pipe(dev, lib, @"deltanet_qk_l2norm_batch");
    P->pDRec        = make_pipe(dev, lib, @"deltanet_recurrence_tree");
    P->pDPrefChunk  = make_pipe(dev, lib, @"deltanet_prefill_chunk");
    P->pDPrefNorm   = make_pipe(dev, lib, @"deltanet_chunk_norm_gate");
    P->pDCommit     = make_pipe(dev, lib, @"deltanet_commit_path");
    P->pDWyB8       = make_pipe(dev, lib, @"deltanet_chunkwise_wy_b8");
    P->pDWyB16      = make_pipe(dev, lib, @"deltanet_chunkwise_wy_b16");
    P->pDCommitWy   = make_pipe(dev, lib, @"deltanet_commit_wy");
#endif
    P->pPrepKV      = make_pipe(dev, lib, @"attn_prep_kv_tree");
    P->pFlash       = make_pipe(dev, lib, @"attn_flash_tree");
    P->pFlashAot    = make_pipe(dev, lib, @"attn_flash_tree_aot");
    P->pFlashPref   = make_pipe(dev, lib, @"attn_flash_prefill_mma");
    P->pPrepMtp2    = make_pipe(dev, lib, @"attn_prep_kv_mtp2");
    P->pFlMtp2      = make_pipe(dev, lib, @"attn_flash_mtp2");
    P->pFlMtp2Aot   = make_pipe(dev, lib, @"attn_flash_mtp2_aot");
    P->pExactMma    = make_pipe(dev, lib, @"exact_lmhead_i8_mma_xt");
    P->pExactArg    = make_pipe(dev, lib, @"exact_argmax_batch");
    P->pMipsF       = make_pipe(dev, lib, @"mips_score_fine_xt");
    P->pMipsTK      = make_pipe(dev, lib, @"select_top_k_64");
    P->pMipsPr      = make_pipe(dev, lib, @"mips_probe_exact_i8_xt");
    P->pMipsTop2    = make_pipe(dev, lib, @"reduce_top2_distinct");
#if ENABLE_HORIZONTAL_FUSION
    P->pSbH2K1      = make_pipe(dev, lib, @"sb512_hsuper2_k1");
    P->pSbH2B4      = make_pipe(dev, lib, @"sb512_hsuper2_b4");
    P->pSbH2B6      = make_pipe(dev, lib, @"sb512_hsuper2_b6");
    P->pSbH2B8      = make_pipe(dev, lib, @"sb512_hsuper2_b8");
    P->pSbH3K1      = make_pipe(dev, lib, @"sb512_hsuper3_k1");
    P->pSbH3B4      = make_pipe(dev, lib, @"sb512_hsuper3_b4");
    P->pSbH3B6      = make_pipe(dev, lib, @"sb512_hsuper3_b6");
    P->pSbH3B8      = make_pipe(dev, lib, @"sb512_hsuper3_b8");
#endif
#if ENABLE_CROSS_LAYER_COLLAPSE
    P->pColF16      = make_pipe(dev, lib, @"collapse_f16_xt");
    P->pColLr1      = make_pipe(dev, lib, @"collapse_lr_stage1");
#endif

    if (!P->pRms || !P->pRmsInv || !P->pResRms || !P->pResRmsInv || !P->pScaleXT ||
        !P->pCopyF32 || !P->pAdd || !P->pAdd4 || !P->pSwiglu || !P->pSwigluTiled || !P->pEmbGath || !P->pMtpCat ||
        !P->pEmbGathI8 || !P->pMtpCatI8 ||
        !P->pSbK1 || !P->pSbB4 || !P->pSbB6 || !P->pSbB8 || !P->pSbB16 || !P->pSbB32 || !P->pSbB64 ||
        !P->pSbResK1 || !P->pSbResB4 || !P->pSbResB6 || !P->pSbResB8 || !P->pSbResB16 || !P->pSbResB32 || !P->pSbResB64 ||
        !P->pSbGateUpK1 || !P->pSbGateUpB4 || !P->pSbGateUpB6 || !P->pSbGateUpB8 || !P->pSbGateUpB16 || !P->pSbGateUpB32 || !P->pSbGateUpB64 ||
        !P->pSmallMv || !P->pSmallAbMma || !P->pSmallAbFused ||
        !P->pPrepKV || !P->pFlash || !P->pFlashAot || !P->pFlashPref || !P->pPrepMtp2 || !P->pFlMtp2 || !P->pFlMtp2Aot ||
        !P->pExactMma || !P->pExactArg ||
        !P->pMipsF || !P->pMipsTK || !P->pMipsPr || !P->pMipsTop2) {
        return -1;
    }
#if HAS_DELTANET
    if (!P->pDConv || !P->pDQK || !P->pDRec || !P->pDPrefChunk || !P->pDPrefNorm || !P->pDCommit ||
        !P->pDWyB8 || !P->pDWyB16 || !P->pDCommitWy) return -1;
#endif
#if ENABLE_HORIZONTAL_FUSION
    if (!P->pSbH2K1 || !P->pSbH2B4 || !P->pSbH2B6 || !P->pSbH2B8 ||
        !P->pSbH3K1 || !P->pSbH3B4 || !P->pSbH3B6 || !P->pSbH3B8) return -1;
#endif
#if ENABLE_CROSS_LAYER_COLLAPSE
    if (!P->pColF16 || !P->pColLr1) return -1;
#endif
    return 0;
}

static int cmp_u32_desc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) - (x > y);
}

/* The MIPS kernels index ExactW by tokIds[rowMap[i]] and write up to the K largest clusters into rowMap;
 * rowMap is sized here for the worst case K = MIPS_MAX_K. */
static int validate_mips_index(const uint8_t *lmBase, EngineContext *ctx) {
    uint32_t offs[C_FINE + 1];
    memcpy(offs, lmBase + ctx->lmFineOffOff, sizeof(offs));
    if (offs[0] != 0u || offs[C_FINE] != ctx->totalPacked) {
        fprintf(stderr, "ERROR: MIPS cluster offsets span [%u, %u), expected [0, %u)\n",
                offs[0], offs[C_FINE], ctx->totalPacked);
        return -1;
    }
    uint32_t sizes[C_FINE];
    for (uint32_t c = 0; c < C_FINE; c++) {
        if (offs[c + 1u] < offs[c]) {
            fprintf(stderr, "ERROR: MIPS cluster offsets decrease at cluster %u\n", c);
            return -1;
        }
        sizes[c] = offs[c + 1u] - offs[c];
    }
    qsort(sizes, C_FINE, sizeof(uint32_t), cmp_u32_desc);
    uint64_t worst = 0;
    for (uint32_t k = 0; k < MIPS_MAX_K && k < C_FINE; k++) worst += sizes[k];
    if (worst == 0u || worst > ctx->totalPacked) {
        fprintf(stderr, "ERROR: invalid MIPS cluster sizes (largest %u hold %llu of %u rows)\n",
                (unsigned)MIPS_MAX_K, (unsigned long long)worst, ctx->totalPacked);
        return -1;
    }
    ctx->mipsRowCap = (uint32_t)worst;
    const uint8_t *tokIds = lmBase + ctx->lmTokIdsOff;
    for (uint32_t i = 0; i < ctx->totalPacked; i++) {
        uint32_t t;
        memcpy(&t, tokIds + (size_t)i * 4u, 4);
        if (t >= VOCAB) {
            fprintf(stderr, "ERROR: MIPS token id %u at row %u is out of range\n", t, i);
            return -1;
        }
    }
    return 0;
}

static int load_weights(EngineContext *ctx) {
    const char *wDir = ctx->cfg.weightsDir;
    char path[1024];

    int bundleStatus = try_open_bundle(ctx, wDir);
    if (bundleStatus < 0) return -1;

    if (ctx->usingBundle) {
        const LmwEntry *ve = bundle_find_entry(ctx, "vocab_decode.bin");
        if (!ve) {
            fprintf(stderr, "ERROR: missing vocab_decode.bin in weights bundle\n");
            return -1;
        }
        if (load_vocab_mem(ctx->bundleBase + ve->offset, (size_t)ve->size, &ctx->vocab) != 0) return -1;
        const LmwEntry *be = bundle_find_entry(ctx, "bpe_encoder.bin");
        if (be && bpe_load_mem(&ctx->bpe, ctx->bundleBase + be->offset, (size_t)be->size) != 0) {
            fprintf(stderr, "ERROR: bpe_encoder.bin in the weights bundle is invalid\n");
            return -1;
        }
        const LmwEntry *ce = bundle_find_entry(ctx, "chat_prefixes.bin");
        if (ce && chat_prefix_load_mem(&ctx->chatPrefixes, ctx->bundleBase + ce->offset,
                                       (size_t)ce->size) != 0) {
            fprintf(stderr, "ERROR: chat_prefixes.bin in the weights bundle is invalid\n");
            return -1;
        }
    } else {
        snprintf(path, sizeof(path), "%s/vocab_decode.bin", wDir);
        if (load_vocab(path, &ctx->vocab) != 0) return -1;
        snprintf(path, sizeof(path), "%s/bpe_encoder.bin", wDir);
        if (access(path, R_OK) == 0 && bpe_load_file(&ctx->bpe, path) != 0) {
            fprintf(stderr, "ERROR: %s is invalid\n", path);
            return -1;
        }
        snprintf(path, sizeof(path), "%s/chat_prefixes.bin", wDir);
        if (access(path, R_OK) == 0 && chat_prefix_load_file(&ctx->chatPrefixes, path) != 0) {
            fprintf(stderr, "ERROR: %s is invalid\n", path);
            return -1;
        }
    }
    if (ctx->chatPrefixes.loaded) {
        fprintf(stderr, "  ChatPrefix: loaded %u fixed vectors\n", ctx->chatPrefixes.count);
    }

    if (ctx->bpe.loaded) {
        for (int e = 0; e < 3; e++) {
            ctx->effortVecLen[e] = bpe_encode_effort_prefix(&ctx->bpe, e, ctx->effortVec[e], 64u);
        }
    }

    size_t hotMinOff = (size_t)-1;
    size_t hotMaxEnd = 0;

    size_t embSz = 0;
    if (weight_exists(ctx, "embed_i8.bin")) {
        ctx->bufEmbed = load_named_weight(ctx, "embed_i8.bin", 0, &embSz, &hotMinOff, &hotMaxEnd);
        if (!ctx->bufEmbed) return -1;
        EmbedI8Header eh;
        if (embSz < sizeof(eh)) {
            fprintf(stderr, "ERROR: truncated embed_i8.bin\n");
            return -1;
        }
        memcpy(&eh, [ctx->bufEmbed contents], sizeof(eh));
        if (eh.magic != EMB8_MAGIC || eh.version != 1u ||
            eh.rows != VOCAB || eh.cols != HIDDEN || eh.groupSize == 0u ||
            (HIDDEN % eh.groupSize) != 0u ||
            eh.dataOff >= embSz || eh.scaleOff >= embSz ||
            (size_t)eh.scaleOff + (size_t)eh.rows * (size_t)(HIDDEN / eh.groupSize) * 2u > embSz) {
            fprintf(stderr, "ERROR: invalid embed_i8.bin header\n");
            return -1;
        }
        ctx->embedI8 = 1;
        ctx->embedDataOff = eh.dataOff;
        ctx->embedScaleOff = eh.scaleOff;
        ctx->embedAligned = align_page_sz(embSz);
    } else {
        ctx->bufEmbed = load_named_weight(ctx, "embed_fp16.bin", 0, &embSz, &hotMinOff, &hotMaxEnd);
        if (!ctx->bufEmbed) return -1;
        ctx->embedH = (__fp16 *)[ctx->bufEmbed contents];
        ctx->embedAligned = align_page_sz(embSz);
    }

    size_t fnSz = 0;
    ctx->bufFinalNorm = load_named_weight(ctx, "final_norm.f32", 1, &fnSz, &hotMinOff, &hotMaxEnd);
    if (!ctx->bufFinalNorm) return -1;

    ctx->totalLayerBytes = 0;
    int nDelta = 0, nAttn = 0;
    for (int l = 0; l < NUM_LAYERS; l++) {
        char name[64];
        snprintf(name, sizeof(name), "layer_%02d.bin", l);
        size_t sz = 0;
        LayerPack *L = &ctx->layers[l];
        L->buf = load_named_weight(ctx, name, 1, &sz, &hotMinOff, &hotMaxEnd);
        if (!L->buf) return -1;
        ctx->totalLayerBytes += sz;
        const uint8_t *base = (const uint8_t *)[L->buf contents];
        if (sz < 16u) {
            fprintf(stderr, "ERROR: %s is truncated (%zu B)\n", name, sz);
            return -1;
        }
        uint32_t hdr[4];
        memcpy(hdr, base, sizeof(hdr));
        L->kind = hdr[0];
        L->layerIdx = hdr[1];
        if (L->kind != (uint32_t)MODEL_LAYER_TYPES[l] || L->layerIdx != (uint32_t)l) {
            fprintf(stderr, "ERROR: %s has kind=%u index=%u, expected kind=%u index=%d\n",
                    name, L->kind, L->layerIdx, (unsigned)MODEL_LAYER_TYPES[l], l);
            return -1;
        }
        size_t off = 16;
        L->inNormOff = off;   off += HIDDEN * 4;
        L->postNormOff = off; off += HIDDEN * 4;
        int bad = 0;
        if (L->kind == 0) {
            ctx->deltaIdOf[l] = nDelta++;
            ctx->attnIdOf[l] = -1;
            L->convWOff = off;    off += (size_t)DELTA_QKV * DELTA_CONV * 4;
            L->aLogOff = off;     off += (size_t)DELTA_VH * 4;
            L->dtBiasOff = off;   off += (size_t)DELTA_VH * 4;
            L->headNormOff = off; off += (size_t)DELTA_HD * 4;
            L->wAOff = off;       off += (size_t)DELTA_VH * HIDDEN * 4;
            L->wBOff = off;       off += (size_t)DELTA_VH * HIDDEN * 4;
            bad |= parse_sb(base, sz, &off, DELTA_QKV, HIDDEN, name, "in_proj_qkv", &L->wQkv);
            bad |= parse_sb(base, sz, &off, DELTA_VS, HIDDEN, name, "in_proj_z", &L->wZ);
            bad |= parse_sb(base, sz, &off, HIDDEN, DELTA_VS, name, "out_proj", &L->wO);
        } else {
            ctx->attnIdOf[l] = nAttn++;
            ctx->deltaIdOf[l] = -1;
            L->qNormOff = off;    off += (size_t)ATTN_HD * 4;
            L->kNormOff = off;    off += (size_t)ATTN_HD * 4;
            bad |= parse_sb(base, sz, &off, ATTN_QPACK, HIDDEN, name, "q_proj", &L->wQ);
            bad |= parse_sb(base, sz, &off, ATTN_KVS, HIDDEN, name, "k_proj", &L->wK);
            bad |= parse_sb(base, sz, &off, ATTN_KVS, HIDDEN, name, "v_proj", &L->wV);
            bad |= parse_sb(base, sz, &off, HIDDEN, ATTN_OS, name, "o_proj", &L->wO);
        }
        bad |= parse_sb(base, sz, &off, INTER, HIDDEN, name, "gate_proj", &L->wGate);
        bad |= parse_sb(base, sz, &off, INTER, HIDDEN, name, "up_proj", &L->wUp);
        bad |= parse_sb(base, sz, &off, HIDDEN, INTER, name, "down_proj", &L->wDown);
        if (bad) return -1;
    }

#if HAS_MTP
    ctx->mtpBytes = 0;
    if (weight_exists(ctx, "mtp_layer.bin")) {
    ctx->mtp.buf = load_named_weight(ctx, "mtp_layer.bin", 1, &ctx->mtpBytes, &hotMinOff, &hotMaxEnd);
    if (!ctx->mtp.buf) return -1;
    {
        const uint8_t *base = (const uint8_t *)[ctx->mtp.buf contents];
        size_t sz = ctx->mtpBytes;
        if (sz < 16u) {
            fprintf(stderr, "ERROR: mtp_layer.bin is truncated (%zu B)\n", sz);
            return -1;
        }
        uint32_t hdr[4];
        memcpy(hdr, base, sizeof(hdr));
        ctx->mtp.gSize = hdr[0];
        ctx->mtp.concatOrder = hdr[1];
        ctx->mtp.ropeOffset = hdr[2];
        size_t off = 16;
        ctx->mtp.preNormEmbOff = off; off += HIDDEN * 4;
        ctx->mtp.preNormHidOff = off; off += HIDDEN * 4;
        ctx->mtp.inNormOff = off;     off += HIDDEN * 4;
        ctx->mtp.postNormOff = off;   off += HIDDEN * 4;
        ctx->mtp.qNormOff = off;      off += ATTN_HD * 4;
        ctx->mtp.kNormOff = off;      off += ATTN_HD * 4;
        ctx->mtp.outNormOff = off;    off += HIDDEN * 4;
        const char *f = "mtp_layer.bin";
        int bad = 0;
        bad |= parse_sb(base, sz, &off, HIDDEN, 2u * HIDDEN, f, "fc", &ctx->mtp.fc);
        bad |= parse_sb(base, sz, &off, ATTN_QPACK, HIDDEN, f, "q_proj", &ctx->mtp.wQ);
        bad |= parse_sb(base, sz, &off, ATTN_KVS, HIDDEN, f, "k_proj", &ctx->mtp.wK);
        bad |= parse_sb(base, sz, &off, ATTN_KVS, HIDDEN, f, "v_proj", &ctx->mtp.wV);
        bad |= parse_sb(base, sz, &off, HIDDEN, ATTN_OS, f, "o_proj", &ctx->mtp.wO);
        bad |= parse_sb(base, sz, &off, INTER, HIDDEN, f, "gate_proj", &ctx->mtp.wGate);
        bad |= parse_sb(base, sz, &off, INTER, HIDDEN, f, "up_proj", &ctx->mtp.wUp);
        bad |= parse_sb(base, sz, &off, HIDDEN, INTER, f, "down_proj", &ctx->mtp.wDown);
        if (bad) return -1;
    }
    } else if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT) {
        fprintf(stderr, "ERROR: mode=%s requires mtp_layer.bin\n", ctx->cfg.modeStr);
        return -1;
    }
#endif

    ctx->lmFileSz = 0;
    ctx->bufLmPack = load_named_weight(ctx, "lm_head_exact_i8.bin", 1, &ctx->lmFileSz, &hotMinOff, &hotMaxEnd);
    if (!ctx->bufLmPack) return -1;
    {
        /* LM81 header: {magic, vocab, hidden, cFine, totalPacked, 0, 0, 0}. */
        const uint8_t *base = (const uint8_t *)[ctx->bufLmPack contents];
        size_t sz = ctx->lmFileSz;
        uint32_t hdr[8];
        if (sz < sizeof(hdr)) {
            fprintf(stderr, "ERROR: lm_head_exact_i8.bin is truncated (%zu B)\n", sz);
            return -1;
        }
        memcpy(hdr, base, sizeof(hdr));
        if (hdr[0] != LM8_MAGIC) {
            fprintf(stderr, "ERROR: bad LM81 magic 0x%x\n", hdr[0]);
            return -1;
        }
        if (hdr[1] != VOCAB || hdr[2] != HIDDEN || hdr[3] != C_FINE) {
            fprintf(stderr, "ERROR: lm_head_exact_i8.bin is vocab=%u hidden=%u cFine=%u, expected %u/%u/%u\n",
                    hdr[1], hdr[2], hdr[3], (unsigned)VOCAB, (unsigned)HIDDEN, (unsigned)C_FINE);
            return -1;
        }
        ctx->totalPacked = hdr[4];
        size_t off = sizeof(hdr);
        ctx->lmWOff       = off; off += (size_t)VOCAB * HIDDEN;
        ctx->lmScOff      = off; off += (size_t)VOCAB * 4;
        ctx->lmFineCOff   = off; off += (size_t)C_FINE * HIDDEN * 2;
        ctx->lmFineOffOff = off; off += (size_t)(C_FINE + 1) * 4;
        ctx->lmTokIdsOff  = off; off += (size_t)ctx->totalPacked * 4;
        if (off > sz) {
            fprintf(stderr, "ERROR: lm_head_exact_i8.bin needs %zu B, file has %zu B\n", off, sz);
            return -1;
        }
        if (validate_mips_index(base, ctx) != 0) return -1;
    }

    if (ctx->usingBundle && hotMaxEnd > hotMinOff) {
        size_t hotSpan = hotMaxEnd - hotMinOff;
        madvise(ctx->bundleBase + hotMinOff, hotSpan, MADV_WILLNEED);
        try_mlock_range(ctx->bundleBase + hotMinOff, hotSpan, ctx->cfg.useMlock, &ctx->lockedBytes);
    }
    return 0;
}

static int alloc_runtime_buffers(EngineContext *ctx) {
    id<MTLDevice> dev = ctx->dev;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    MTLResourceOptions privOpts = MTLResourceStorageModePrivate;
    int lockRuntimeKv = (ctx->cfg.useMlock && ctx->cfg.useMlockKv) ? 1 : 0;

    float invFreqHost[ROPE_HALF];
    for (int r = 0; r < ROPE_HALF; r++) {
        invFreqHost[r] = (float)(1.0 / pow(ROPE_THETA, (2.0 * r) / (double)ROPE_DIM));
    }
    ctx->bufInvFreq = [dev newBufferWithBytes:invFreqHost length:sizeof(invFreqHost) options:opts];

#if HAS_DELTANET
    ctx->deltaMSlotBytes     = (size_t)DELTA_VH * DELTA_HD * DELTA_HD * 4;
    ctx->deltaCSlotBytes     = (size_t)DELTA_QKV * DELTA_CONV * 4;
    ctx->deltaMBytesPerLayer = (size_t)2u * ctx->deltaMSlotBytes;
    ctx->deltaCBytesPerLayer = (size_t)RING_SLOTS * ctx->deltaCSlotBytes;
    for (int i = 0; i < NUM_DELTANET_LAYERS; i++) {
        ctx->bufDeltaM[i] = [dev newBufferWithLength:ctx->deltaMBytesPerLayer options:opts];
        ctx->bufDeltaC[i] = [dev newBufferWithLength:ctx->deltaCBytesPerLayer options:opts];
        try_mlock_range([ctx->bufDeltaM[i] contents], ctx->deltaMBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufDeltaC[i] contents], ctx->deltaCBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
    }
    ctx->repKStride  = (size_t)MAX_B * DELTA_KH * DELTA_HD * 4;
    ctx->repVStride  = (size_t)MAX_B * DELTA_VS * 4;
    ctx->repABStride = (size_t)MAX_B * DELTA_VH * 4;
    ctx->bufRepK = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repKStride  options:privOpts];
    ctx->bufRepV = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repVStride  options:privOpts];
    ctx->bufRepA = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repABStride options:privOpts];
    ctx->bufRepB = [dev newBufferWithLength:(size_t)NUM_DELTANET_LAYERS * ctx->repABStride options:privOpts];
#endif

    size_t kvBytesPerLayer = (size_t)ATTN_KVH * ctx->cfg.maxCtx * ATTN_HD * sizeof(__fp16);
    for (int i = 0; i < ATTN_KV_TOTAL_SLOTS; i++) {
        ctx->bufKCache[i] = [dev newBufferWithLength:kvBytesPerLayer options:opts];
        ctx->bufVCache[i] = [dev newBufferWithLength:kvBytesPerLayer options:opts];
        try_mlock_range([ctx->bufKCache[i] contents], kvBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufVCache[i] contents], kvBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
    }

    size_t qkvDim = max_sz((size_t)ATTN_QPACK, (size_t)max_sz(DELTA_QKV, 1));
    size_t mixDim = max_sz((size_t)ATTN_OS, (size_t)max_sz(DELTA_VS, 1));
    ctx->bInToks = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * 4 options:opts];
    ctx->bH      = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4 options:opts];
    ctx->bR      = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4 options:privOpts];
    ctx->bRmsInv = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * 4 options:privOpts];
    ctx->bXnXT   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 2 options:privOpts];
    ctx->bQkv    = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * qkvDim * 4 options:privOpts];
    ctx->bZ      = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * max_sz(DELTA_VS, 1) * 4 options:privOpts];
    ctx->bA      = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * max_sz(DELTA_VH, 1) * 4 options:privOpts];
    ctx->bB      = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * max_sz(DELTA_VH, 1) * 4 options:privOpts];
    ctx->bKraw   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * ATTN_KVS * 4 options:privOpts];
    ctx->bVraw   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * ATTN_KVS * 4 options:privOpts];
    ctx->bMixed  = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * max_sz(DELTA_QKV, 1) * 4 options:privOpts];
    ctx->bQn     = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * max_sz(DELTA_KS, 1) * 4 options:privOpts];
    ctx->bKn     = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * max_sz(DELTA_KS, 1) * 4 options:privOpts];
    ctx->bMixXT  = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * mixDim * 2 options:privOpts];
    ctx->bOout   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4 options:privOpts];
    ctx->bGate   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * INTER * 4 options:privOpts];
    ctx->bUp     = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * INTER * 4 options:privOpts];
    ctx->bActXT  = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * INTER * 2 options:privOpts];
    ctx->bDown   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4 options:privOpts];

    ctx->bMtpCat = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 2 * 2 options:privOpts];
    ctx->bMtpH   = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4 options:opts];
    ctx->bMtpTok = [dev newBufferWithLength:(size_t)MAX_PREFILL_B * 4 options:opts];
    ctx->bMtpT2  = [dev newBufferWithLength:16 * sizeof(Top2Host) options:opts];
    ctx->bDummyU = [dev newBufferWithLength:16 options:privOpts];

    ctx->bExactSc  = [dev newBufferWithLength:(size_t)MAX_B * VOCAB * 4 options:opts];
    ctx->bFScores  = [dev newBufferWithLength:(size_t)C_FINE * 4 options:privOpts];
    ctx->bRowMap   = [dev newBufferWithLength:(size_t)ctx->mipsRowCap * 4 options:privOpts];
    ctx->bRowCnt   = [dev newBufferWithLength:16 options:privOpts];
    ctx->bDispArgs = [dev newBufferWithLength:16 options:privOpts];
    ctx->bPScore   = [dev newBufferWithLength:(size_t)ctx->mipsRowCap * 4 options:privOpts];
    ctx->bBestTok  = [dev newBufferWithLength:(size_t)MAX_B * 4 options:opts];

    ctx->liveTokens = (uint32_t *)malloc((size_t)(ctx->cfg.maxCtx + 16u) * sizeof(uint32_t));
    ctx->liveLen = 0u;
    ctx->liveSlot = 0;
    ctx->liveMSlot = 0;
    prefix_cache_init(ctx, ctx->cfg.prefixCacheSlots);

    ctx->histBuf = (uint32_t *)malloc((size_t)(ctx->cfg.maxCtx + 16u) * sizeof(uint32_t));
    ctx->pldIdx.head = (int32_t *)malloc((size_t)PLD_HASH_SIZE * sizeof(int32_t));
    ctx->pldIdx.prev = (int32_t *)malloc((size_t)(ctx->cfg.maxCtx + 16u) * sizeof(int32_t));
    ctx->pldIdx.cap = ctx->cfg.maxCtx + 16u;
    ctx->pldIdx.len = 0;
    ctx->sampleCandBuf = (SampleCand *)malloc((size_t)VOCAB * sizeof(SampleCand));
    return (ctx->liveTokens && ctx->histBuf && ctx->pldIdx.head && ctx->pldIdx.prev && ctx->sampleCandBuf) ? 0 : -1;
}

static int engine_init_impl(EngineContext *ctx, const EngineConfig *cfg);

static const char *lmhead_label(int mode) {
    if (mode == LMHEAD_EXACT_I8) return "Exact INT8 lm_head";
    if (mode == LMHEAD_AUTO)     return "Auto INT8 lm_head";
    return "Shared MIPS INT8";
}

#if ENABLE_CROSS_LAYER_COLLAPSE
#define METAL_CLW1_MAGIC 0x31574C43u
typedef struct { uint32_t magic, version, hidden, numPairs; } Clw1FileHdr;
typedef struct { uint32_t firstLayer, secondLayer, rank, strategyId; float relError, cosSim; } Clw1PairHdr;

static int load_collapse_weights_metal(EngineContext *ctx) {
    for (int l = 0; l < NUM_LAYERS; l++) ctx->collapsePairIndexOf[l] = -1;
    if (!ctx->cfg.collapseWeightsPath) return 0;
    FILE *fp = fopen(ctx->cfg.collapseWeightsPath, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open --collapse-weights=%s\n", ctx->cfg.collapseWeightsPath);
        return -1;
    }
    Clw1FileHdr fh;
    if (fread(&fh, sizeof(fh), 1, fp) != 1 || fh.magic != METAL_CLW1_MAGIC ||
        fh.version != 1u || fh.hidden != HIDDEN || fh.numPairs > NUM_LAYERS) {
        fprintf(stderr, "ERROR: invalid CLW1 header in %s\n", ctx->cfg.collapseWeightsPath);
        fclose(fp);
        return -1;
    }
    ctx->collapseNumPairs = fh.numPairs;
    for (uint32_t i = 0; i < fh.numPairs; i++) {
        Clw1PairHdr ph;
        if (fread(&ph, sizeof(ph), 1, fp) != 1 || ph.firstLayer >= NUM_LAYERS) {
            fclose(fp);
            return -1;
        }
        CollapsePairMetal *e = &ctx->collapsePairs[i];
        e->firstLayer = (int)ph.firstLayer;
        e->secondLayer = (int)ph.secondLayer;
        e->rank = ph.rank;
        e->strategyId = ph.strategyId;
        e->relError = ph.relError;
        e->cosSim = ph.cosSim;
        if (ph.rank > ctx->collapseMaxRank) ctx->collapseMaxRank = ph.rank;
        if (ph.strategyId != 2u) {
            if (ph.rank == 0u) {
                size_t bytes = (size_t)HIDDEN * HIDDEN * 2u;
                e->bufW = [ctx->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                if (!e->bufW || fread([e->bufW contents], 1, bytes, fp) != bytes) { fclose(fp); return -1; }
                ctx->collapseBytes += bytes;
            } else {
                size_t vtB = (size_t)ph.rank * HIDDEN * 2u;
                size_t uB  = (size_t)HIDDEN * ph.rank * 2u;
                e->bufVt = [ctx->dev newBufferWithLength:vtB options:MTLResourceStorageModeShared];
                e->bufU  = [ctx->dev newBufferWithLength:uB  options:MTLResourceStorageModeShared];
                if (!e->bufVt || !e->bufU ||
                    fread([e->bufVt contents], 1, vtB, fp) != vtB ||
                    fread([e->bufU contents], 1, uB, fp) != uB) { fclose(fp); return -1; }
                ctx->collapseBytes += vtB + uB;
            }
        }
        size_t bB = (size_t)HIDDEN * 4u;
        e->bufBias = [ctx->dev newBufferWithLength:bB options:MTLResourceStorageModeShared];
        if (!e->bufBias || fread([e->bufBias contents], 1, bB, fp) != bB) { fclose(fp); return -1; }
        ctx->collapseBytes += bB;
        ctx->collapsePairIndexOf[e->firstLayer] = (int)i;
    }
    fclose(fp);
    if (ctx->collapseMaxRank > 0u) {
        size_t midB = (size_t)ctx->collapseMaxRank * MAX_PREFILL_B * 2u;
        ctx->bCollapseMid = [ctx->dev newBufferWithLength:midB options:MTLResourceStorageModePrivate];
        if (!ctx->bCollapseMid) return -1;
    }
    return 0;
}
#endif

static int init_dump_pair_io(EngineContext *ctx) {
    ctx->dumpPairLayer = -1;
    ctx->dumpPairFile = NULL;
    if (!ctx->cfg.dumpPairIoArg) return 0;
    const char *colon = strchr(ctx->cfg.dumpPairIoArg, ':');
    if (!colon || colon == ctx->cfg.dumpPairIoArg || !colon[1]) {
        fprintf(stderr, "ERROR: --dump-pair-io expects <layer>:<path>\n");
        return -1;
    }
    int layer = atoi(ctx->cfg.dumpPairIoArg);
    if (layer < 0 || layer + 1 >= NUM_LAYERS) {
        fprintf(stderr, "ERROR: --dump-pair-io layer %d out of range\n", layer);
        return -1;
    }
    FILE *fp = fopen(colon + 1, "wb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot create %s\n", colon + 1);
        return -1;
    }
    uint32_t hdr[4] = { 0x314F4950u, (uint32_t)HIDDEN, (uint32_t)layer, (uint32_t)(layer + 1) };
    fwrite(hdr, sizeof(uint32_t), 4, fp);
    const uint8_t *lBase = (const uint8_t *)[ctx->layers[layer].buf contents];
    fwrite(lBase + ctx->layers[layer].inNormOff, sizeof(float), HIDDEN, fp);
    fflush(fp);
    ctx->dumpPairLayer = layer;
    ctx->dumpPairFile = (void *)fp;
    ctx->bDumpIn  = [ctx->dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4u options:MTLResourceStorageModeShared];
    ctx->bDumpOut = [ctx->dev newBufferWithLength:(size_t)MAX_PREFILL_B * HIDDEN * 4u options:MTLResourceStorageModeShared];
    return (ctx->bDumpIn && ctx->bDumpOut) ? 0 : -1;
}

void engine_free(EngineContext *ctx) {
    if (!ctx) return;
    if (ctx->hasDraftClient) { llm_draft_client_close(&ctx->draftClient); ctx->hasDraftClient = 0; }
    if (ctx->dumpPairFile) { fclose((FILE *)ctx->dumpPairFile); ctx->dumpPairFile = NULL; }
    chat_prefix_free(&ctx->chatPrefixes);
    prefix_cache_free(ctx);
    if (@available(macOS 15.0, *)) {
        if (ctx->residencySet && ctx->queue) {
            [ctx->queue removeResidencySet:ctx->residencySet];
            [(id<MTLResidencySet>)ctx->residencySet endResidency];
        }
    }
    uint8_t *bundleBase = ctx->bundleBase;
    size_t bundleSize = ctx->bundleSize;
    int bundleFd = ctx->bundleFd, embFd = ctx->embFd;
    VocabDec vocab = ctx->vocab;
    BpeEncoder bpe = ctx->bpe;
    void *mallocs[5] = { ctx->liveTokens, ctx->histBuf, ctx->pldIdx.head, ctx->pldIdx.prev, ctx->sampleCandBuf };
    /* Zeroing the struct releases every Metal object; the bundle can be unmapped only after the
     * no-copy buffers that point into it are gone. */
    *ctx = (EngineContext){ 0 };
    ctx->bundleFd = -1;
    ctx->embFd = -1;
    if (bundleBase) munmap(bundleBase, bundleSize);
    if (bundleFd >= 0) close(bundleFd);
    if (embFd >= 0) close(embFd);
    free(vocab.offsets);
    free(vocab.blob);
    bpe_free(&bpe);
    for (int i = 0; i < 5; i++) free(mallocs[i]);
}

int engine_init(EngineContext *ctx, const EngineConfig *cfg) {
    if (engine_init_impl(ctx, cfg) != 0) {
        engine_free(ctx);
        return -1;
    }
    return 0;
}

static int engine_init_impl(EngineContext *ctx, const EngineConfig *cfg) {
    ctx->cfg = *cfg;
    ctx->lockedBytes = 0;
    ctx->bundleFd = -1;
    ctx->embFd = -1;
    if (cfg->hasSeed) {
        ctx->rngState = cfg->seed;
    } else {
        arc4random_buf(&ctx->rngState, sizeof(ctx->rngState));
    }
#if !HAS_MTP
    if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT) {
        ctx->cfg.mode = 0;
        ctx->cfg.modeStr = "base";
    }
#endif
#if !HAS_DELTANET || !ENABLE_DELTANET_WY
    ctx->cfg.useDeltaWy = 0;
#endif
#if !ENABLE_SB512_EPILOGUE
    ctx->cfg.useEpilogue = 0;
#endif
#if !ENABLE_AOT_ZERO_ULP
    ctx->cfg.useAotZeroUlp = 0;
#endif
    double tLoad0 = now_ms();
    ctx->dev = MTLCreateSystemDefaultDevice();
    if (!ctx->dev) {
        fprintf(stderr, "ERROR: no Metal GPU device available\n");
        return -1;
    }
    ctx->queue = [ctx->dev newCommandQueue];
    id<MTLLibrary> lib = load_shader_library(ctx->dev, ctx->cfg.shadersDir);
    if (!lib) return -1;
    if (init_pipelines(ctx, lib) != 0) return -1;
    if (load_weights(ctx) != 0) return -1;
    if (aot_constants_build(ctx) != 0) return -1;
    if (alloc_runtime_buffers(ctx) != 0) return -1;
#if ENABLE_CROSS_LAYER_COLLAPSE
    if (load_collapse_weights_metal(ctx) != 0) return -1;
#endif
    if (init_dump_pair_io(ctx) != 0) return -1;
    if (ctx->cfg.draftArtifactDir && ctx->cfg.mode == MODE_DRAFT) {
        if (llm_draft_client_open(&ctx->draftClient, ctx->cfg.draftArtifactDir, VOCAB, ctx->cfg.maxCtx) != 0) {
            return -1;
        }
        ctx->hasDraftClient = 1;
    }
    pin_weight_residency(ctx);

    ctx->loadMs = now_ms() - tLoad0;
#ifdef COMPILE_DRAFT_LIB
    FILE *logStream = stderr;
#else
    int isInteractive = (ctx->cfg.serveStdio || ctx->cfg.promptIdsArg || ctx->cfg.promptText || ctx->cfg.rawPromptText);
    FILE *logStream = isInteractive ? stderr : stdout;
#endif
    fprintf(logStream,
            "=== llm-inner Engine (%s | %s | mode=%s | delta=%s | epilogue=%d | aot0ulp=%d | NGram=%d | maxCtx=%u | prefillB=%u) ===\n",
            MODEL_NAME,
            lmhead_label(ctx->cfg.lmHeadMode),
            ctx->cfg.modeStr,
            ctx->cfg.useDeltaWy ? "wy" : "seq",
            ctx->cfg.useEpilogue,
            ctx->cfg.useAotZeroUlp,
            ctx->cfg.useNgram,
            ctx->cfg.maxCtx,
            ctx->cfg.prefillB);
    fprintf(logStream,
            "  Loaded in %.2f s | Weights=%s | BPE=%s | Layers=%.2f GB | MTP=%.2f GB | lmHead+MIPS=%.2f GB | AOT=%.1f KB | Mlock=%s (%.2f GB) | PrefixCache=%d | Residency=%s | RSS=%.2f GB\n",
            ctx->loadMs / 1000.0,
            ctx->usingBundle ? "bundle" : "dir",
            ctx->bpe.loaded ? "native" : "off",
            ctx->totalLayerBytes / 1e9,
            ctx->mtpBytes / 1e9,
            ctx->lmFileSz / 1e9,
            (double)ctx->aotZeroUlpBytes / 1024.0,
            ctx->cfg.useMlock ? "on" : "off",
            ctx->lockedBytes / 1e9,
            ctx->prefixCache.maxSlots,
            ctx->residencySet ? "pinned" : "standard",
            get_rss_gb());
#if ENABLE_HORIZONTAL_FUSION || ENABLE_CROSS_LAYER_COLLAPSE || ENABLE_VERTICAL_SRAM_MEGABLOCK || (PWL_ACT_MODE != 0)
    fprintf(logStream,
            "  Experiments: hFusion=%d | pwlMode=%d | megablock=%d (maxSramB=%d) | collapse=%d (pairs=%d, clw=%.1f MB)\n",
            (int)ENABLE_HORIZONTAL_FUSION, (int)PWL_ACT_MODE,
            (int)ENABLE_VERTICAL_SRAM_MEGABLOCK, (int)MEGABLOCK_MAX_SRAM_B,
            (int)ENABLE_CROSS_LAYER_COLLAPSE, (int)COLLAPSE_NUM_PAIRS,
            (double)ctx->collapseBytes / 1e6);
#endif
    fflush(logStream);
    return 0;
}

void engine_reset_state(EngineContext *ctx) {
    ctx->liveLen = 0u;
    ctx->liveSlot = 0;
    ctx->liveMSlot = 0;
#if HAS_DELTANET
    size_t mSlotBytes = ctx->deltaMSlotBytes;
    size_t cSlotBytes = ctx->deltaCSlotBytes;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)NUM_DELTANET_LAYERS, q, ^(size_t i) {
        memset([ctx->bufDeltaM[i] contents], 0, mSlotBytes);
        memset([ctx->bufDeltaC[i] contents], 0, cSlotBytes);
    });
#endif
}
