#include "metal_runtime.h"
#include "aot_constants.h"
#include "trace.h"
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
    long sysPage = sysconf(_SC_PAGESIZE);
    size_t pgSz = (sysPage > 0) ? (size_t)sysPage : 4096u;
    size_t aligned = (sz + pgSz - 1u) & ~(pgSz - 1u);
    return (aligned == 0u) ? pgSz : aligned;
}

static void try_mlock_range(void *ptr, size_t len, int enabled, size_t *lockedAcc) {
    if (!enabled || !ptr || len == 0u) return;
    if (mlock(ptr, len) == 0 && lockedAcc) {
        *lockedAcc += len;
    }
}

static void prefetch_fd_chunks(int fd, off_t size) {
    if (fd < 0 || size <= 0) return;
    const off_t chunk = (off_t)1 << 30;
    for (off_t off = 0; off < size; off += chunk) {
        struct radvisory ra;
        ra.ra_offset = off;
        ra.ra_count = (int)((size - off > chunk) ? chunk : (size - off));
        (void)fcntl(fd, F_RDADVISE, &ra);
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
    prefetch_fd_chunks(fd, (off_t)sz);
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
#if MODEL_KV_INT8
                [resSet addAllocation:ctx->bufKScale[i]];
                [resSet addAllocation:ctx->bufVScale[i]];
#endif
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

static uint64_t shader_source_hash(NSString *src) {
    NSData *data = [src dataUsingEncoding:NSUTF8StringEncoding];
    const uint8_t *p = (const uint8_t *)[data bytes];
    size_t n = (size_t)[data length];
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static NSURL *shader_cache_file(uint64_t hash) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *err = nil;
    NSURL *base = [fm URLForDirectory:NSCachesDirectory inDomain:NSUserDomainMask
                     appropriateForURL:nil create:YES error:&err];
    if (!base) return nil;
    NSURL *dir = [base URLByAppendingPathComponent:@"llm-inner/shaders" isDirectory:YES];
    if (![fm createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:&err]) {
        return nil;
    }
    return [dir URLByAppendingPathComponent:
                [NSString stringWithFormat:@"%016llx.mtlbarchive", (unsigned long long)hash]];
}

static id<MTLBinaryArchive> shader_archive_load(id<MTLDevice> dev, NSURL *url) {
    if (!url) return nil;
    if (@available(macOS 11.0, *)) {
        if (![[NSFileManager defaultManager] fileExistsAtPath:[url path]]) return nil;
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        desc.url = url;
        NSError *err = nil;
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:desc error:&err];
        if (!archive) {
            fprintf(stderr, "WARN: shader cache load failed (%s); compiling from source\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        return archive;
    }
    return nil;
}

static id<MTLBinaryArchive> shader_archive_create(id<MTLDevice> dev) {
    if (@available(macOS 11.0, *)) {
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        NSError *err = nil;
        id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:desc error:&err];
        if (!archive) {
            fprintf(stderr, "WARN: shader cache creation failed (%s); using source only\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        return archive;
    }
    return nil;
}

static int shader_archive_serialize(id<MTLBinaryArchive> archive, NSURL *url) {
    if (!archive || !url) return -1;
    if (@available(macOS 11.0, *)) {
        NSFileManager *fm = [NSFileManager defaultManager];
        NSURL *tmp = [url URLByAppendingPathExtension:@"tmp"];
        NSError *err = nil;
        [fm removeItemAtURL:tmp error:nil];
        if (![archive serializeToURL:tmp error:&err]) {
            fprintf(stderr, "WARN: shader cache serialize failed (%s)\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return -1;
        }
        [fm removeItemAtURL:url error:nil];
        if (![fm moveItemAtURL:tmp toURL:url error:&err]) {
            fprintf(stderr, "WARN: shader cache rename failed (%s)\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
            return -1;
        }
        return 0;
    }
    return -1;
}

static id<MTLLibrary> load_shader_library(id<MTLDevice> dev, const char *shadersDir,
                                          uint64_t *outHash) {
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
    [src appendFormat:@"#define M_ATTN_OUTPUT_GATE %d\n", (int)HAS_ATTN_OUTPUT_GATE];
    [src appendFormat:@"#define M_KV_INT8 %d\n", (int)MODEL_KV_INT8];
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
        "06_qpack.metal",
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
    if (outHash) *outHash = shader_source_hash(src);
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

static id<MTLBinaryArchive> gShaderArchive;
static int gShaderArchiveAdded;
static int gShaderArchiveIsNew;

static id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "ERROR: missing Metal kernel '%s'\n", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    if (gShaderArchive && !gShaderArchiveIsNew) {
        if (@available(macOS 11.0, *)) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            desc.binaryArchives = @[ gShaderArchive ];
            id<MTLComputePipelineState> cached =
                [dev newComputePipelineStateWithDescriptor:desc
                                                   options:MTLPipelineOptionNone
                                                 reflection:nil
                                                      error:&err];
            if (cached) return cached;
        }
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        fprintf(stderr, "ERROR: pipeline '%s': %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
        return nil;
    }
    if (gShaderArchive) {
        if (@available(macOS 11.0, *)) {
            MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
            desc.computeFunction = fn;
            NSError *addErr = nil;
            if ([gShaderArchive addComputePipelineFunctionsWithDescriptor:desc error:&addErr]) {
                gShaderArchiveAdded++;
            } else if (gShaderArchiveAdded == 0) {
                fprintf(stderr, "WARN: shader cache add failed for '%s' (%s)\n",
                        [name UTF8String],
                        addErr ? [[addErr localizedDescription] UTF8String] : "unknown");
            }
        }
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
    P->pEmbGathQpack = make_pipe(dev, lib, @"embed_gather_qpack");
    P->pMtpCatQpack = make_pipe(dev, lib, @"mtp_concat_norm_gpu_qpack");
    P->pMtpCat      = make_pipe(dev, lib, @"mtp_concat_norm_gpu");
    P->pMtpCatI8    = make_pipe(dev, lib, @"mtp_concat_norm_gpu_i8");
    P->pSbK1        = make_pipe(dev, lib, @"sb512_k1_match");
    P->pSbB4        = make_pipe(dev, lib, @"sb512_xt_b4_4r");
    P->pSbB6        = make_pipe(dev, lib, @"sb512_xt_b6_4r");
    P->pSbB8        = make_pipe(dev, lib, @"sb512_xt_b8_4r");
    P->pSbB16       = make_pipe(dev, lib, @"sb512_mma_b16_64r");
    P->pSbB32       = make_pipe(dev, lib, @"sb512_mma_b32_64r");
    P->pSbB64       = make_pipe(dev, lib, @"sb512_mma_b64_64r");
    P->pSbB128r     = make_pipe(dev, lib, @"sb512_mma_b64_128r");
    P->pSbResK1     = make_pipe(dev, lib, @"sb512_res_rm_k1");
    P->pSbResB4     = make_pipe(dev, lib, @"sb512_res_rm_b4");
    P->pSbResB6     = make_pipe(dev, lib, @"sb512_res_rm_b6");
    P->pSbResB8     = make_pipe(dev, lib, @"sb512_res_rm_b8");
    P->pSbResB16    = make_pipe(dev, lib, @"sb512_res_rm_b16");
    P->pSbResB32    = make_pipe(dev, lib, @"sb512_res_rm_b32");
    P->pSbResB64    = make_pipe(dev, lib, @"sb512_res_rm_b64");
    P->pSbResB128   = make_pipe(dev, lib, @"sb512_res_rm_b128");
    P->pSbResB128e  = make_pipe(dev, lib, @"sb512_res_rm_b128e");
    P->pSbGateUpK1  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_k1");
    P->pSbGateUpB4  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b4");
    P->pSbGateUpB6  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b6");
    P->pSbGateUpB8  = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b8");
    P->pSbGateUpB16 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b16");
    P->pSbGateUpB32 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b32");
    P->pSbGateUpB64 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b64");
    P->pSbGateUpB128 = make_pipe(dev, lib, @"sb512_gate_up_swiglu_b128");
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
    P->pFlashGqa2S  = make_pipe(dev, lib, @"attn_flash_tree_gqa2_split");
    P->pFlashMerge2 = make_pipe(dev, lib, @"attn_flash_merge_gqa2");
    P->pExactMma    = make_pipe(dev, lib, @"exact_lmhead_i8_mma_xt");
    P->pExactQpack  = make_pipe(dev, lib, @"exact_lmhead_qpack_xt");
    P->pExactArg    = make_pipe(dev, lib, @"exact_argmax_batch");
    P->pMipsF       = make_pipe(dev, lib, @"mips_score_fine_xt");
    P->pMipsTK      = make_pipe(dev, lib, @"select_top_k_64");
    P->pMipsPr      = make_pipe(dev, lib, @"mips_probe_exact_i8_xt");
    P->pMipsProbeQpack = make_pipe(dev, lib, @"mips_probe_qpack_xt");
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
        !P->pSbB128r ||
        !P->pSbResK1 || !P->pSbResB4 || !P->pSbResB6 || !P->pSbResB8 || !P->pSbResB16 || !P->pSbResB32 || !P->pSbResB64 ||
        !P->pSbResB128 || !P->pSbResB128e ||
        !P->pSbGateUpK1 || !P->pSbGateUpB4 || !P->pSbGateUpB6 || !P->pSbGateUpB8 || !P->pSbGateUpB16 || !P->pSbGateUpB32 || !P->pSbGateUpB64 ||
        !P->pSbGateUpB128 ||
        !P->pSmallMv || !P->pSmallAbMma || !P->pSmallAbFused ||
        !P->pPrepKV || !P->pFlash || !P->pFlashAot || !P->pFlashPref || !P->pPrepMtp2 || !P->pFlMtp2 || !P->pFlMtp2Aot ||
        !P->pFlashGqa2S || !P->pFlashMerge2 ||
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

static int load_embedding_weights(EngineContext *ctx, size_t *hotMinOff, size_t *hotMaxEnd) {
    size_t embSz = 0;
#if MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q6 || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q5 \
    || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q4 || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q3 \
    || MODEL_EMBED_CODEC == MODEL_CODEC_QPACK_Q2
    ctx->bufEmbed = load_named_weight(ctx, "embed_qpack.bin", 0, &embSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufEmbed) return -1;
    QpackHeader qh;
    if (embSz < sizeof(qh)) {
        fprintf(stderr, "ERROR: truncated embed_qpack.bin\n");
        return -1;
    }
    memcpy(&qh, [ctx->bufEmbed contents], sizeof(qh));
    if (qh.magic != QPACK_MAGIC || qh.rows != VOCAB || qh.cols != HIDDEN ||
        qh.bits < 2u || qh.bits > 6u || qh.levels != (1u << qh.bits) ||
        qh.dataOff >= embSz || (uint64_t)qh.dataOff + (uint64_t)qh.rows * qpack_row_bytes(HIDDEN, qh.bits) > embSz) {
        fprintf(stderr, "ERROR: invalid embed_qpack.bin header\n");
        return -1;
    }
    ctx->embedQpack = 1;
    ctx->embedBits = qh.bits;
    ctx->embedLevels = qh.levels;
    ctx->embedRowBytes = qpack_row_bytes(HIDDEN, qh.bits);
    ctx->embedDataOff = qh.dataOff;
    ctx->embedCbOff = qh.cbOff;
    ctx->embedAligned = align_page_sz(embSz);
    return 0;
#elif MODEL_EMBED_CODEC == MODEL_CODEC_B8
    ctx->bufEmbed = load_named_weight(ctx, "embed_i8.bin", 0, &embSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufEmbed) return -1;
    EmbedI8Header eh;
    if (embSz < sizeof(eh)) {
        fprintf(stderr, "ERROR: truncated embed_i8.bin\n");
        return -1;
    }
    memcpy(&eh, [ctx->bufEmbed contents], sizeof(eh));
    if (eh.magic != EMB8_MAGIC || eh.version != 1u || eh.rows != VOCAB || eh.cols != HIDDEN ||
        eh.groupSize == 0u || (HIDDEN % eh.groupSize) != 0u || eh.dataOff >= embSz ||
        eh.scaleOff >= embSz ||
        (size_t)eh.scaleOff + (size_t)eh.rows * (size_t)(HIDDEN / eh.groupSize) * 2u > embSz) {
        fprintf(stderr, "ERROR: invalid embed_i8.bin header\n");
        return -1;
    }
    ctx->embedI8 = 1;
    ctx->embedDataOff = eh.dataOff;
    ctx->embedScaleOff = eh.scaleOff;
    ctx->embedAligned = align_page_sz(embSz);
    return 0;
#else
    ctx->bufEmbed = load_named_weight(ctx, "embed_fp16.bin", 0, &embSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufEmbed) return -1;
    ctx->embedH = (__fp16 *)[ctx->bufEmbed contents];
    ctx->embedAligned = align_page_sz(embSz);
    return 0;
#endif
}

static int load_lmhead_weights(EngineContext *ctx, size_t *hotMinOff, size_t *hotMaxEnd) {
#if MODEL_LMHEAD_CODEC == MODEL_CODEC_EXACT_I8
    ctx->bufLmPack = load_named_weight(ctx, "lm_head_exact_i8.bin", 1, &ctx->lmFileSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufLmPack) return -1;
    const uint8_t *base = (const uint8_t *)[ctx->bufLmPack contents];
    size_t sz = ctx->lmFileSz;
    uint32_t hdr[8];
    if (sz < sizeof(hdr)) {
        fprintf(stderr, "ERROR: lm_head_exact_i8.bin is truncated (%zu B)\n", sz);
        return -1;
    }
    memcpy(hdr, base, sizeof(hdr));
    if (hdr[0] != LM8_MAGIC || hdr[1] != VOCAB || hdr[2] != HIDDEN || hdr[3] != C_FINE) {
        fprintf(stderr, "ERROR: invalid LM81 header (magic=0x%x vocab=%u hidden=%u cFine=%u)\n",
                hdr[0], hdr[1], hdr[2], hdr[3]);
        return -1;
    }
    ctx->lmCodec = MODEL_CODEC_EXACT_I8;
    ctx->totalPacked = hdr[4];
    size_t off = sizeof(hdr);
    ctx->lmWOff = off; off += (size_t)VOCAB * HIDDEN;
    ctx->lmScOff = off; off += (size_t)VOCAB * 4;
    ctx->lmFineCOff = off; off += (size_t)C_FINE * HIDDEN * 2;
    ctx->lmFineOffOff = off; off += (size_t)(C_FINE + 1) * 4;
    ctx->lmTokIdsOff = off; off += (size_t)ctx->totalPacked * 4;
    if (off > sz) {
        fprintf(stderr, "ERROR: lm_head_exact_i8.bin needs %zu B, file has %zu B\n", off, sz);
        return -1;
    }
    return validate_mips_index(base, ctx);
#elif MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q6 || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q5 \
    || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q4 || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q3 \
    || MODEL_LMHEAD_CODEC == MODEL_CODEC_QPACK_Q2
    ctx->bufLmPack = load_named_weight(ctx, "lm_head_qpack.bin", 1, &ctx->lmFileSz, hotMinOff, hotMaxEnd);
    if (!ctx->bufLmPack) return -1;
    const uint8_t *base = (const uint8_t *)[ctx->bufLmPack contents];
    size_t sz = ctx->lmFileSz;
    QpackHeader qh;
    if (sz < sizeof(qh)) {
        fprintf(stderr, "ERROR: lm_head_qpack.bin is truncated\n");
        return -1;
    }
    memcpy(&qh, base, sizeof(qh));
    size_t need = (size_t)qh.tokIdsOff + (size_t)qh.totalPacked * 4u;
    if (qh.magic != QPACK_MAGIC || qh.rows != VOCAB || qh.cols != HIDDEN ||
        qh.bits < 2u || qh.bits > 6u || qh.levels != (1u << qh.bits) ||
        qh.totalPacked > VOCAB || qh.dataOff >= sz || need > sz ||
        (qh.flags & QPACK_FLAG_CLUSTERED) == 0u) {
        fprintf(stderr, "ERROR: invalid lm_head_qpack.bin header\n");
        return -1;
    }
    ctx->lmCodec = (int)MODEL_LMHEAD_CODEC;
    ctx->lmBits = qh.bits;
    ctx->lmLevels = qh.levels;
    ctx->lmRowBytes = qpack_row_bytes(HIDDEN, qh.bits);
    ctx->lmCbOff = qh.cbOff;
    ctx->lmDataOff = qh.dataOff;
    ctx->lmFineCOff = qh.fineCOff;
    ctx->lmFineOffOff = qh.fineOffOff;
    ctx->lmTokIdsOff = qh.tokIdsOff;
    ctx->totalPacked = qh.totalPacked;
    return validate_mips_index(base, ctx);
#else
    fprintf(stderr, "ERROR: unsupported lm_head codec id=%d\n", (int)MODEL_LMHEAD_CODEC);
    return -1;
#endif
}

static int load_weights(EngineContext *ctx) {
    const char *wDir = ctx->cfg.weightsDir;
    const char *bundledBpe = "bpe_encoder.bin";
    char path[1024];

#if MODEL_WEIGHT_CODEC != MODEL_CODEC_SB512_Q4
    fprintf(stderr,
            "ERROR: unsupported layer weight codec id=%d; the metal backend implements %d (sb512_q4)\n",
            (int)MODEL_WEIGHT_CODEC, (int)MODEL_CODEC_SB512_Q4);
    return -1;
#endif

    int bundleStatus = try_open_bundle(ctx, wDir);
    if (bundleStatus < 0) return -1;

    if (ctx->usingBundle) {
        const LmwEntry *be = bundle_find_entry(ctx, bundledBpe);
        if (be && bpe_load_mem(&ctx->bpe, ctx->bundleBase + be->offset, (size_t)be->size) != 0) {
            fprintf(stderr, "ERROR: bpe_encoder.bin in the weights bundle is invalid\n");
            return -1;
        }
    } else {
        snprintf(path, sizeof(path), "%s/bpe_encoder.bin", wDir);
        if (access(path, R_OK) == 0 && bpe_load_file(&ctx->bpe, path) != 0) {
            fprintf(stderr, "ERROR: %s is invalid\n", path);
            return -1;
        }
    }
    if (ctx->bpe.loaded) {
        for (int e = 0; e < 3; e++) {
            ctx->state->effortVecLen[e] =
                bpe_encode_effort_prefix(&ctx->bpe, e, ctx->state->effortVec[e], 64u);
        }
        ctx->state->bpeLoaded = 1;
    }

    size_t hotMinOff = (size_t)-1;
    size_t hotMaxEnd = 0;

#if MODEL_EMBED_CODEC != MODEL_CODEC_B8 && MODEL_EMBED_CODEC != MODEL_CODEC_F16 \
    && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q6 && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q5 \
    && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q4 && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q3 \
    && MODEL_EMBED_CODEC != MODEL_CODEC_QPACK_Q2
    fprintf(stderr, "ERROR: unsupported embedding codec id=%d\n", (int)MODEL_EMBED_CODEC);
    return -1;
#endif
    if (load_embedding_weights(ctx, &hotMinOff, &hotMaxEnd) != 0) return -1;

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
        const LayerLayout *LL = &MODEL_LAYER_LAYOUTS[l];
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
        if (hdr[2] != LAYER_FILE_MARKER) {
            fprintf(stderr, "ERROR: %s has unknown layer file marker %u (want %u)\n", name, hdr[2],
                    LAYER_FILE_MARKER);
            return -1;
        }
        if (L->kind != (uint32_t)MODEL_LAYER_TYPES[l] || L->layerIdx != (uint32_t)l) {
            fprintf(stderr, "ERROR: %s has kind=%u index=%u, expected kind=%u index=%d\n", name,
                    L->kind, L->layerIdx, (unsigned)MODEL_LAYER_TYPES[l], l);
            return -1;
        }
        if (LL->magic != LAYER_LAYOUT_MAGIC || LL->kind != L->kind || LL->layerIdx != L->layerIdx ||
            LL->bytes != sz) {
            fprintf(stderr,
                    "ERROR: %s layout mismatch (magic=0x%x kind=%u idx=%u bytes=%u; file %zu B)\n",
                    name, LL->magic, LL->kind, LL->layerIdx, LL->bytes, sz);
            return -1;
        }
        L->inNormOff = LL->inNormOff;
        L->postNormOff = LL->postNormOff;
        L->convWOff = LL->convWOff;
        L->aLogOff = LL->aLogOff;
        L->dtBiasOff = LL->dtBiasOff;
        L->headNormOff = LL->headNormOff;
        L->wAOff = LL->wAOff;
        L->wBOff = LL->wBOff;
        L->qNormOff = LL->qNormOff;
        L->kNormOff = LL->kNormOff;
        int bad = 0;
        if (L->kind == 0) {
            ctx->deltaIdOf[l] = nDelta++;
            ctx->attnIdOf[l] = -1;
            bad |= parse_sb_at(base, sz, LL->wQkv.offset, LL->wQkv.rows, LL->wQkv.cols, name,
                               "in_proj_qkv", &L->wQkv);
            bad |= parse_sb_at(base, sz, LL->wZ.offset, LL->wZ.rows, LL->wZ.cols, name,
                               "in_proj_z", &L->wZ);
            bad |= parse_sb_at(base, sz, LL->wO.offset, LL->wO.rows, LL->wO.cols, name,
                               "out_proj", &L->wO);
        } else {
            ctx->attnIdOf[l] = nAttn++;
            ctx->deltaIdOf[l] = -1;
            bad |= parse_sb_at(base, sz, LL->wQ.offset, LL->wQ.rows, LL->wQ.cols, name,
                               "q_proj", &L->wQ);
            bad |= parse_sb_at(base, sz, LL->wK.offset, LL->wK.rows, LL->wK.cols, name,
                               "k_proj", &L->wK);
            bad |= parse_sb_at(base, sz, LL->wV.offset, LL->wV.rows, LL->wV.cols, name,
                               "v_proj", &L->wV);
            bad |= parse_sb_at(base, sz, LL->wO.offset, LL->wO.rows, LL->wO.cols, name,
                               "o_proj", &L->wO);
        }
        bad |= parse_sb_at(base, sz, LL->wGate.offset, LL->wGate.rows, LL->wGate.cols, name,
                           "gate_proj", &L->wGate);
        bad |= parse_sb_at(base, sz, LL->wUp.offset, LL->wUp.rows, LL->wUp.cols, name,
                           "up_proj", &L->wUp);
        bad |= parse_sb_at(base, sz, LL->wDown.offset, LL->wDown.rows, LL->wDown.cols, name,
                           "down_proj", &L->wDown);
        if (bad) return -1;
    }

#if HAS_MTP
    ctx->mtpBytes = 0;
    if (weight_exists(ctx, "mtp_layer.bin")) {
        ctx->mtp.buf =
            load_named_weight(ctx, "mtp_layer.bin", 1, &ctx->mtpBytes, &hotMinOff, &hotMaxEnd);
        if (!ctx->mtp.buf) return -1;
        const uint8_t *base = (const uint8_t *)[ctx->mtp.buf contents];
        size_t sz = ctx->mtpBytes;
        const MtpLayout *ML = &MODEL_MTP_LAYOUT;
        if (sz < 16u || ML->magic != LAYER_LAYOUT_MAGIC || ML->bytes != sz) {
            fprintf(stderr, "ERROR: mtp_layer.bin layout mismatch (%zu B vs %u B)\n", sz,
                    ML->bytes);
            return -1;
        }
        uint32_t hdr[4];
        memcpy(hdr, base, sizeof(hdr));
        ctx->mtp.gSize = hdr[0];
        ctx->mtp.concatOrder = hdr[1];
        ctx->mtp.ropeOffset = hdr[2];
        ctx->mtp.preNormEmbOff = ML->preNormEmbOff;
        ctx->mtp.preNormHidOff = ML->preNormHidOff;
        ctx->mtp.inNormOff = ML->inNormOff;
        ctx->mtp.postNormOff = ML->postNormOff;
        ctx->mtp.qNormOff = ML->qNormOff;
        ctx->mtp.kNormOff = ML->kNormOff;
        ctx->mtp.outNormOff = ML->outNormOff;
        const char *f = "mtp_layer.bin";
        int bad = 0;
        bad |= parse_sb_at(base, sz, ML->fc.offset, ML->fc.rows, ML->fc.cols, f, "fc",
                           &ctx->mtp.fc);
        bad |= parse_sb_at(base, sz, ML->wQ.offset, ML->wQ.rows, ML->wQ.cols, f, "q_proj",
                           &ctx->mtp.wQ);
        bad |= parse_sb_at(base, sz, ML->wK.offset, ML->wK.rows, ML->wK.cols, f, "k_proj",
                           &ctx->mtp.wK);
        bad |= parse_sb_at(base, sz, ML->wV.offset, ML->wV.rows, ML->wV.cols, f, "v_proj",
                           &ctx->mtp.wV);
        bad |= parse_sb_at(base, sz, ML->wO.offset, ML->wO.rows, ML->wO.cols, f, "o_proj",
                           &ctx->mtp.wO);
        bad |= parse_sb_at(base, sz, ML->wGate.offset, ML->wGate.rows, ML->wGate.cols, f,
                           "gate_proj", &ctx->mtp.wGate);
        bad |= parse_sb_at(base, sz, ML->wUp.offset, ML->wUp.rows, ML->wUp.cols, f, "up_proj",
                           &ctx->mtp.wUp);
        bad |= parse_sb_at(base, sz, ML->wDown.offset, ML->wDown.rows, ML->wDown.cols, f,
                           "down_proj", &ctx->mtp.wDown);
        if (bad) return -1;
    } else if (ctx->cfg.mode > 0 && ctx->cfg.mode != MODE_DRAFT) {
        fprintf(stderr, "ERROR: mode=%s requires mtp_layer.bin\n", ctx->cfg.modeStr);
        return -1;
    }
#endif

    ctx->lmFileSz = 0;
    if (load_lmhead_weights(ctx, &hotMinOff, &hotMaxEnd) != 0) return -1;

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
    uint32_t cap = ctx->prefillCap;

    float invFreqHost[ROPE_HALF];
    for (int r = 0; r < ROPE_HALF; r++) {
        invFreqHost[r] = (float)(1.0 / pow(ROPE_THETA, (2.0 * r) / (double)ROPE_DIM));
    }
    ctx->bufInvFreq = [dev newBufferWithBytes:invFreqHost length:sizeof(invFreqHost) options:opts];
    {
        size_t half = (size_t)ROPE_HALF;
        size_t count = (size_t)ctx->cfg.maxCtx * half;
        ctx->bufRopeTab = [dev newBufferWithLength:count * 2u * sizeof(float) options:opts];
        if (!ctx->bufRopeTab) return -1;
        float *tab = (float *)[ctx->bufRopeTab contents];
        for (uint32_t pos = 0; pos < ctx->cfg.maxCtx; pos++) {
            for (size_t d = 0; d < half; d++) {
                float ang = (float)pos * invFreqHost[d];
                tab[(size_t)pos * half + d] = cosf(ang);
                tab[count + (size_t)pos * half + d] = sinf(ang);
            }
        }
    }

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
#if MODEL_KV_INT8
    kvBytesPerLayer = (size_t)ATTN_KVH * ctx->cfg.maxCtx * ATTN_HD;
#endif
    size_t kvScaleBytes = (size_t)ATTN_KVH * ctx->cfg.maxCtx * sizeof(float);
    for (int i = 0; i < ATTN_KV_TOTAL_SLOTS; i++) {
        ctx->bufKCache[i] = [dev newBufferWithLength:kvBytesPerLayer options:opts];
        ctx->bufVCache[i] = [dev newBufferWithLength:kvBytesPerLayer options:opts];
        try_mlock_range([ctx->bufKCache[i] contents], kvBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufVCache[i] contents], kvBytesPerLayer, lockRuntimeKv, &ctx->lockedBytes);
#if MODEL_KV_INT8
        ctx->bufKScale[i] = [dev newBufferWithLength:kvScaleBytes options:opts];
        ctx->bufVScale[i] = [dev newBufferWithLength:kvScaleBytes options:opts];
        try_mlock_range([ctx->bufKScale[i] contents], kvScaleBytes, lockRuntimeKv, &ctx->lockedBytes);
        try_mlock_range([ctx->bufVScale[i] contents], kvScaleBytes, lockRuntimeKv, &ctx->lockedBytes);
#endif
    }

    size_t qkvDim = max_sz((size_t)ATTN_QPACK, (size_t)max_sz(DELTA_QKV, 1));
    size_t mixDim = max_sz((size_t)ATTN_OS, (size_t)max_sz(DELTA_VS, 1));
    ctx->bInToks = [dev newBufferWithLength:(size_t)cap * 4 options:opts];
    ctx->bH      = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:opts];
    ctx->bR      = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:privOpts];
    ctx->bRmsInv = [dev newBufferWithLength:(size_t)cap * 4 options:privOpts];
    ctx->bXnXT   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 2 options:privOpts];
    ctx->bQkv    = [dev newBufferWithLength:(size_t)cap * qkvDim * 4 options:privOpts];
    ctx->bZ      = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_VS, 1) * 4 options:privOpts];
    ctx->bA      = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_VH, 1) * 4 options:privOpts];
    ctx->bB      = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_VH, 1) * 4 options:privOpts];
    ctx->bKraw   = [dev newBufferWithLength:(size_t)cap * ATTN_KVS * 4 options:privOpts];
    ctx->bVraw   = [dev newBufferWithLength:(size_t)cap * ATTN_KVS * 4 options:privOpts];
    ctx->bMixed  = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_QKV, 1) * 4 options:privOpts];
    ctx->bQn     = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_KS, 1) * 4 options:privOpts];
    ctx->bKn     = [dev newBufferWithLength:(size_t)cap * max_sz(DELTA_KS, 1) * 4 options:privOpts];
    ctx->bMixXT  = [dev newBufferWithLength:(size_t)cap * mixDim * 2 options:privOpts];
    ctx->bOout   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:privOpts];
    ctx->bGate   = [dev newBufferWithLength:(size_t)cap * INTER * 4 options:privOpts];
    ctx->bUp     = [dev newBufferWithLength:(size_t)cap * INTER * 4 options:privOpts];
    ctx->bActXT  = [dev newBufferWithLength:(size_t)cap * INTER * 2 options:privOpts];
    ctx->bDown   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:privOpts];

    ctx->bMtpCat = [dev newBufferWithLength:(size_t)cap * HIDDEN * 2 * 2 options:privOpts];
    ctx->bMtpH   = [dev newBufferWithLength:(size_t)cap * HIDDEN * 4 options:opts];
    ctx->bMtpTok = [dev newBufferWithLength:(size_t)cap * 4 options:opts];
    ctx->bMtpT2  = [dev newBufferWithLength:16 * sizeof(Top2Host) options:opts];
    ctx->bDummyU = [dev newBufferWithLength:16 options:privOpts];

    ctx->bWarmH   = [dev newBufferWithLength:(size_t)64 * HIDDEN * 4 options:opts];
    ctx->bWarmTok = [dev newBufferWithLength:(size_t)(cap + 1u) * 4 options:opts];
    ctx->bPrefToks = [dev newBufferWithLength:(size_t)4 * (size_t)(cap + 1u) * 4 options:opts];
    ctx->warmCap = 64u;

    ctx->bExactSc  = [dev newBufferWithLength:(size_t)MAX_B * VOCAB * 4 options:opts];
    ctx->bFScores  = [dev newBufferWithLength:(size_t)C_FINE * 4 options:privOpts];
    ctx->bRowMap   = [dev newBufferWithLength:(size_t)ctx->mipsRowCap * 4 options:privOpts];
    ctx->bRowCnt   = [dev newBufferWithLength:16 options:privOpts];
    ctx->bDispArgs = [dev newBufferWithLength:16 options:privOpts];
    ctx->bPScore   = [dev newBufferWithLength:(size_t)ctx->mipsRowCap * 4 options:privOpts];
    ctx->bBestTok  = [dev newBufferWithLength:(size_t)MAX_B * 4 options:opts];
    ctx->bFlashPart = [dev newBufferWithLength:(size_t)(ATTN_QH / 2u) * MAX_B * 8u * 516u * sizeof(float) options:privOpts];
    return (ctx->bBestTok && ctx->bExactSc && ctx->bFlashPart) ? 0 : -1;
}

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
        size_t midB = (size_t)ctx->collapseMaxRank * ctx->prefillCap * 2u;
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
    ctx->bDumpIn  = [ctx->dev newBufferWithLength:(size_t)ctx->prefillCap * HIDDEN * 4u options:MTLResourceStorageModeShared];
    ctx->bDumpOut = [ctx->dev newBufferWithLength:(size_t)ctx->prefillCap * HIDDEN * 4u options:MTLResourceStorageModeShared];
    return (ctx->bDumpIn && ctx->bDumpOut) ? 0 : -1;
}

void metal_context_free(EngineState *st) {
    if (!st || !st->backend) return;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (ctx->hasDraftClient) {
        llm_draft_client_close(&ctx->draftClient);
        ctx->hasDraftClient = 0;
    }
    if (ctx->dumpPairFile) {
        fclose((FILE *)ctx->dumpPairFile);
        ctx->dumpPairFile = NULL;
    }
    for (int i = 0; i < METAL_PREFIX_MAX_SLOTS; i++) {
        MetalPrefixStore *s = &ctx->prefixStores[i];
        free(s->deltaM);
        free(s->deltaC);
        free(s->kCache);
        free(s->vCache);
        free(s->kScale);
        free(s->vScale);
        free(s->mtpK);
        free(s->mtpV);
    }
    if (@available(macOS 15.0, *)) {
        if (ctx->residencySet && ctx->queue) {
            [ctx->queue removeResidencySet:ctx->residencySet];
            [(id<MTLResidencySet>)ctx->residencySet endResidency];
        }
    }
    uint8_t *bundleBase = ctx->bundleBase;
    size_t bundleSize = ctx->bundleSize;
    int bundleFd = ctx->bundleFd, embFd = ctx->embFd;
    BpeEncoder bpe = ctx->bpe;
    *ctx = (EngineContext){ 0 };
    ctx->bundleFd = -1;
    ctx->embFd = -1;
    if (bundleBase) munmap(bundleBase, bundleSize);
    if (bundleFd >= 0) close(bundleFd);
    if (embFd >= 0) close(embFd);
    bpe_free(&bpe);
    free(ctx);
    st->backend = NULL;
}

static uint32_t compute_prefill_cap(const EngineConfig *cfg) {
    uint32_t cap = cfg->prefillB ? cfg->prefillB : MAX_PREFILL_B;
    if (cfg->prefillBAuto) cap = MAX_PREFILL_B;
    if (cap > MAX_PREFILL_B) cap = MAX_PREFILL_B;
    if (cap < (uint32_t)MAX_B) cap = (uint32_t)MAX_B;
    return cap;
}

int metal_context_init(EngineState *st, const EngineConfig *cfg) {
    if (!st || !cfg) return -1;
    EngineContext *ctx = (EngineContext *)calloc(1, sizeof(EngineContext));
    if (!ctx) return -1;
    ctx->state = st;
    ctx->cfg = *cfg;
    ctx->prefillCap = compute_prefill_cap(cfg);
    ctx->bundleFd = -1;
    ctx->embFd = -1;
    ctx->loadMs = now_ms();
    st->backend = ctx;
    ctx->dev = MTLCreateSystemDefaultDevice();
    if (!ctx->dev) {
        fprintf(stderr, "ERROR: no Metal GPU device available\n");
        return -1;
    }
    ctx->queue = [ctx->dev newCommandQueue];
    if (!ctx->queue) {
        fprintf(stderr, "ERROR: cannot create the Metal command queue\n");
        return -1;
    }
    double tShaders = now_ms();
    uint64_t srcHash = 0;
    id<MTLLibrary> lib = load_shader_library(ctx->dev, ctx->cfg.shadersDir, &srcHash);
    if (!lib) return -1;
    NSURL *cacheURL = (ctx->cfg.useShaderCache && srcHash != 0u) ? shader_cache_file(srcHash) : nil;
    gShaderArchive = shader_archive_load(ctx->dev, cacheURL);
    int archiveLoaded = (gShaderArchive != nil);
    gShaderArchiveIsNew = archiveLoaded ? 0 : 1;
    if (archiveLoaded) {
        ctx->shaderCacheState = 1;
    } else if (cacheURL) {
        gShaderArchive = shader_archive_create(ctx->dev);
    }
    gShaderArchiveAdded = 0;
    int initRc = init_pipelines(ctx, lib);
    int added = gShaderArchiveAdded;
    if (initRc == 0 && gShaderArchive && cacheURL && (added > 0 || !archiveLoaded)) {
        if (shader_archive_serialize(gShaderArchive, cacheURL) == 0) {
            ctx->shaderCacheState = (ctx->shaderCacheState == 1) ? 1 : 2;
        }
    }
    gShaderArchive = nil;
    gShaderArchiveAdded = 0;
    gShaderArchiveIsNew = 0;
    ctx->shaderMs = now_ms() - tShaders;
    if (initRc != 0) return -1;
    return 0;
}

int metal_load_weights(EngineState *st) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (load_weights(ctx) != 0) return -1;
    if (aot_constants_build(ctx) != 0) return -1;
#if ENABLE_CROSS_LAYER_COLLAPSE
    if (load_collapse_weights_metal(ctx) != 0) return -1;
#endif
    if (init_dump_pair_io(ctx) != 0) return -1;
    if (ctx->cfg.draftArtifactDir && ctx->cfg.mode == MODE_DRAFT) {
        int rc = llm_draft_client_open(&ctx->draftClient, ctx->cfg.draftArtifactDir, VOCAB,
                                       ctx->cfg.maxCtx);
        if (rc == -2) return -1; /* vocab mismatch: hard error, never silently degrade */
        if (rc != 0) {
            /* Missing draft bundle/dylib: documented fallback to the internal MTP path. */
#if HAS_MTP
            if (MAX_B >= 4) {
                ctx->cfg.mode = 3;
                ctx->cfg.modeStr = "adaptive";
            } else {
                ctx->cfg.mode = 1;
                ctx->cfg.modeStr = "mtp3";
            }
            ctx->cfg.useNgram = 1;
#else
            ctx->cfg.mode = 0;
            ctx->cfg.modeStr = "base";
            ctx->cfg.useNgram = 0;
#endif
            st->cfg.mode = ctx->cfg.mode;
            st->cfg.modeStr = ctx->cfg.modeStr;
            st->cfg.useNgram = ctx->cfg.useNgram;
            fprintf(stderr,
                    "WARN: external draft artifact '%s' unavailable; falling back to mode=%s\n",
                    ctx->cfg.draftArtifactDir, ctx->cfg.modeStr);
        } else {
            ctx->hasDraftClient = 1;
        }
    }
    st->totalLayerBytes = (double)ctx->totalLayerBytes;
    st->mtpBytes = (double)ctx->mtpBytes;
    st->lmFileSz = (double)ctx->lmFileSz;
    st->usingBundle = ctx->usingBundle;
    return 0;
}

static size_t metal_scratch_bytes(const EngineContext *ctx) {
    id<MTLBuffer> bufs[] = {
        ctx->bInToks, ctx->bH, ctx->bR, ctx->bRmsInv, ctx->bXnXT, ctx->bQkv, ctx->bZ,
        ctx->bA, ctx->bB, ctx->bKraw, ctx->bVraw, ctx->bMixed, ctx->bQn, ctx->bKn,
        ctx->bMixXT, ctx->bOout, ctx->bGate, ctx->bUp, ctx->bActXT, ctx->bDown,
        ctx->bMtpCat, ctx->bMtpH, ctx->bMtpTok, ctx->bWarmH, ctx->bWarmTok, ctx->bPrefToks
    };
    size_t total = 0u;
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
        if (bufs[i]) total += [bufs[i] length];
    }
    return total;
}

int metal_alloc(EngineState *st) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    if (alloc_runtime_buffers(ctx) != 0) return -1;
    pin_weight_residency(ctx);
    if (ctx->cfg.doTrace) engine_trace_install(ctx);
    st->lockedBytes = ctx->lockedBytes;
    st->residencyPinned = ctx->residencySet ? 1 : 0;
    st->loadMs = now_ms() - ctx->loadMs;
    ctx->loadMs = st->loadMs;
#ifdef COMPILE_DRAFT_LIB
    FILE *logStream = stderr;
#else
    int isInteractive = (ctx->cfg.serveStdio || ctx->cfg.promptIdsArg || ctx->cfg.promptText ||
                         ctx->cfg.rawPromptText);
    FILE *logStream = isInteractive ? stderr : stdout;
#endif
    fprintf(logStream,
            "=== llm-inner Engine (%s | %s | mode=%s | delta=%s | epilogue=%d | aot0ulp=%d | "
            "NGram=%d | maxCtx=%u | prefillB=%u) ===\n",
            MODEL_NAME, lmhead_label(ctx->cfg.lmHeadMode), ctx->cfg.modeStr,
            ctx->cfg.useDeltaWy ? "wy" : "seq", ctx->cfg.useEpilogue, ctx->cfg.useAotZeroUlp,
            ctx->cfg.useNgram, ctx->cfg.maxCtx, ctx->cfg.prefillB);
    fprintf(logStream,
            "  Loaded in %.2f s | Weights=%s | BPE=%s | Layers=%.2f GB | MTP=%.2f GB | "
            "lmHead+MIPS=%.2f GB | AOT=%.1f KB | Mlock=%s (%.2f GB) | PrefixCache=%d "
            "(%.0f MB/slot) | Scratch=%.0f MB (B=%u) | Shaders=%.2f s (cache=%s) | GPU=%.2f GB | "
            "Residency=%s | RSS=%.2f GB\n",
            ctx->loadMs / 1000.0, ctx->usingBundle ? "bundle" : "dir",
            ctx->bpe.loaded ? "native" : "off", ctx->totalLayerBytes / 1e9, ctx->mtpBytes / 1e9,
            ctx->lmFileSz / 1e9, (double)ctx->aotZeroUlpBytes / 1024.0,
            ctx->cfg.useMlock ? "on" : "off", ctx->lockedBytes / 1e9,
            st->prefixCache.maxSlots,
            (double)prefix_cache_estimate_slot_bytes_ex(ctx->cfg.maxCtx,
                                                        ctx->cfg.prefixSnapshotHalf,
                                                        ctx->cfg.prefixSnapshotKvInt8) /
                1e6,
            (double)metal_scratch_bytes(ctx) / 1e6, ctx->prefillCap, ctx->shaderMs / 1000.0,
            (ctx->shaderCacheState == 1) ? "hit" : ((ctx->shaderCacheState == 2) ? "written" : "off"),
            (double)[ctx->dev currentAllocatedSize] / 1e9,
            ctx->residencySet ? "pinned" : "standard", get_rss_gb());
#if ENABLE_HORIZONTAL_FUSION || ENABLE_CROSS_LAYER_COLLAPSE || ENABLE_VERTICAL_SRAM_MEGABLOCK || (PWL_ACT_MODE != 0)
    fprintf(logStream,
            "  Experiments: hFusion=%d | pwlMode=%d | megablock=%d (maxSramB=%d) | collapse=%d "
            "(pairs=%d, clw=%.1f MB)\n",
            (int)ENABLE_HORIZONTAL_FUSION, (int)PWL_ACT_MODE, (int)ENABLE_VERTICAL_SRAM_MEGABLOCK,
            (int)MEGABLOCK_MAX_SRAM_B, (int)ENABLE_CROSS_LAYER_COLLAPSE, (int)COLLAPSE_NUM_PAIRS,
            (double)ctx->collapseBytes / 1e6);
#endif
    fflush(logStream);
    return 0;
}

int metal_reset_state(EngineState *st) {
    if (!st || !st->backend) return -1;
    EngineContext *ctx = (EngineContext *)st->backend;
    ctx->pending.active = 0;
    ctx->mtpKvCatchupStart = 0u;
    ctx->mtpKvCatchupCount = 0u;
#if HAS_DELTANET
    size_t mSlotBytes = ctx->deltaMSlotBytes;
    size_t cSlotBytes = ctx->deltaCSlotBytes;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)NUM_DELTANET_LAYERS, q, ^(size_t i) {
        memset([ctx->bufDeltaM[i] contents], 0, mSlotBytes);
        memset([ctx->bufDeltaC[i] contents], 0, cSlotBytes);
    });
#endif
    return 0;
}
