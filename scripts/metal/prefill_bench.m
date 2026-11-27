/*
 * F4 prefill GEMM microbenchmark driver.
 *
 * Compiles a Metal source file at runtime (same path as the engine), runs a set
 * of sb512 kernels over synthetic superblock weights, verifies bit-exactness
 * against a reference kernel and reports median GPU/wall times as JSON.
 *
 * All layouts mirror the runtime: SB rows packed as [rows][nSB][17 uint4],
 * XT as [cols][stride] half, O as [B][rows] float, GemvP {rows, cols, B, nSB}.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t B;
    uint32_t nSB;
} GemvP;

static uint64_t g_seed = 0x9e3779b97f4a7c15ull;

static uint64_t splitmix64(void) {
    uint64_t z = (g_seed += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double urand(void) {
    return (double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0);
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

static double median(double *values, int n) {
    qsort(values, (size_t)n, sizeof(double), cmp_double);
    if (n == 0) return 0.0;
    return (n & 1) ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

static NSString *arg_value(int argc, char **argv, const char *name) {
    size_t len = strlen(name);
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], name, len) == 0 && argv[i][len] == '=') {
            return [NSString stringWithUTF8String:argv[i] + len + 1];
        }
    }
    return nil;
}

static BOOL has_flag(int argc, char **argv, const char *name) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], name) == 0) return YES;
    }
    return NO;
}

static double now_ms(void) {
    return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1.0e6;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *shaderPath = arg_value(argc, argv, "--shader");
        NSString *jsonPath = arg_value(argc, argv, "--json");
        if (shaderPath == nil) {
            fprintf(stderr, "missing --shader=<path>\n");
            return 2;
        }
        uint32_t rows = arg_value(argc, argv, "--rows")
                            ? (uint32_t)[arg_value(argc, argv, "--rows") intValue] : 5120u;
        uint32_t cols = arg_value(argc, argv, "--cols")
                            ? (uint32_t)[arg_value(argc, argv, "--cols") intValue] : 5120u;
        uint32_t nSB = arg_value(argc, argv, "--nSB")
                           ? (uint32_t)[arg_value(argc, argv, "--nSB") intValue] : (cols / 512u);
        uint32_t B = arg_value(argc, argv, "--B")
                         ? (uint32_t)[arg_value(argc, argv, "--B") intValue] : 64u;
        int iters = arg_value(argc, argv, "--iters")
                        ? [arg_value(argc, argv, "--iters") intValue] : 15;
        int reps = arg_value(argc, argv, "--reps")
                       ? [arg_value(argc, argv, "--reps") intValue] : 5;
        int warmup = arg_value(argc, argv, "--warmup")
                         ? [arg_value(argc, argv, "--warmup") intValue] : 3;
        NSString *kernelsArg = arg_value(argc, argv, "--kernels");
        NSString *refArg = arg_value(argc, argv, "--reference");
        NSString *seedArg = arg_value(argc, argv, "--seed");
        if (seedArg) g_seed = strtoull([seedArg UTF8String], NULL, 0);

        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:shaderPath
                                                     encoding:NSUTF8StringEncoding
                                                        error:&error];
        if (source == nil) {
            fprintf(stderr, "cannot read shader: %s\n", [[error description] UTF8String]);
            return 2;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            fprintf(stderr, "no Metal device\n");
            return 2;
        }
        MTLCompileOptions *options = [MTLCompileOptions new];
        NSMutableDictionary<NSString *, NSString *> *macros = [NSMutableDictionary dictionary];
        for (int i = 1; i < argc; i++) {
            const char *a = argv[i];
            if (strncmp(a, "--define=", 9) != 0) continue;
            NSString *pair = [NSString stringWithUTF8String:a + 9];
            NSRange eq = [pair rangeOfString:@"="];
            if (eq.location == NSNotFound) {
                macros[pair] = @"1";
            } else {
                macros[[pair substringToIndex:eq.location]] =
                    [pair substringFromIndex:eq.location + 1];
            }
        }
        options.preprocessorMacros = macros;
        id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
        if (library == nil) {
            fprintf(stderr, "shader compile failed: %s\n", [[error description] UTF8String]);
            return 2;
        }

        NSMutableArray<NSString *> *kernels = [NSMutableArray array];
        if (kernelsArg.length > 0) {
            for (NSString *name in [kernelsArg componentsSeparatedByString:@","]) {
                [kernels addObject:[name stringByTrimmingCharactersInSet:
                                          [NSCharacterSet whitespaceCharacterSet]]];
            }
        } else {
            [kernels addObject:@"sb512_mma_b64_64r"];
        }
        NSString *reference = refArg ?: kernels.firstObject;

        size_t sbBytes = (size_t)rows * nSB * 17u * 16u;
        size_t sbWords = sbBytes / sizeof(uint32_t);
        uint32_t *sb = (uint32_t *)calloc(sbWords, sizeof(uint32_t));
        for (uint32_t r = 0; r < rows; r++) {
            for (uint32_t s = 0; s < nSB; s++) {
                uint8_t *base = (uint8_t *)sb + (((size_t)r * nSB + s) * 17u * 16u);
                __fp16 *scales = (__fp16 *)base;
                for (int g = 0; g < 8; g++) scales[g] = (__fp16)(0.01 + 0.05 * urand());
                uint32_t *w = (uint32_t *)(base + 16u);
                for (int k = 0; k < 64; k++) w[k] = (uint32_t)splitmix64();
            }
        }
        uint32_t st = (B <= 64u) ? 64u : ((B + 7u) & ~7u);
        size_t xCount = (size_t)cols * st;
        __fp16 *xp = (__fp16 *)calloc(xCount, sizeof(__fp16));
        for (size_t i = 0; i < xCount; i++) xp[i] = (__fp16)(urand() * 2.0 - 1.0);
        size_t oCount = (size_t)(B + 128u) * rows;

        typedef struct { __fp16 v[16]; } CB16;
        CB16 cb;
        for (int i = 0; i < 16; i++) cb.v[i] = (__fp16)(-1.0 + (2.0 * i) / 15.0);
        const void *cbPtr = &cb;

        id<MTLBuffer> sbBuf = [device newBufferWithLength:sbBytes
                                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> xBuf = [device newBufferWithLength:xCount * sizeof(__fp16)
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> oBuf = [device newBufferWithLength:oCount * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
        memcpy(sbBuf.contents, sb, sbBytes);
        memcpy(xBuf.contents, xp, xCount * sizeof(__fp16));
        memset(oBuf.contents, 0, oCount * sizeof(float));
        free(sb);
        free(xp);

        GemvP P = { rows, cols, B, nSB };
        NSString *tilesArg = arg_value(argc, argv, "--tiles");
        NSString *rtilesArg = arg_value(argc, argv, "--rtiles");
        size_t validCount = (size_t)B * rows;
        double *wallSamples = (double *)calloc((size_t)iters, sizeof(double));
        double *gpuSamples = (double *)calloc((size_t)iters, sizeof(double));

        id<MTLCommandQueue> queue = [device newCommandQueue];
        float *refOut = (float *)calloc(validCount, sizeof(float));
        BOOL haveRef = NO;
        NSMutableArray *results = [NSMutableArray array];

        for (NSString *name in kernels) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (function == nil) {
                fprintf(stderr, "missing kernel: %s\n", [name UTF8String]);
                return 2;
            }
            id<MTLComputePipelineState> pipeline =
                [device newComputePipelineStateWithFunction:function error:&error];
            if (pipeline == nil) {
                fprintf(stderr, "pipeline %s failed: %s\n", [name UTF8String],
                        [[error description] UTF8String]);
                return 2;
            }
            NSString *threadsArg = arg_value(argc, argv, "--threads");
            uint32_t threads = 128u;
            if (threadsArg) {
                NSString *needle = [name stringByAppendingString:@"="];
                for (NSString *pair in [threadsArg componentsSeparatedByString:@","]) {
                    if ([pair hasPrefix:needle]) {
                        threads = (uint32_t)[[pair substringFromIndex:needle.length] intValue];
                    }
                }
            }
            if (threads > pipeline.maxTotalThreadsPerThreadgroup) {
                fprintf(stderr, "%s: %u threads > max %lu\n", [name UTF8String], threads,
                        (unsigned long)pipeline.maxTotalThreadsPerThreadgroup);
                return 3;
            }
            uint32_t tile = 64u;
            if (tilesArg) {
                NSString *needle = [name stringByAppendingString:@"="];
                for (NSString *pair in [tilesArg componentsSeparatedByString:@","]) {
                    if ([pair hasPrefix:needle]) {
                        tile = (uint32_t)[[pair substringFromIndex:needle.length] intValue];
                    }
                }
            }
            uint32_t rtile = 64u;
            if (rtilesArg) {
                NSString *needle = [name stringByAppendingString:@"="];
                for (NSString *pair in [rtilesArg componentsSeparatedByString:@","]) {
                    if ([pair hasPrefix:needle]) {
                        rtile = (uint32_t)[[pair substringFromIndex:needle.length] intValue];
                    }
                }
            }
            uint32_t btiles = (B + tile - 1u) / tile;
            uint32_t rtiles = (rows + rtile - 1u) / rtile;

            void (^encode)(id<MTLComputeCommandEncoder>) =
                ^(id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:pipeline];
                    [enc setBuffer:sbBuf offset:0 atIndex:0];
                    [enc setBytes:cbPtr length:sizeof(cb) atIndex:1];
                    [enc setBuffer:xBuf offset:0 atIndex:2];
                    [enc setBuffer:oBuf offset:0 atIndex:3];
                    [enc setBytes:&P length:sizeof(P) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(btiles, rtiles, 1)
                        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
                };

            for (int w = 0; w < warmup; w++) {
                id<MTLCommandBuffer> cbBuf = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cbBuf computeCommandEncoder];
                encode(enc);
                [enc endEncoding];
                [cbBuf commit];
                [cbBuf waitUntilCompleted];
            }

            for (int i = 0; i < iters; i++) {
                id<MTLCommandBuffer> cbBuf = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cbBuf computeCommandEncoder];
                for (int r = 0; r < reps; r++) encode(enc);
                [enc endEncoding];
                double t0 = now_ms();
                [cbBuf commit];
                [cbBuf waitUntilCompleted];
                double wall = now_ms() - t0;
                double gpu = (cbBuf.GPUEndTime - cbBuf.GPUStartTime) * 1000.0;
                wallSamples[i] = wall / reps;
                gpuSamples[i] = gpu / reps;
            }

            float *out = (float *)oBuf.contents;
            double maxAbs = 0.0;
            uint64_t diffBits = 0;
            uint64_t compared = 0;
            if (!haveRef) {
                memcpy(refOut, out, validCount * sizeof(float));
                haveRef = YES;
            } else {
                for (size_t i = 0; i < validCount; i++) {
                    uint32_t a = 0, b = 0;
                    memcpy(&a, &refOut[i], 4);
                    memcpy(&b, &out[i], 4);
                    if (a != b) diffBits++;
                    double d = fabs((double)refOut[i] - (double)out[i]);
                    if (d > maxAbs) maxAbs = d;
                    compared++;
                }
            }

            double wallMed = median(wallSamples, iters);
            double gpuMed = median(gpuSamples, iters);
            double wallMin = wallSamples[0], wallMax = wallSamples[0];
            double gpuMin = gpuSamples[0], gpuMax = gpuSamples[0];
            for (int i = 1; i < iters; i++) {
                if (wallSamples[i] < wallMin) wallMin = wallSamples[i];
                if (wallSamples[i] > wallMax) wallMax = wallSamples[i];
                if (gpuSamples[i] < gpuMin) gpuMin = gpuSamples[i];
                if (gpuSamples[i] > gpuMax) gpuMax = gpuSamples[i];
            }
            double tflops = (2.0 * (double)rows * (double)cols * (double)B) / (gpuMed * 1.0e9);
            [results addObject:@{
                @"name": name,
                @"threads": @(threads),
                @"tile": @(tile),
                @"gpuMs": @(gpuMed),
                @"gpuMin": @(gpuMin),
                @"gpuMax": @(gpuMax),
                @"wallMs": @(wallMed),
                @"wallMin": @(wallMin),
                @"wallMax": @(wallMax),
                @"spread": @((gpuMax - gpuMin) / (gpuMed > 0 ? gpuMed : 1.0)),
                @"tflops": @(tflops),
                @"exact": @(diffBits == 0),
                @"diffBits": @(diffBits),
                @"compared": @(compared),
                @"maxAbsDiff": @(maxAbs),
                @"maxThreads": @(pipeline.maxTotalThreadsPerThreadgroup),
                @"execWidth": @(pipeline.threadExecutionWidth)
            }];
        }

        NSDictionary *payload = @{
            @"device": [device name],
            @"rows": @(rows),
            @"cols": @(cols),
            @"nSB": @(nSB),
            @"B": @(B),
            @"stride": @(st),
            @"iters": @(iters),
            @"reps": @(reps),
            @"reference": reference,
            @"kernels": results
        };
        NSData *json = [NSJSONSerialization dataWithJSONObject:payload
                                                       options:NSJSONWritingPrettyPrinted
                                                         error:&error];
        if (json == nil) {
            fprintf(stderr, "json failed: %s\n", [[error description] UTF8String]);
            return 2;
        }
        if (jsonPath) {
            [json writeToFile:jsonPath atomically:YES];
        }
        fwrite(json.bytes, 1, json.length, stdout);
        fputc('\n', stdout);
        free(wallSamples);
        free(gpuSamples);
        free(refOut);
    }
    return 0;
}
