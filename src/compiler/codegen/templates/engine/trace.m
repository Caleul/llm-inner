/*
 * F0-T04 runtime instrumentation.
 *
 * Metal encodes command buffers from the CPU and executes them on the GPU.
 * The wall clock of a generation step is therefore:
 *
 *   wall = host (sampling/PLD/bookkeeping) + encode + commit + wait
 *
 * and the GPU is busy for part of `wait`. When `--trace` is enabled we hook
 * the private MTLCommandBuffer/MTLComputeCommandEncoder classes (trace builds
 * only) to account for every command buffer and count setBuffer/setBytes/
 * dispatchThreadgroups calls. Counters are aggregated per EngineContext.
 */

#include "trace.h"
#include "utils.h"
#import <objc/runtime.h>
#include <string.h>

static EngineTraceDelta *gTrace = NULL;
static int gInstalled = 0;
static double gEncoderStartMs = 0.0;
static double gCommitStartMs = 0.0;
static int gCommitPending = 0;

static IMP gOrigComputeCommandEncoder = NULL;
static IMP gOrigCommit = NULL;
static IMP gOrigWait = NULL;
static IMP gOrigEndEncoding = NULL;
static IMP gOrigSetBuffer = NULL;
static IMP gOrigSetBytes = NULL;
static IMP gOrigSetPipeline = NULL;
static IMP gOrigDispatch = NULL;
static IMP gOrigDispatchIndirect = NULL;

static void trace_swizzle(Class cls, SEL selector, IMP replacement, IMP *original) {
    Method method = class_getInstanceMethod(cls, selector);
    if (!method || !original) {
        fprintf(stderr, "WARN: trace: %s not found on %s\n", sel_getName(selector), class_getName(cls));
        return;
    }
    *original = method_getImplementation(method);
    method_setImplementation(method, replacement);
}

static id trace_compute_command_encoder(id self, SEL _cmd) {
    id encoder = ((id (*)(id, SEL))gOrigComputeCommandEncoder)(self, _cmd);
    gEncoderStartMs = now_ms();
    return encoder;
}

static void trace_end_encoding(id self, SEL _cmd) {
    if (gTrace) {
        double elapsed = now_ms() - gEncoderStartMs;
        if (elapsed > 0.0) {
            gTrace->encodeMs += elapsed;
        }
    }
    gEncoderStartMs = now_ms();
    ((void (*)(id, SEL))gOrigEndEncoding)(self, _cmd);
}

static void trace_set_buffer(id self, SEL _cmd, id buffer, NSUInteger offset, NSUInteger index) {
    if (gTrace) {
        gTrace->setBufferCalls++;
    }
    ((void (*)(id, SEL, id, NSUInteger, NSUInteger))gOrigSetBuffer)(self, _cmd, buffer, offset, index);
}

static void trace_set_bytes(id self, SEL _cmd, const void *bytes, NSUInteger length, NSUInteger index) {
    if (gTrace) {
        gTrace->setBytesCalls++;
    }
    ((void (*)(id, SEL, const void *, NSUInteger, NSUInteger))gOrigSetBytes)(self, _cmd, bytes, length, index);
}

static void trace_set_pipeline(id self, SEL _cmd, id pipeline) {
    if (gTrace) {
        gTrace->pipelineCalls++;
    }
    ((void (*)(id, SEL, id))gOrigSetPipeline)(self, _cmd, pipeline);
}

static void trace_dispatch(id self, SEL _cmd, MTLSize groups, MTLSize threads) {
    if (gTrace) {
        gTrace->dispatches++;
    }
    ((void (*)(id, SEL, MTLSize, MTLSize))gOrigDispatch)(self, _cmd, groups, threads);
}

static void trace_dispatch_indirect(id self, SEL _cmd, id buffer, NSUInteger offset, MTLSize threads) {
    if (gTrace) {
        gTrace->dispatches++;
    }
    ((void (*)(id, SEL, id, NSUInteger, MTLSize))gOrigDispatchIndirect)(self, _cmd, buffer, offset, threads);
}

static void trace_commit(id self, SEL _cmd) {
    double start = now_ms();
    ((void (*)(id, SEL))gOrigCommit)(self, _cmd);
    double end = now_ms();
    if (gTrace) {
        gTrace->commitMs += end - start;
        gTrace->commandBuffers++;
    }
    gCommitStartMs = end;
    gCommitPending = 1;
}

static void trace_wait(id self, SEL _cmd) {
    double start = now_ms();
    ((void (*)(id, SEL))gOrigWait)(self, _cmd);
    double end = now_ms();
    if (gTrace) {
        gTrace->waitMs += end - start;
        if (gCommitPending) {
            gTrace->cbWallMs += end - gCommitStartMs;
            gCommitPending = 0;
        }
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)self;
        double gpuStart = [cb GPUStartTime];
        double gpuEnd = [cb GPUEndTime];
        if (gpuStart > 0.0 && gpuEnd >= gpuStart) {
            gTrace->gpuMs += (gpuEnd - gpuStart) * 1000.0;
        }
    }
}

void engine_trace_install(EngineContext *ctx) {
    if (!ctx || !ctx->queue) {
        return;
    }
    memset(&ctx->state->trace, 0, sizeof(ctx->state->trace));
    if (!gInstalled) {
        id<MTLCommandBuffer> probeCb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> probeEnc = [probeCb computeCommandEncoder];
        Class cbClass = object_getClass(probeCb);
        Class encClass = object_getClass(probeEnc);
        [probeEnc endEncoding];
        trace_swizzle(cbClass, @selector(computeCommandEncoder), (IMP)trace_compute_command_encoder,
                      &gOrigComputeCommandEncoder);
        trace_swizzle(cbClass, @selector(commit), (IMP)trace_commit, &gOrigCommit);
        trace_swizzle(cbClass, @selector(waitUntilCompleted), (IMP)trace_wait, &gOrigWait);
        trace_swizzle(encClass, @selector(endEncoding), (IMP)trace_end_encoding, &gOrigEndEncoding);
        trace_swizzle(encClass, @selector(setBuffer:offset:atIndex:), (IMP)trace_set_buffer, &gOrigSetBuffer);
        trace_swizzle(encClass, @selector(setBytes:length:atIndex:), (IMP)trace_set_bytes, &gOrigSetBytes);
        trace_swizzle(encClass, @selector(setComputePipelineState:), (IMP)trace_set_pipeline,
                      &gOrigSetPipeline);
        trace_swizzle(encClass, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)trace_dispatch,
                      &gOrigDispatch);
        trace_swizzle(
            encClass,
            @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),
            (IMP)trace_dispatch_indirect, &gOrigDispatchIndirect);
        gInstalled = 1;
    }
    gTrace = &ctx->state->trace;
    gCommitPending = 0;
    gEncoderStartMs = now_ms();
}

void engine_trace_reset(EngineContext *ctx) {
    if (!ctx) {
        return;
    }
    memset(&ctx->state->trace, 0, sizeof(ctx->state->trace));
    gCommitPending = 0;
    gEncoderStartMs = now_ms();
}

void engine_trace_snapshot(EngineContext *ctx, EngineTraceDelta *out) {
    if (!ctx || !out) {
        return;
    }
    *out = ctx->state->trace;
}
