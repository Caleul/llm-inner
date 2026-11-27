/* Syntax-only CUDA runtime stubs for clang --cuda-host-only static checks (F7-T04).
 * These are NOT a CUDA runtime and cannot run kernels. */
#pragma once
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__
#define __constant__ static
#define __forceinline__ inline
#define __align__(n) __attribute__((aligned(n)))
#define __syncwarp(...) ((void)0)
#define expf __builtin_expf
#define cosf __builtin_cosf
#define sinf __builtin_sinf
#define logf __builtin_logf
#define powf __builtin_powf
#define fmaf __builtin_fmaf
#define sqrtf __builtin_sqrtf
#define fabsf __builtin_fabsf
#define fmaxf __builtin_fmaxf
#define fminf __builtin_fminf
#define floorf __builtin_floorf
#define ceilf __builtin_ceilf
#define log1pf __builtin_log1pf

struct uint2 { unsigned x, y; };
struct uint3 { unsigned x, y, z; };
struct uint4 { unsigned x, y, z, w; };
struct int4 { int x, y, z, w; };
struct float4 { float x, y, z, w; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
static uint3 threadIdx, blockIdx, blockDim, gridDim;
typedef int cudaError_t;
typedef void *cudaStream_t;
typedef struct { int x; } cudaEvent_t;
static const cudaError_t cudaSuccess = 0;
static const int cudaMemcpyHostToDevice = 1;
static const int cudaMemcpyDeviceToHost = 2;
static const int cudaMemcpyDeviceToDevice = 3;
static const int cudaFuncAttributeMaxDynamicSharedMemorySize = 8;

static inline cudaError_t cudaConfigureCall(dim3, dim3, unsigned long = 0, cudaStream_t = 0) { return 0; }
static inline cudaError_t cudaSetupArgument(const void *, unsigned long, unsigned long) { return 0; }
static inline cudaError_t cudaLaunch(const void *) { return 0; }
template <typename T> static inline cudaError_t cudaMalloc(T **p, size_t n) { *p = (T *)n; return 0; }
static inline cudaError_t cudaFree(void *) { return 0; }
static inline cudaError_t cudaMemcpy(void *, const void *, size_t, int) { return 0; }
static inline cudaError_t cudaMemcpyAsync(void *, const void *, size_t, int, cudaStream_t = 0) { return 0; }
static inline cudaError_t cudaMemset(void *, int, size_t) { return 0; }
static inline cudaError_t cudaDeviceSynchronize() { return 0; }
static inline cudaError_t cudaGetDeviceCount(int *n) { *n = 1; return 0; }
static inline cudaError_t cudaGetLastError() { return 0; }
static inline const char *cudaGetErrorString(cudaError_t) { return "stub"; }
static inline cudaError_t cudaEventCreate(cudaEvent_t *e) { *e = cudaEvent_t{0}; return 0; }
static inline cudaError_t cudaEventDestroy(cudaEvent_t) { return 0; }
static inline cudaError_t cudaEventRecord(cudaEvent_t) { return 0; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
static inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t, cudaEvent_t) { *ms = 1.0f; return 0; }
template <typename F> static inline cudaError_t cudaFuncSetAttribute(F, int, int) { return 0; }
static inline void __syncthreads() {}
template <typename T> __device__ static inline T __shfl_down_sync(unsigned, T v, int) { return v; }
template <typename T> __device__ static inline T __shfl_sync(unsigned, T v, int) { return v; }
__device__ static inline float rsqrtf(float x) { return 1.0f / __builtin_sqrtf(x); }
__device__ static inline float atomicAdd(float *p, float v) { float o = *p; *p += v; return o; }
__device__ static inline int atomicAdd(int *p, int v) { int o = *p; *p += v; return o; }
