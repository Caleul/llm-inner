/* Syntax-only half stubs (F7-T04); see README.md. */
#pragma once
#ifndef __device__
#define __device__ __attribute__((device))
#endif
struct __half { unsigned short x; };
typedef __half half;
struct float2 { float x, y; };
struct __half2 { __half x, y; };
__device__ static inline float __half2float(__half h) { return (float)h.x; }
__device__ static inline __half __float2half(float f) { __half h{(unsigned short)(int)f}; return h; }
__device__ static inline float2 __half22float2(__half2 h) {
    return float2{__half2float(h.x), __half2float(h.y)};
}
