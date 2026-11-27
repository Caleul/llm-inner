/* Syntax-only WMMA stubs (F7-T04); see README.md. */
#pragma once
namespace nvcuda {
namespace wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum store_layout { mem_row_major, mem_col_major };
template <typename Use, int M, int N, int K, typename T, typename L = row_major>
struct fragment { T x[M * N]; };
template <typename F, typename V>
__device__ static inline void fill_fragment(F &f, V v) {
    for (int i = 0; i < 16; i++) f.x[i] = v;
}
template <typename F, typename T>
__device__ static inline void load_matrix_sync(F &, const T *, int) {}
template <typename F, typename T, typename L>
__device__ static inline void load_matrix_sync(F &, const T *, int, L) {}
template <typename T, typename F>
__device__ static inline void store_matrix_sync(T *, const F &, int, store_layout) {}
template <typename Acc, typename FA, typename FB>
__device__ static inline void mma_sync(Acc &, const FA &, const FB &, const Acc &) {}
}  // namespace wmma
}  // namespace nvcuda
namespace wmma = nvcuda::wmma;
