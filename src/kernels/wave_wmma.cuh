#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace qwen4 {

// Narrow prefill projections have too few 64x64 workgroups to fill gfx1201.
// One Wave32 owns 16 rows by 16 or 32 columns. Read aligned eight-half
// fragments straight into registers, keeping the original K accumulation order.
// Callers supply a whole number of column tiles and launch 32 threads per block.
template <int K, int N_TILES, class LoadWeight, class Store>
__device__ __forceinline__ void wave_wmma_project(
    const __half* x, int M, LoadWeight load_weight, Store store)
{
    using Half8 = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float __attribute__((ext_vector_type(8)));
    const int row = threadIdx.x & 15;
    const int half_tile = (threadIdx.x >> 4) * 8;
    const int m0 = blockIdx.y * 16;
    const int n0 = blockIdx.x * (16 * N_TILES) + row;
    // Rows of the final partial tile are masked on store.
    const auto* in = x + min(m0 + row, M - 1) * K + half_tile;
    Float8 acc[N_TILES] = {};
    #pragma unroll 16
    for (int k = 0; k < K; k += 16) {
        const auto a = __builtin_bit_cast(Half8, *reinterpret_cast<const uint4*>(in + k));
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j) {
            const auto b = __builtin_bit_cast(Half8, load_weight(n0 + j * 16, k + half_tile));
            acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < N_TILES; ++j) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + half_tile + e;
            if (m < M) store(m, n0 + j * 16, acc[j][e]);
        }
    }
}

}  // namespace qwen4
