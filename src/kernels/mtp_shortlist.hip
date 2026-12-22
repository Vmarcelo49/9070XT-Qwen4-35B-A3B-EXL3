#include "kernels/mtp_shortlist.hpp"
#include "core/hip_utils.hpp"

#include <cfloat>
#include <rocprim/block/block_radix_sort.hpp>

namespace qwen4 {
namespace {

using Scratch = MtpShortlist::Scratch;

// Transpose the sign bits within each word so one shift and mask extracts
// four successive input channels in the byte lanes of a gfx12 dot4.
__global__ void pack_signs(const __half* __restrict__ rotated, int n, uint32_t* __restrict__ out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    uint32_t bits = 0;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        const uint32_t positive = __half2float(rotated[k * n + col]) >= 0.0f;
        bits |= positive << ((k & 3) * 8 + (k >> 2));
    }
    out[col] = bits;
}

__global__ void quantize_input(Scratch* scratch) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;
    float v[4];
    float peak = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __half2float(scratch->rotated[t * 4 + j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    __shared__ float peaks[16];
    __shared__ int sums[16];
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d));
    if (lane == 0) peaks[wave] = peak;
    __syncthreads();
    peak = peaks[lane & 15];
    for (int d = 8; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d));
    const float scale = 127.0f / fmaxf(peak, 1e-10f);
    uint32_t packed = 0;
    int sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = __float2int_rn(v[j] * scale);
        packed |= (static_cast<uint32_t>(q) & 255u) << (8 * j);
        sum += q;
    }
    scratch->x[t] = packed;
    for (int d = 16; d; d >>= 1) sum += __shfl_xor(sum, d);
    if (lane == 0) sums[wave] = sum;
    __syncthreads();
    if (wave == 0) {
        sum = sums[lane & 15];
        for (int d = 8; d; d >>= 1) sum += __shfl_xor(sum, d);
        if (lane == 0) scratch->sum = sum;
    }
}

// One WG per 128-token WHT block. The activations are uniform across
// lanes, while the weight reads cover consecutive columns. The common
// input scale drops out of the ranking.
__global__ __launch_bounds__(128)
void score_blocks(const uint32_t* __restrict__ signs, const __half* __restrict__ svh,
                  int n, Scratch* scratch, __half* __restrict__ logits) {
    const int col = blockIdx.x * 128 + threadIdx.x;
    logits[col] = __float2half(-INFINITY);
    int acc = 0;
    #pragma unroll 4
    for (int w = 0; w < MtpShortlist::kWords; ++w) {
        const uint32_t bits = signs[w * n + col];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = __builtin_amdgcn_sudot4(false, (bits >> i) & 0x01010101u,
                                          true, scratch->x[w * 8 + i], acc, false);
        }
    }
    // Convert the dot product with {0,1} back to {-1,+1}.
    float score = (2 * acc - scratch->sum) * __half2float(svh[col]);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    __shared__ float maxima[4];
    for (int d = 16; d; d >>= 1) score = fmaxf(score, __shfl_xor(score, d));
    if (lane == 0) maxima[wave] = score;
    __syncthreads();
    if (threadIdx.x == 0) {
        scratch->scores[blockIdx.x] = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3]));
    }
}

__global__ void select_blocks(Scratch* scratch, int n, int count) {
    using Sort = rocprim::block_radix_sort<float, 256, 8, int32_t>;
    __shared__ Sort::storage_type storage;
    float scores[8];
    int32_t ids[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x * 8 + j;
        ids[j] = i;
        scores[j] = i < n ? fmaxf(-FLT_MAX, scratch->scores[i]) : -INFINITY;
    }
    Sort().sort_desc(scores, ids, storage);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = threadIdx.x * 8 + j;
        if (i < count) scratch->selected[i] = ids[j];
    }
}

}  // namespace

bool MtpShortlist::supports(const Exl3LinearGpu& head) {
    return head.K == kHidden && head.N > 0 && head.N % 128 == 0 && head.N / 128 <= kMaxBlocks &&
           (head.bpw == 6 || head.bpw == 8) && head.codebook == Exl3Codebook::Mul1;
}

void MtpShortlist::build(const Exl3LinearGpu& head, __half* weights, __half* rotated,
                         hipStream_t stream) const {
    if (!supports(head) || blocks <= 0 || blocks > head.N / 128) {
        throw std::invalid_argument("Invalid MTP shortlist geometry");
    }
    // H(x * suh) @ W @ H * svh. Fold only the output transform into W.
    const size_t slab = (kBuildRows / 16) * (head.N / 16) * exl3_tile_u16(head.bpw);
    for (int i = 0; i < kWords; ++i) {
        exl3_reconstruct_mcg(head.trellis + i * slab, weights, kBuildRows, head.N,
                              head.bpw, stream, head.codebook);
        wht_128_fp16(weights, rotated, nullptr, nullptr, kBuildRows, head.N, stream);
        pack_signs<<<(head.N + 255) / 256, 256, 0, stream>>>(rotated, head.N, signs + i * head.N);
        HIP_CHECK(hipGetLastError());
    }
}

void MtpShortlist::project(const Exl3LinearGpu& head, const __half* x, __half* logits,
                           hipStream_t stream) const {
    wht_128_fp16(x, scratch->rotated, head.suh, nullptr, 1, head.K, stream);
    quantize_input<<<1, 512, 0, stream>>>(scratch);
    score_blocks<<<head.N / 128, 128, 0, stream>>>(signs, head.svh, head.N, scratch, logits);
    select_blocks<<<1, 256, 0, stream>>>(scratch, head.N / 128, blocks);
    HIP_CHECK(hipGetLastError());
    exl3_gemv_selected_blocks(head, x, logits, scratch->selected, blocks, stream);
}

}  // namespace qwen4
