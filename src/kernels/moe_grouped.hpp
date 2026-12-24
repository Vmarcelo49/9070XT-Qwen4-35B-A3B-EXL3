#pragma once

#include "core/prefill.hpp"

#include "kernels/exl3_codebook.cuh"
#include "kernels/expert_cache.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace qwen4 {

// Contiguous per-layer MoE EXL3 weight descriptor for Qwen4-35B-A3B:
//   - 256 routed experts packed contiguously by expert_id:
//       gate_proj: 2 bpw, [256, K/16, I/16, 16*2]
//       up_proj:   2 bpw, [256, K/16, I/16, 16*2]
//       down_proj: 4 bpw (or 3 bpw for MTP), [256, I/16, K/16, 16*down_bpw]
//   - 1 shared expert at 6 bpw (gate/up/down)
//   - router_weight: [256, K] FP16
//   - shared_gate_weight: [K] FP16 (sigmoid(dot(x, w)))
struct MoeLayerExl3Gpu {
    // Router & shared gate
    const __half* router_weight = nullptr;       // [num_experts, K]
    const __half* shared_gate_weight = nullptr;  // [K]

    // Contiguous routed expert slabs (indexed by expert_id * stride)
    const uint16_t* gate_trellis = nullptr;
    const __half* gate_suh = nullptr;            // [num_experts, K]
    const __half* gate_svh = nullptr;            // [num_experts, I]

    const uint16_t* up_trellis = nullptr;
    const __half* up_suh = nullptr;              // [num_experts, K]
    const __half* up_svh = nullptr;              // [num_experts, I]

    const uint16_t* down_trellis = nullptr;
    const __half* down_suh = nullptr;            // [num_experts, I]
    const __half* down_svh = nullptr;            // [num_experts, K]

    // Shared expert (6 bpw)
    const uint16_t* shared_gate_trellis = nullptr;
    const __half* shared_gate_suh = nullptr;     // [K]
    const __half* shared_gate_svh = nullptr;     // [I]

    const uint16_t* shared_up_trellis = nullptr;
    const __half* shared_up_suh = nullptr;       // [K]
    const __half* shared_up_svh = nullptr;       // [I]

    const uint16_t* shared_down_trellis = nullptr;
    const __half* shared_down_suh = nullptr;     // [I]
    const __half* shared_down_svh = nullptr;     // [K]

    int K = 2048;
    int I = 512;
    int num_experts = 256;
    int top_k = 8;
    int gate_bpw = 2;                            // 2, 25 (2.5), 3, or 4 (per-layer dynamic EXL3 bpw)
    int up_bpw = 2;                              // 2, 25 (2.5), 3, or 4 (matches gate_bpw)
    int down_bpw = 4;                            // 2, 25 (2.5), 3, or 4 (per-layer dynamic EXL3 bpw)
    int shared_bpw = 6;                          // 4, 5, or 6 (shared expert EXL3 bpw)
    Exl3Codebook codebook = Exl3Codebook::Mcg;

    // Per-expert {u32 word offset into the projection slab, bpw code} for checkpoints whose experts
    // use different bit widths (e.g. EXL3-KFC). gate and up share one table: their bits and packed
    // sizes match per expert. Set by the loader for every layer; uniform layers keep using the
    // compile-time stride above unless their bit combination has no uniform kernel instance.
    // Bit 8 of .y (kExpertHostBit) selects host_trellis as the base instead of the projection slab.
    const uint2* gu_meta = nullptr;              // [num_experts]
    const uint2* up_meta = nullptr;              // [num_experts], same table as gu_meta unless offloaded
    const uint2* down_meta = nullptr;            // [num_experts]
    bool mixed = false;                          // some experts differ in gate/up or down bpw

    // Expert RAM offload (model/expert_store.hpp): base of the experts in pinned host RAM, and the
    // cache that the decode path resolves before running the experts. Null when all are in VRAM.
    const uint16_t* host_trellis = nullptr;
    const ExpertCacheArgs* cache = nullptr;      // host pointer, not for kernels
    int cache_layer = 0;
};

// bpw code (in gate_bpw/down_bpw template parameters) for the per-expert table path.
inline constexpr int kExl3BpwMixed = -1;

// Bit widths the routed-expert kernels can decode. 2.5, 3.5 and 5 bpw need the mul1 codebook,
// and 5 bpw exists for down_proj only.
constexpr bool moe_routed_bpw_supported(int bpw, Exl3Codebook codebook, bool down) {
    if (bpw == 2 || bpw == 3 || bpw == 4) return true;
    return codebook == Exl3Codebook::Mul1 &&
           (bpw == kExl3Bpw2_5 || bpw == kExl3Bpw3_5 || (down && bpw == 5));
}

// Scratch workspace for decode MoE (tiny: ~80 KiB, stays 100% in L2 / Infinity Cache).
struct MoeDecodeScratch {
    float* router_logits = nullptr;    // [M, 256] FP32 (1 KiB, L2 resident)
    int32_t* topk_ids = nullptr;       // [M, 8]
    float* topk_weights = nullptr;     // [M, 8]
    float* shared_gate = nullptr;      // [M]
    __half* inter_rot = nullptr;       // [M, 9, I] (post-SiLU, pre-rotated for down_proj)
    float* down_partials = nullptr;    // [M, 9, K] FP32 (72 KiB, 100% L2 resident)
};

// Fused decode MoE (M=1 fast path):
void moe_decode_exl3_forward(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,                 // [K] FP16
    __half* d_y,                       // [K] FP16
    MoeDecodeScratch& scratch,
    hipStream_t stream = nullptr);

// Batched decode MoE for M in [1..4] (MTP speculative verification):
//   d_x: [M, K], d_y: [M, K]; scratch buffers sized for M tokens.
void moe_decode_exl3_batch(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,                 // [M, K] FP16
    __half* d_y,                       // [M, K] FP16
    MoeDecodeScratch& scratch,
    int M,
    hipStream_t stream = nullptr);

struct alignas(16) MoeExpertTile {
    int32_t expert_id;
    int32_t start_idx;
    int32_t count;
    int32_t pad;
};

// Scratch workspace for Expert-Grouped RDNA 4 (gfx1201) WMMA Prefill MoE.
struct MoePrefillScratch {
    static constexpr int kMaxPrefillM = kPrefillRows;
    static constexpr int kMaxAssign   = kMaxPrefillM * 8;
    static constexpr int kMaxTiles    = 256 + (kMaxAssign / 16);

    float* router_logits = nullptr;       // [kMaxPrefillM, 256]
    int32_t* topk_ids = nullptr;          // [kMaxPrefillM, 8]
    float* topk_weights = nullptr;        // [kMaxPrefillM, 8]
    float* shared_gate = nullptr;         // [kMaxPrefillM]
    int32_t* expert_counts = nullptr;     // [256]
    int32_t* num_tiles = nullptr;         // [1]
    MoeExpertTile* tiles = nullptr;       // [kMaxTiles]
    int32_t* sorted_tok_slot = nullptr;   // [kMaxAssign]
    int32_t* inv_pos = nullptr;           // [kMaxAssign]
    __half* sorted_buf_a = nullptr;       // [kMaxAssign, 2048] (gate_in, then aliased for down_out_rot)
    __half* sorted_buf_b = nullptr;       // [kMaxAssign, 2048] (up_in, then aliased for inter_rot)
    __half* sorted_gate_out = nullptr;    // [kMaxAssign, 512]
    __half* sorted_up_out = nullptr;      // [kMaxAssign, 512]
    __half* shared_x_rot = nullptr;       // [kMaxPrefillM, 2048]
    __half* shared_y_rot = nullptr;       // [kMaxPrefillM, 2048]
    __half* shared_gate_out = nullptr;    // [kMaxPrefillM, 512]
    __half* shared_up_out = nullptr;      // [kMaxPrefillM, 512]
    __half* shared_down_out = nullptr;    // [kMaxPrefillM, 2048]
};

// Grouped WMMA prefill for M in [1..kMaxPrefillM]. Each expert reuses decoded
// weights across 16, 32 or 64 routed rows per tile depending on batch size.
void moe_prefill_wmma_exl3(
    const MoeLayerExl3Gpu& layer,
    const __half* d_x,                 // [M, K] FP16
    __half* d_y,                       // [M, K] FP16
    MoePrefillScratch& scratch,
    int M,
    hipStream_t stream = nullptr);

}  // namespace qwen4
