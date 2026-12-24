#pragma once

// GPU-side residency of routed MoE experts (expert RAM offload).
//
// Every routed expert is one contiguous blob [gate | up | down] that lives in exactly one
// place: a slot of the VRAM arena or a slot of the pinned host arena. The decode MoE calls
// expert_cache_resolve() between the router and the expert kernels: experts that are about
// to run and sit in host RAM trade places with the least recently used VRAM experts of the
// same size, in any layer. Everything runs on the GPU inside the captured graph.
//
// The per-expert tables the MoE kernels index by expert id always name the current place of
// each blob, and those kernels can read either arena. Residency therefore only changes speed,
// never results: an expert that gets no slot is read over PCIe, and so are the host-resident
// experts of a prefill chunk (which would otherwise flush the experts decode is using).

#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwen4 {

// Set in the .y of a per-expert table entry when its .x offset is relative to the host arena.
inline constexpr uint32_t kExpertHostBit = 1u << 8;
inline constexpr uint32_t kExpertBitsMask = 0xffu;

inline constexpr int kExpertCacheMaxAssign = 32;        // 4 rows x top-8 of one decode call
inline constexpr uint32_t kExpertChunkU32 = 1024;       // unit of the swap kernel; blobs are multiples
inline constexpr int kExpertCacheCtlWords = 2;          // swaps, swap chunks
inline constexpr int kExpertCacheStatWords = 4;         // hits, misses, swaps, resolves

struct ExpertSwap {
    uint32_t host_off;     // u32 words into the host arena
    uint32_t vram_off;     // u32 words into the VRAM arena
    uint32_t first_chunk;  // chunks of the swaps before this one
    uint32_t pad;
};

struct ExpertCacheArgs {
    uint32_t* vram = nullptr;               // arena bases (device-visible)
    uint32_t* host = nullptr;
    // [layers * experts] {u32 word offset into the arena, bpw code | kExpertHostBit}
    uint2* gate_meta = nullptr;
    uint2* up_meta = nullptr;
    uint2* down_meta = nullptr;
    int32_t* expert_slot = nullptr;         // [layers * experts] VRAM slot, -1 = host RAM
    const int32_t* expert_class = nullptr;  // [layers * experts] size class
    int32_t* slot_expert = nullptr;         // [slots]
    unsigned long long* epoch = nullptr;    // number of resolves so far (64 bits: 32 wrap after days of decoding)
    unsigned long long* slot_epoch = nullptr;  // [slots] last resolve that used the slot
    const int32_t* class_begin = nullptr;   // [classes + 1] slots are sorted by class
    const uint32_t* class_u32 = nullptr;    // [classes] blob size
    uint32_t* ctl = nullptr;                // [kExpertCacheCtlWords]
    ExpertSwap* swaps = nullptr;            // [kExpertCacheMaxAssign]
    unsigned long long* stats = nullptr;    // [kExpertCacheStatWords]
    int experts_per_layer = 0;
};

// Makes the experts in topk_ids[0 .. count) of `layer` resident. count <= kExpertCacheMaxAssign.
void expert_cache_resolve(const ExpertCacheArgs& args, int layer, const int32_t* topk_ids, int count,
                          hipStream_t stream);

}  // namespace qwen4
