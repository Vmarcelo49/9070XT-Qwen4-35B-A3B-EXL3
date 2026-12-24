#pragma once

// Routed MoE experts split between VRAM and pinned host RAM (--expert-ram-mib).
//
// Owns both arenas and the tables described in kernels/expert_cache.hpp. Each expert is stored
// once, so N MiB in host RAM free N MiB of VRAM. Usage: init() with the shape of every expert,
// load() each one, finish(), then attach() to point a layer's descriptor at the tables.

#include "kernels/expert_cache.hpp"
#include "kernels/moe_grouped.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

struct ExpertShape {
    uint32_t gate_u32 = 0;  // packed trellis words of gate_proj, and of up_proj
    uint32_t down_u32 = 0;
    int gate_bpw = 0;       // EXL3 bpw codes
    int down_bpw = 0;
    uint32_t blob_u32() const { return 2 * gate_u32 + down_u32; }
};

class ExpertStore {
public:
    ExpertStore() = default;
    ~ExpertStore();
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // shapes: [layers * experts]. About host_bytes of experts go to host RAM (all but one per size
    // at most). The store stays disabled when that rounds to none. Throws when they do not fit in the
    // available host RAM next to pending_host_bytes, which the caller is still going to allocate.
    void init(int layers, int experts, std::vector<ExpertShape> shapes, size_t host_bytes,
              size_t pending_host_bytes = 0);
    void load(int layer, int expert, const void* gate, const void* up, const void* down);
    void finish();
    void release();

    bool enabled() const { return args_.vram != nullptr; }
    void attach(int layer, MoeLayerExl3Gpu& moe) const;
    const ExpertCacheArgs& args() const { return args_; }
    size_t host_bytes() const { return host_u32_ * 4; }
    size_t vram_bytes() const { return vram_u32_ * 4; }

    // Counters since the last call (hits, misses, swaps, resolves), after waiting for `stream`.
    void take_stats(hipStream_t stream, unsigned long long (&out)[kExpertCacheStatWords]);
    void print_stats(hipStream_t stream);

private:
    std::vector<ExpertShape> shapes_;
    std::vector<uint32_t> offset_;   // initial word offset of each blob in its arena
    std::vector<int32_t> slot_;      // initial VRAM slot, -1 = host
    int layers_ = 0;
    int experts_ = 0;
    size_t vram_u32_ = 0;
    size_t host_u32_ = 0;
    void* host_alloc_ = nullptr;     // pointer returned by hipHostMalloc
    uint8_t* tables_ = nullptr;      // VRAM block with every table of args_
    uint8_t* staging_ = nullptr;     // pinned, only while loading
    size_t staged_ = 0;
    hipStream_t load_stream_ = nullptr;
    ExpertCacheArgs args_{};
};

}  // namespace qwen4
