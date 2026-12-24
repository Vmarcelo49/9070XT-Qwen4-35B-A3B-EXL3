#include "kernels/expert_cache.hpp"

#include "core/hip_utils.hpp"

#include <stdexcept>

namespace qwen4 {

namespace {

constexpr int kThreads = 256;
constexpr int kSwapBlocks = 512;

static_assert(kExpertChunkU32 == kThreads * 4, "one uint4 per thread and chunk");

// One workgroup: marks the resident experts as used, then gives every absent one the slot of
// the least recently used expert of its size. Slots used by this call are never taken.
__global__ __launch_bounds__(kThreads)
void expert_cache_plan_kernel(ExpertCacheArgs a, int layer, const int32_t* __restrict__ topk_ids, int count)
{
    __shared__ int s_id[kExpertCacheMaxAssign];
    __shared__ int s_miss[kExpertCacheMaxAssign];
    __shared__ int s_num_miss;
    __shared__ int s_hits;
    __shared__ unsigned long long s_epoch;
    __shared__ unsigned long long s_best;
    const int tid = threadIdx.x;

    if (tid == 0) {
        s_epoch = *a.epoch + 1ull;
        *a.epoch = s_epoch;
        s_num_miss = 0;
        s_hits = 0;
    }
    if (tid < count) s_id[tid] = layer * a.experts_per_layer + topk_ids[tid];
    __syncthreads();
    const unsigned long long epoch = s_epoch;

    if (tid < count) {
        const int id = s_id[tid];
        bool first = true;
        for (int j = 0; j < tid; ++j) first &= s_id[j] != id;
        if (first) {
            const int slot = a.expert_slot[id];
            if (slot >= 0) {
                __scoped_atomic_store_n(&a.slot_epoch[slot], epoch, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                atomicAdd(&s_hits, 1);
            } else {
                s_miss[atomicAdd(&s_num_miss, 1)] = id;
            }
        }
    }
    __syncthreads();

    const int misses = s_num_miss;
    uint32_t swaps = 0u;   // thread 0 only
    uint32_t chunks = 0u;  // thread 0 only
    for (int i = 0; i < misses; ++i) {
        if (tid == 0) s_best = 0ull;
        __syncthreads();
        const int id = s_miss[i];
        const int cls = a.expert_class[id];
        const int end = a.class_begin[cls + 1];
        unsigned long long best = 0ull;
        for (int s = a.class_begin[cls] + tid; s < end; s += kThreads) {
            const unsigned long long age = epoch -
                __scoped_atomic_load_n(&a.slot_epoch[s], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            if (age == 0ull) continue;
            const unsigned long long key = ((age < 0xffffffffull ? age : 0xffffffffull) << 32) | static_cast<uint32_t>(s);
            best = key > best ? key : best;
        }
        if (best != 0ull) atomicMax(&s_best, best);
        __syncthreads();

        if (tid == 0 && s_best != 0ull) {
            const int slot = static_cast<int>(static_cast<uint32_t>(s_best));
            const int victim = a.slot_expert[slot];
            const uint32_t host_off = a.gate_meta[id].x;
            const uint32_t vram_off = a.gate_meta[victim].x;
            auto move = [&](int e, uint32_t from, uint32_t to, uint32_t flag) {
                uint2* const tables[3] = {a.gate_meta, a.up_meta, a.down_meta};
                for (uint2* t : tables) {
                    const uint2 m = t[e];
                    t[e] = make_uint2(m.x - from + to, (m.y & kExpertBitsMask) | flag);
                }
            };
            move(id, host_off, vram_off, 0u);
            move(victim, vram_off, host_off, kExpertHostBit);
            a.slot_expert[slot] = id;
            a.expert_slot[victim] = -1;
            a.expert_slot[id] = slot;
            __scoped_atomic_store_n(&a.slot_epoch[slot], epoch, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            a.swaps[swaps++] = ExpertSwap{host_off, vram_off, chunks, 0u};
            chunks += a.class_u32[cls] / kExpertChunkU32;
        }
        __syncthreads();
    }

    if (tid == 0) {
        a.ctl[0] = swaps;
        a.ctl[1] = chunks;
        a.stats[0] += static_cast<unsigned long long>(s_hits);
        a.stats[1] += static_cast<unsigned long long>(misses);
        a.stats[2] += swaps;
        a.stats[3] += 1ull;
    }
}

// Exchanges the queued blobs between the two arenas in place, one 4 KiB chunk per workgroup step.
__global__ __launch_bounds__(kThreads)
void expert_cache_swap_kernel(ExpertCacheArgs a)
{
    const uint32_t swaps = a.ctl[0];
    const uint32_t chunks = a.ctl[1];
    for (uint32_t c = blockIdx.x; c < chunks; c += gridDim.x) {
        uint32_t k = 0u;
        while (k + 1u < swaps && a.swaps[k + 1u].first_chunk <= c) ++k;
        const ExpertSwap sw = a.swaps[k];
        const size_t off = static_cast<size_t>(c - sw.first_chunk) * kExpertChunkU32 + threadIdx.x * 4u;
        uint4* host = reinterpret_cast<uint4*>(a.host + sw.host_off + off);
        uint4* vram = reinterpret_cast<uint4*>(a.vram + sw.vram_off + off);
        const uint4 in = *host;
        const uint4 out = *vram;
        *vram = in;
        *host = out;
    }
}

}  // namespace

void expert_cache_resolve(const ExpertCacheArgs& args, int layer, const int32_t* topk_ids, int count,
                          hipStream_t stream)
{
    if (count <= 0) return;
    if (count > kExpertCacheMaxAssign) {
        throw std::invalid_argument("expert_cache_resolve: too many routed experts in one call");
    }
    expert_cache_plan_kernel<<<dim3(1), dim3(kThreads), 0, stream>>>(args, layer, topk_ids, count);
    HIP_CHECK(hipGetLastError());
    expert_cache_swap_kernel<<<dim3(kSwapBlocks), dim3(kThreads), 0, stream>>>(args);
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
