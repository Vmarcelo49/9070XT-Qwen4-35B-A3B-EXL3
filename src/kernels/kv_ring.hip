#include "kernels/kv_ring.hpp"

#include "core/hip_utils.hpp"

#include <algorithm>

namespace qwen4 {

namespace {

constexpr int kPlanThreads = 256;
constexpr int kFillThreads = 256;
constexpr int kFillBlocks  = 64;   // pages copied concurrently on a cold ring

// Records one logical page that the attention kernel will read in this call.
// A resident page pins its slot for this epoch and sets its reference bit; an absent
// page is queued once (page_slot -1 -> -2) for the single-thread slot assignment.
__device__ __forceinline__ void kv_ring_note_page(
    const KvRingLayerArgs& a, int page, uint32_t epoch,
    uint32_t* s_hits, uint32_t* s_queued)
{
    if (page < 0 || page >= a.max_pages) return;
    int slot = __hip_atomic_load(&a.page_slot[page], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (slot == -1) {
        slot = atomicCAS(&a.page_slot[page], -1, -2);
        if (slot == -1) {
            const uint32_t i = atomicAdd(s_queued, 1u);
            if (i < static_cast<uint32_t>(a.capacity)) {
                a.miss_page[i] = page;
            } else {
                // Cannot happen: capacity covers every page one call can reference.
                // Leave the page absent rather than queued forever; counted as unresolved.
                __hip_atomic_store(&a.page_slot[page], -1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
            return;
        }
    }
    if (slot >= 0) {
        a.slot_ref[slot] = 1u;
        if (atomicExch(&a.slot_epoch[slot], epoch) != epoch) atomicAdd(s_hits, 1u);
    }
    // slot == -2: another thread already queued this page.
}

// One workgroup: drop stale copies, collect the selected pages, assign slots to misses.
__global__ __launch_bounds__(kPlanThreads)
void kv_ring_plan_kernel(
    KvRingLayerArgs a,
    const int32_t* __restrict__ selected_blocks,
    const QsaStepMeta* __restrict__ meta,
    int rows,
    int sel_stride,
    int block_budget)
{
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_hits;
    __shared__ uint32_t s_queued;
    __shared__ int s_drop_first;
    __shared__ int s_drop_last;
    const int tid = threadIdx.x;

    if (tid == 0) {
        const uint32_t epoch = a.ctl[0] + 1u;
        a.ctl[0] = epoch;
        s_epoch = epoch;
        s_hits = 0u;
        s_queued = 0u;

        // Pages this step has just appended to: [start_pos, start_pos + rows - 1].
        const int start_pos = meta[0].start_pos;
        const int first_open = start_pos / a.page_tokens;
        const int last_open = (start_pos + rows - 1) / a.page_tokens;
        // Plus everything from the first page that was open at the previous call:
        // tokens appended there after that call copied it must be read again.
        int drop_first = first_open;
        const uint32_t prev_open = a.ctl[3];
        if (prev_open != 0u && static_cast<int>(prev_open) - 1 < drop_first) {
            drop_first = static_cast<int>(prev_open) - 1;
        }
        a.ctl[3] = static_cast<uint32_t>(first_open) + 1u;
        s_drop_first = drop_first < 0 ? 0 : drop_first;
        s_drop_last = last_open < a.max_pages ? last_open : a.max_pages - 1;
    }
    __syncthreads();
    const uint32_t epoch = s_epoch;

    // 1. Drop ring copies that may be older than the host pool.
    for (int p = s_drop_first + tid; p <= s_drop_last; p += kPlanThreads) {
        const int slot = a.page_slot[p];
        if (slot >= 0) {
            a.page_slot[p] = -1;
            a.slot_page[slot] = -1;
            a.slot_ref[slot] = 0u;
        }
    }
    __syncthreads();

    // 2. Collect every page the sparse attention kernel will read.
    if (rows > 1 && sel_stride > 0) {
        // Per-token selections. The union kernel reads blocks below the last row's
        // sequence length, so use that bound for every row.
        const int base_seq_len = meta[0].start_seq_len;
        const int last_seq_len = base_seq_len + rows - 1;
        for (int m = 0; m < rows; ++m) {
            const int seq_len = base_seq_len + m;
            int count = min(seq_len >> 2, block_budget) + (((seq_len & 3) != 0) ? 1 : 0);
            count = min(count, block_budget + 1);
            const int32_t* sel = selected_blocks + static_cast<size_t>(m) * sel_stride;
            for (int j = tid; j < count; j += kPlanThreads) {
                const int block = sel[j];
                if (block < 0 || (block << 2) >= last_seq_len) continue;
                kv_ring_note_page(a, (block << 2) / a.page_tokens, epoch, &s_hits, &s_queued);
            }
        }
    } else {
        const int count = min(meta[0].num_selected, a.capacity);
        for (int j = tid; j < count; j += kPlanThreads) {
            const int block = selected_blocks[j];
            if (block < 0) continue;
            kv_ring_note_page(a, (block << 2) / a.page_tokens, epoch, &s_hits, &s_queued);
        }
    }
    __syncthreads();

    // 3. Assign a slot to every queued page (second-chance clock). Slots needed by
    //    this call carry the current epoch and are never chosen.
    if (tid == 0) {
        const uint32_t queued = s_queued;
        const uint32_t cap = static_cast<uint32_t>(a.capacity);
        const uint32_t n = queued < cap ? queued : cap;
        const uint32_t slots = static_cast<uint32_t>(a.slots);
        uint32_t hand = a.ctl[1];
        if (hand >= slots) hand = 0u;
        uint32_t unresolved = queued - n;
        uint32_t evicted = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            const int page = a.miss_page[i];
            int victim = -1;
            for (uint32_t tries = 0; tries <= 2u * slots; ++tries) {
                const uint32_t s = hand;
                hand = (hand + 1u == slots) ? 0u : hand + 1u;
                if (a.slot_epoch[s] == epoch) continue;
                if (a.slot_ref[s] != 0u) {
                    a.slot_ref[s] = 0u;
                    continue;
                }
                victim = static_cast<int>(s);
                break;
            }
            if (victim < 0) {
                a.page_slot[page] = -1;
                a.miss_slot[i] = -1;
                ++unresolved;
                continue;
            }
            const int old_page = a.slot_page[victim];
            if (old_page >= 0) {
                a.page_slot[old_page] = -1;
                ++evicted;
            }
            a.slot_page[victim] = page;
            a.slot_epoch[victim] = epoch;
            a.slot_ref[victim] = 1u;
            a.page_slot[page] = victim;
            a.miss_slot[i] = victim;
        }
        a.ctl[1] = hand;
        a.ctl[2] = n;
        atomicAdd(&a.stats[0], static_cast<unsigned long long>(s_hits));
        atomicAdd(&a.stats[1], static_cast<unsigned long long>(n));
        if (unresolved != 0u) atomicAdd(&a.stats[2], static_cast<unsigned long long>(unresolved));
        atomicAdd(&a.stats[3], 1ull);
        if (evicted != 0u) atomicAdd(&a.stats[4], static_cast<unsigned long long>(evicted));
    }
}

// Copies the K and V pages queued by the plan kernel from the host pool into their
// ring slots, one page per workgroup iteration.
template <bool kVec16>
__global__ __launch_bounds__(kFillThreads)
void kv_ring_fill_kernel(KvRingLayerArgs a)
{
    const uint32_t n = a.ctl[2];
    const size_t page_bytes = static_cast<size_t>(a.page_groups) * sizeof(Int4Group32);
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        const int slot = a.miss_slot[i];
        if (slot < 0) continue;
        const int phys = a.page_table[a.miss_page[i]];
        const size_t src_off = static_cast<size_t>(phys) * page_bytes;
        const size_t dst_off = static_cast<size_t>(slot) * page_bytes;
        const uint8_t* src_k = reinterpret_cast<const uint8_t*>(a.pool_k) + src_off;
        const uint8_t* src_v = reinterpret_cast<const uint8_t*>(a.pool_v) + src_off;
        uint8_t* dst_k = reinterpret_cast<uint8_t*>(a.ring_k) + dst_off;
        uint8_t* dst_v = reinterpret_cast<uint8_t*>(a.ring_v) + dst_off;
        if constexpr (kVec16) {
            const int n_vec = static_cast<int>(page_bytes / 16);
            const uint4* sk = reinterpret_cast<const uint4*>(src_k);
            const uint4* sv = reinterpret_cast<const uint4*>(src_v);
            uint4* dk = reinterpret_cast<uint4*>(dst_k);
            uint4* dv = reinterpret_cast<uint4*>(dst_v);
            for (int j = threadIdx.x; j < n_vec; j += kFillThreads) {
                dk[j] = sk[j];
                dv[j] = sv[j];
            }
        } else {
            const int n_u16 = static_cast<int>(page_bytes / 2);
            const uint16_t* sk = reinterpret_cast<const uint16_t*>(src_k);
            const uint16_t* sv = reinterpret_cast<const uint16_t*>(src_v);
            uint16_t* dk = reinterpret_cast<uint16_t*>(dst_k);
            uint16_t* dv = reinterpret_cast<uint16_t*>(dst_v);
            for (int j = threadIdx.x; j < n_u16; j += kFillThreads) {
                dk[j] = sk[j];
                dv[j] = sv[j];
            }
        }
    }
}

}  // namespace

void kv_ring_resolve(const KvRingLayerArgs& args,
                     const int32_t* d_selected_blocks,
                     const QsaStepMeta* d_meta,
                     int rows,
                     int sel_stride,
                     int block_budget,
                     hipStream_t stream)
{
    if (rows <= 0 || d_meta == nullptr || d_selected_blocks == nullptr || args.slots <= 0 ||
        args.capacity <= 0 || args.page_slot == nullptr) {
        return;
    }
    kv_ring_plan_kernel<<<dim3(1), dim3(kPlanThreads), 0, stream>>>(
        args, d_selected_blocks, d_meta, rows, sel_stride, block_budget);
    HIP_CHECK(hipGetLastError());

    const size_t page_bytes = static_cast<size_t>(args.page_groups) * sizeof(Int4Group32);
    const int blocks = std::min(kFillBlocks, args.capacity);
    if (page_bytes % 16 == 0) {
        kv_ring_fill_kernel<true><<<dim3(blocks), dim3(kFillThreads), 0, stream>>>(args);
    } else {
        kv_ring_fill_kernel<false><<<dim3(blocks), dim3(kFillThreads), 0, stream>>>(args);
    }
    HIP_CHECK(hipGetLastError());
}

}  // namespace qwen4
