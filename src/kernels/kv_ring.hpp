#pragma once

// Resident VRAM page ring for host-backed QSA K/V pools.
//
// A host-backed QSA layer keeps its whole paged INT4 K/V pool in pinned host RAM
// (see model/kv_stream.hpp). Before decode attention, kv_ring_resolve() copies the
// pages that the current QSA selection references into a per-layer VRAM ring, and
// the sparse attention kernel then reads the ring, using page_slot[] as its page
// table (logical page -> ring slot).
//
// Invariants kept by kv_ring_resolve():
//   * page_slot[p] == s >= 0 exactly while slot s holds a copy of logical page p, and
//     then slot_page[s] == p. Every other page_slot entry is -1 between calls (-2 only
//     marks a queued miss inside a call).
//   * A copy is never older than the host pool. Before collecting, a call drops the
//     pages its own step writes ([start_pos, start_pos + rows - 1]) and every page from
//     the first page that was open at the previous call, so K/V appended between calls
//     is read again. Writers that skip the resolve (WMMA prefill) invalidate the whole
//     ring first.
//   * Every page the attention kernel reads is resident when the call returns. The
//     miss list holds rows * (block_budget + 1) pages, the most one call can reference,
//     and the ring has more slots than that, so the clock always finds a victim.
//     Pages that cannot be placed anyway are counted as "unresolved" in the stats.

#include "kernels/qsa_attention.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace qwen4 {

// Per-layer control words: [0] epoch of the last call, [1] clock hand,
// [2] misses queued by the last call (read by the fill kernel),
// [3] first open page of the last call + 1 (0 = no call since the last invalidation).
constexpr int kKvRingCtlWords = 4;
// Counters shared by all layers: [0] page hits, [1] page misses,
// [2] pages left unresolved, [3] resolve calls, [4] evictions of a resident page.
constexpr int kKvRingStatWords = 5;

struct KvRingLayerArgs {
    const int32_t* page_table = nullptr;   // logical -> physical page of the host pool
    const Int4Group32* pool_k = nullptr;   // host-backed pool (device-visible pointer)
    const Int4Group32* pool_v = nullptr;
    Int4Group32* ring_k = nullptr;         // [slots * page_groups], VRAM
    Int4Group32* ring_v = nullptr;
    int32_t* page_slot = nullptr;          // [max_pages]
    int32_t* slot_page = nullptr;          // [slots]
    uint32_t* slot_epoch = nullptr;        // [slots]: last call that needs the slot
    uint32_t* slot_ref = nullptr;          // [slots]: second-chance reference bit
    uint32_t* ctl = nullptr;               // [kKvRingCtlWords]
    int32_t* miss_page = nullptr;          // [capacity], shared by all layers
    int32_t* miss_slot = nullptr;          // [capacity], shared by all layers
    unsigned long long* stats = nullptr;   // [kKvRingStatWords]
    int slots = 0;
    int max_pages = 0;
    int capacity = 0;
    int page_tokens = 16;
    int page_groups = 0;                   // Int4Group32 groups per page
};

// Makes every page referenced by the current QSA selection resident in the ring.
// rows > 1 with sel_stride > 0: per-token selections, row m at
// d_selected_blocks + m * sel_stride with min(seq_len_m / 4, block_budget) + tail
// entries, where seq_len_m = meta[0].start_seq_len + m. Otherwise one shared
// selection of meta[0].num_selected entries. Launch shapes depend only on host
// arguments, so the call can be captured in a HIP graph.
void kv_ring_resolve(const KvRingLayerArgs& args,
                     const int32_t* d_selected_blocks,
                     const QsaStepMeta* d_meta,
                     int rows,
                     int sel_stride,
                     int block_budget,
                     hipStream_t stream);

}  // namespace qwen4
