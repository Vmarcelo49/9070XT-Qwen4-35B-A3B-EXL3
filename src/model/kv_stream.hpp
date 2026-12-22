#pragma once

// Host-backed QSA K/V ("KV streaming").
//
// The paged INT4 K/V pools of the first N full-attention (QSA) layers live in pinned,
// device-mapped, coherent host RAM instead of VRAM. Kernels read and write them over
// PCIe through the device-visible pointer. Optionally, each host-backed layer gets a
// resident VRAM page ring that decode attention reads instead of the host pool
// (see kernels/kv_ring.hpp for the ring's invariants).
//
// Rules for callers:
//   * invalidate() before any K/V write that does not go through resolve(), i.e. the
//     WMMA prefill, and at the start of every request.
//   * resolve() after the K/V append and the QSA indexer of a decode step, and pass
//     the returned view to the sparse attention kernel.

#include "kernels/kv_ring.hpp"
#include "kernels/qsa_attention.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen4 {

class KvStream {
public:
    struct Options {
        int num_layers = 0;
        int full_attention_interval = 4;
        int host_layers = 0;        // QSA layers backed by host RAM, first ones first; < 0 = all
        int resident_tokens = 0;    // ring size per host-backed layer in tokens; 0 = no ring
        bool ring_allowed = true;   // false when decode lanes use independent page tables
        int max_pages = 0;          // pages per K (and per V) pool
        int page_tokens = 16;
        int page_groups = 0;        // Int4Group32 groups per page per pool
        int max_rows = 4;           // most tokens a single resolve covers
        int block_budget = 512;     // QSA compressed blocks per token (plus one tail block)
    };

    // What the sparse attention kernel reads for one layer.
    struct View {
        const int32_t* page_table;
        const Int4Group32* k;
        const Int4Group32* v;
    };

    KvStream() = default;
    ~KvStream();
    KvStream(const KvStream&) = delete;
    KvStream& operator=(const KvStream&) = delete;

    // Allocates the host pools and, if requested, the rings. The pools are not filled.
    void init(const Options& opt);
    void release();

    bool host_backed(int layer) const;
    Int4Group32* host_k(int layer) const;
    Int4Group32* host_v(int layer) const;
    int host_layer_count() const { return host_layers_; }
    bool ring_enabled() const { return ring_layers_ > 0; }

    // Drops every ring entry of every layer, ordered on `stream`. reset_stats also
    // zeroes the hit/miss counters; sync waits for the stream afterwards.
    void invalidate(hipStream_t stream, bool reset_stats, bool sync);

    // Makes the pages of the current selection resident and returns the ring view, or
    // returns the pool view unchanged when this layer or call is not served by a ring.
    View resolve(int layer,
                 const int32_t* page_table,
                 const Int4Group32* pool_k,
                 const Int4Group32* pool_v,
                 const int32_t* d_selected_blocks,
                 const QsaStepMeta* d_meta,
                 int rows,
                 int sel_stride,
                 hipStream_t stream);

    // Copies the counters (see kKvRingStatWords) after waiting for `stream`; false
    // when there is no ring.
    bool read_stats(hipStream_t stream, unsigned long long (&out)[kKvRingStatWords]);
    void print_stats(hipStream_t stream);

private:
    struct Layer {
        void* host_k_alloc = nullptr;    // pointers returned by hipHostMalloc
        void* host_v_alloc = nullptr;
        Int4Group32* host_k = nullptr;   // device-visible pointers of the same memory
        Int4Group32* host_v = nullptr;
        int ring = -1;                   // ring index, -1 = no ring
    };

    Options opt_{};
    std::vector<Layer> layers_;
    int host_layers_ = 0;
    int ring_layers_ = 0;
    int slots_ = 0;                      // ring slots (pages) per ring layer
    int capacity_ = 0;                   // most distinct pages one resolve can reference

    // VRAM, owned.
    Int4Group32* ring_k_ = nullptr;      // [ring_layers * slots * page_groups]
    Int4Group32* ring_v_ = nullptr;
    uint8_t* meta_ = nullptr;            // one block holding everything below
    size_t fill_ff_offset_ = 0;          // [fill_ff_offset_, +fill_ff_bytes_) is reset to 0xFF
    size_t fill_ff_bytes_ = 0;
    size_t fill_zero_offset_ = 0;        // [fill_zero_offset_, +fill_zero_bytes_) is reset to 0
    size_t fill_zero_bytes_ = 0;
    int32_t* page_slot_ = nullptr;       // [ring_layers * max_pages]
    int32_t* slot_page_ = nullptr;       // [ring_layers * slots]
    uint32_t* slot_epoch_ = nullptr;     // [ring_layers * slots]
    uint32_t* slot_ref_ = nullptr;       // [ring_layers * slots]
    uint32_t* ctl_ = nullptr;            // [ring_layers * kKvRingCtlWords]
    int32_t* miss_page_ = nullptr;       // [capacity]
    int32_t* miss_slot_ = nullptr;       // [capacity]
    unsigned long long* stats_ = nullptr;  // [kKvRingStatWords]
};

}  // namespace qwen4
