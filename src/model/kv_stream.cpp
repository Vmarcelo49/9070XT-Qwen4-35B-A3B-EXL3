#include "model/kv_stream.hpp"

#include "core/hip_utils.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace qwen4 {

namespace {

constexpr size_t kMetaAlign = 256;

size_t align_meta(size_t v) { return (v + kMetaAlign - 1) / kMetaAlign * kMetaAlign; }

bool is_qsa_layer(int layer, int interval) {
    return interval > 0 && ((layer + 1) % interval) == 0;
}

// Pinned host memory, mapped into the device address space and fine-grained
// (coherent). This is also what hipHostMallocMapped alone gives on ROCm.
void alloc_host_pool(size_t bytes, void** host, Int4Group32** dev) {
    *host = nullptr;
    *dev = nullptr;
    HIP_CHECK(hipHostMalloc(host, bytes, hipHostMallocMapped | hipHostMallocCoherent));
    void* d = nullptr;
    const hipError_t err = hipHostGetDevicePointer(&d, *host, 0);
    if (err != hipSuccess || d == nullptr) {
        (void)hipHostFree(*host);
        *host = nullptr;
        throw std::runtime_error("hipHostGetDevicePointer failed for a host-backed K/V pool");
    }
    *dev = static_cast<Int4Group32*>(d);
}

}  // namespace

KvStream::~KvStream() { release(); }

void KvStream::release() {
    for (Layer& layer : layers_) {
        if (layer.host_k_alloc) (void)hipHostFree(layer.host_k_alloc);
        if (layer.host_v_alloc) (void)hipHostFree(layer.host_v_alloc);
    }
    layers_.clear();
    if (ring_k_) (void)hipFree(ring_k_);
    if (ring_v_) (void)hipFree(ring_v_);
    if (meta_) (void)hipFree(meta_);
    ring_k_ = nullptr;
    ring_v_ = nullptr;
    meta_ = nullptr;
    page_slot_ = nullptr;
    slot_page_ = nullptr;
    slot_epoch_ = nullptr;
    slot_ref_ = nullptr;
    ctl_ = nullptr;
    miss_page_ = nullptr;
    miss_slot_ = nullptr;
    stats_ = nullptr;
    fill_ff_offset_ = fill_ff_bytes_ = fill_zero_offset_ = fill_zero_bytes_ = 0;
    host_layers_ = 0;
    ring_layers_ = 0;
    slots_ = 0;
    capacity_ = 0;
}

void KvStream::init(const Options& opt) {
    release();
    opt_ = opt;
    layers_.assign(static_cast<size_t>(std::max(opt.num_layers, 0)), Layer{});

    int qsa_total = 0;
    for (int l = 0; l < opt.num_layers; ++l) {
        if (is_qsa_layer(l, opt.full_attention_interval)) ++qsa_total;
    }
    const int wanted = opt.host_layers < 0 ? qsa_total : std::min(opt.host_layers, qsa_total);
    if (wanted <= 0 || opt.max_pages <= 0 || opt.page_groups <= 0) return;

    // 1. Host pools for the first `wanted` QSA layers.
    const size_t pool_bytes =
        static_cast<size_t>(opt.max_pages) * static_cast<size_t>(opt.page_groups) * sizeof(Int4Group32);
    for (int l = 0; l < opt.num_layers && host_layers_ < wanted; ++l) {
        if (!is_qsa_layer(l, opt.full_attention_interval)) continue;
        Layer& layer = layers_[static_cast<size_t>(l)];
        alloc_host_pool(pool_bytes, &layer.host_k_alloc, &layer.host_k);
        alloc_host_pool(pool_bytes, &layer.host_v_alloc, &layer.host_v);
        ++host_layers_;
    }
    std::printf("[KV] Host-backed K/V for %d of %d QSA layers (%.2f GiB pinned host RAM)\n",
                host_layers_, qsa_total,
                static_cast<double>(host_layers_) * 2.0 * static_cast<double>(pool_bytes) / 1073741824.0);

    // 2. Optional resident page ring per host-backed layer.
    if (opt.resident_tokens <= 0) return;
    if (!opt.ring_allowed) {
        std::fprintf(stderr, "[KV] --kv-resident is disabled when --continuous-batch > 1\n");
        return;
    }
    const int max_rows = std::max(opt.max_rows, 1);
    capacity_ = max_rows * (opt.block_budget + 1);
    const int requested = (opt.resident_tokens + opt.page_tokens - 1) / opt.page_tokens;
    // More slots than one call can pin, so the clock always finds a victim; never more
    // than the pool has pages.
    slots_ = std::min(std::max(requested, capacity_ + 8), opt.max_pages);
    const int ring_layers = host_layers_;

    const size_t page_bytes = static_cast<size_t>(opt.page_groups) * sizeof(Int4Group32);
    const size_t ring_bytes = static_cast<size_t>(ring_layers) * static_cast<size_t>(slots_) * page_bytes;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ring_k_), ring_bytes));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&ring_v_), ring_bytes));

    // Metadata block: [stats][page_slot | slot_page (0xFF)][slot_epoch | slot_ref | ctl (0)][miss lists]
    const size_t R = static_cast<size_t>(ring_layers);
    const size_t S = static_cast<size_t>(slots_);
    const size_t P = static_cast<size_t>(opt.max_pages);
    size_t off = 0;
    const size_t stats_off = off;      off = align_meta(off + kKvRingStatWords * sizeof(unsigned long long));
    fill_ff_offset_ = off;
    const size_t page_slot_off = off;  off = align_meta(off + R * P * sizeof(int32_t));
    const size_t slot_page_off = off;  off = align_meta(off + R * S * sizeof(int32_t));
    fill_ff_bytes_ = off - fill_ff_offset_;
    fill_zero_offset_ = off;
    const size_t slot_epoch_off = off; off = align_meta(off + R * S * sizeof(uint32_t));
    const size_t slot_ref_off = off;   off = align_meta(off + R * S * sizeof(uint32_t));
    const size_t ctl_off = off;        off = align_meta(off + R * kKvRingCtlWords * sizeof(uint32_t));
    fill_zero_bytes_ = off - fill_zero_offset_;
    const size_t miss_page_off = off;  off = align_meta(off + static_cast<size_t>(capacity_) * sizeof(int32_t));
    const size_t miss_slot_off = off;  off = align_meta(off + static_cast<size_t>(capacity_) * sizeof(int32_t));
    const size_t meta_bytes = off;

    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&meta_), meta_bytes));
    HIP_CHECK(hipMemset(meta_, 0, meta_bytes));
    stats_ = reinterpret_cast<unsigned long long*>(meta_ + stats_off);
    page_slot_ = reinterpret_cast<int32_t*>(meta_ + page_slot_off);
    slot_page_ = reinterpret_cast<int32_t*>(meta_ + slot_page_off);
    slot_epoch_ = reinterpret_cast<uint32_t*>(meta_ + slot_epoch_off);
    slot_ref_ = reinterpret_cast<uint32_t*>(meta_ + slot_ref_off);
    ctl_ = reinterpret_cast<uint32_t*>(meta_ + ctl_off);
    miss_page_ = reinterpret_cast<int32_t*>(meta_ + miss_page_off);
    miss_slot_ = reinterpret_cast<int32_t*>(meta_ + miss_slot_off);
    HIP_CHECK(hipMemset(meta_ + fill_ff_offset_, 0xFF, fill_ff_bytes_));

    int ring = 0;
    for (Layer& layer : layers_) {
        if (layer.host_k != nullptr) layer.ring = ring++;
    }
    ring_layers_ = ring_layers;  // last: ring_enabled() must not be true after a failed allocation
    std::printf("[KV] Resident page ring: %d pages/layer (~%d tokens/layer), %d layers, %.2f MiB VRAM\n",
                slots_, slots_ * opt.page_tokens, ring_layers_,
                static_cast<double>(2 * ring_bytes + meta_bytes) / 1048576.0);
}

bool KvStream::host_backed(int layer) const {
    return layer >= 0 && layer < static_cast<int>(layers_.size()) &&
           layers_[static_cast<size_t>(layer)].host_k != nullptr;
}

Int4Group32* KvStream::host_k(int layer) const {
    return host_backed(layer) ? layers_[static_cast<size_t>(layer)].host_k : nullptr;
}

Int4Group32* KvStream::host_v(int layer) const {
    return host_backed(layer) ? layers_[static_cast<size_t>(layer)].host_v : nullptr;
}

void KvStream::invalidate(hipStream_t stream, bool reset_stats, bool sync) {
    if (meta_ == nullptr) return;
    HIP_CHECK(hipMemsetAsync(meta_ + fill_ff_offset_, 0xFF, fill_ff_bytes_, stream));
    HIP_CHECK(hipMemsetAsync(meta_ + fill_zero_offset_, 0, fill_zero_bytes_, stream));
    if (reset_stats) {
        HIP_CHECK(hipMemsetAsync(stats_, 0, kKvRingStatWords * sizeof(unsigned long long), stream));
    }
    if (sync) HIP_CHECK(hipStreamSynchronize(stream));
}

KvStream::View KvStream::resolve(int layer,
                                 const int32_t* page_table,
                                 const Int4Group32* pool_k,
                                 const Int4Group32* pool_v,
                                 const int32_t* d_selected_blocks,
                                 const QsaStepMeta* d_meta,
                                 int rows,
                                 int sel_stride,
                                 hipStream_t stream) {
    const View pool{page_table, pool_k, pool_v};
    if (meta_ == nullptr || layer < 0 || layer >= static_cast<int>(layers_.size())) return pool;
    const Layer& L = layers_[static_cast<size_t>(layer)];
    if (L.ring < 0) return pool;
    // The ring mirrors this layer's own host pool through the main page table only.
    if (pool_k != L.host_k || pool_v != L.host_v || page_table == nullptr) return pool;
    if (d_meta == nullptr || d_selected_blocks == nullptr || rows < 1 || rows > opt_.max_rows) return pool;

    const size_t ring = static_cast<size_t>(L.ring);
    const size_t S = static_cast<size_t>(slots_);
    const size_t ring_groups = S * static_cast<size_t>(opt_.page_groups);
    KvRingLayerArgs a;
    a.page_table = page_table;
    a.pool_k = pool_k;
    a.pool_v = pool_v;
    a.ring_k = ring_k_ + ring * ring_groups;
    a.ring_v = ring_v_ + ring * ring_groups;
    a.page_slot = page_slot_ + ring * static_cast<size_t>(opt_.max_pages);
    a.slot_page = slot_page_ + ring * S;
    a.slot_epoch = slot_epoch_ + ring * S;
    a.slot_ref = slot_ref_ + ring * S;
    a.ctl = ctl_ + ring * kKvRingCtlWords;
    a.miss_page = miss_page_;
    a.miss_slot = miss_slot_;
    a.stats = stats_;
    a.slots = slots_;
    a.max_pages = opt_.max_pages;
    a.capacity = capacity_;
    a.page_tokens = opt_.page_tokens;
    a.page_groups = opt_.page_groups;
    kv_ring_resolve(a, d_selected_blocks, d_meta, rows, sel_stride, opt_.block_budget, stream);
    return View{a.page_slot, a.ring_k, a.ring_v};
}

bool KvStream::read_stats(hipStream_t stream, unsigned long long (&out)[kKvRingStatWords]) {
    for (auto& v : out) v = 0;
    if (stats_ == nullptr) return false;
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(out, stats_, sizeof(out), hipMemcpyDeviceToHost));
    return true;
}

void KvStream::print_stats(hipStream_t stream) {
    unsigned long long h[kKvRingStatWords] = {};
    if (!read_stats(stream, h)) return;
    const unsigned long long requested = h[0] + h[1];
    std::fprintf(stdout,
                 "[KV-RING] pages requested=%llu hits=%llu misses=%llu hit_rate=%.1f%% "
                 "evictions=%llu unresolved=%llu resolves=%llu ring_pages=%d\n",
                 requested, h[0], h[1],
                 requested > 0 ? 100.0 * static_cast<double>(h[0]) / static_cast<double>(requested) : 0.0,
                 h[4], h[2], h[3], slots_);
    std::fflush(stdout);
}

}  // namespace qwen4
