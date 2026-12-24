#include "model/expert_store.hpp"

#include "core/hip_utils.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

constexpr size_t kStagingBytes = 64u << 20;
constexpr size_t kHostReserveBytes = 2048u << 20;  // left for the vision tower and the rest of the system
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

size_t host_available_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kib = 0;
    while (f >> key >> kib) {
        if (key == "MemAvailable:") return kib * 1024;
        f.ignore(256, '\n');
    }
    return 0;
}

}  // namespace

ExpertStore::~ExpertStore() { release(); }

void ExpertStore::release() {
    if (load_stream_) (void)hipStreamDestroy(load_stream_);
    if (staging_) (void)hipHostFree(staging_);
    if (tables_) (void)hipFree(tables_);
    if (args_.vram) (void)hipFree(args_.vram);
    if (host_alloc_) (void)hipHostFree(host_alloc_);
    load_stream_ = nullptr;
    staging_ = nullptr;
    tables_ = nullptr;
    host_alloc_ = nullptr;
    args_ = {};
    shapes_.clear();
    offset_.clear();
    slot_.clear();
    layers_ = experts_ = 0;
    vram_u32_ = host_u32_ = staged_ = 0;
}

void ExpertStore::init(int layers, int experts, std::vector<ExpertShape> shapes, size_t host_bytes,
                       size_t pending_host_bytes) {
    release();
    const size_t count = static_cast<size_t>(layers) * experts;
    if (host_bytes == 0 || count == 0) return;
    if (shapes.size() != count) throw std::invalid_argument("ExpertStore: one shape per expert expected");
    layers_ = layers;
    experts_ = experts;
    shapes_ = std::move(shapes);

    // Experts that trade places must have the same size, so each size is one class.
    std::map<uint32_t, std::vector<int32_t>> classes;
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t words = shapes_[i].blob_u32();
        if (words == 0 || words % kExpertChunkU32 != 0) throw std::runtime_error("ExpertStore: unexpected expert size");
        classes[words].push_back(static_cast<int32_t>(i));
        total += words;
    }

    // Same share of every class in host RAM, spread over the layers. One expert per class stays in
    // VRAM so that every class has a slot to trade.
    const double share = std::min(1.0, static_cast<double>(host_bytes) / 4.0 / static_cast<double>(total));
    offset_.assign(count, 0);
    slot_.assign(count, -1);
    std::vector<int32_t> expert_class(count), slot_expert, class_begin{0};
    std::vector<uint32_t> class_u32;
    for (auto& [words, members] : classes) {
        std::sort(members.begin(), members.end(), [&](int32_t a, int32_t b) {
            return std::pair(a % experts, a / experts) < std::pair(b % experts, b / experts);
        });
        const size_t in_host = std::min(static_cast<size_t>(share * members.size() + 0.5), members.size() - 1);
        const size_t in_vram = members.size() - in_host;
        for (size_t k = 0; k < members.size(); ++k) {
            const int32_t id = members[k];
            size_t& arena = k < in_vram ? vram_u32_ : host_u32_;
            if (arena + words > 0xffffffffull) throw std::runtime_error("ExpertStore: an expert arena is limited to 16 GiB");
            expert_class[id] = static_cast<int32_t>(class_u32.size());
            offset_[id] = static_cast<uint32_t>(arena);
            arena += words;
            if (k < in_vram) {
                slot_[id] = static_cast<int32_t>(slot_expert.size());
                slot_expert.push_back(id);
            }
        }
        class_u32.push_back(words);
        class_begin.push_back(static_cast<int32_t>(slot_expert.size()));
    }

    if (host_u32_ == 0) {
        // Rounded to zero in every class. The offload path would only cost speed.
        std::printf("[EXPERTS] %.2f MiB is too little to move an expert to host RAM: all %zu stay in VRAM\n",
                    host_bytes / 1048576.0, count);
        release();
        return;
    }

    // Pinned pages cannot be reclaimed: running out would stall the whole machine, not just this process.
    const size_t available = host_available_bytes();
    if (available != 0 && available < host_u32_ * 4 + pending_host_bytes + kHostReserveBytes) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "--expert-ram-mib: %.2f GiB of experts do not fit in host RAM (%.2f GiB available, "
                      "%.2f GiB still needed by the n-gram table, 2 GiB kept free)",
                      host_u32_ * 4 / kGiB, available / kGiB, pending_host_bytes / kGiB);
        release();
        throw std::runtime_error(msg);
    }

    try {
        HIP_CHECK(hipMalloc(&args_.vram, vram_u32_ * 4));
        // Only the GPU touches these pages after loading, so they need no coherence with the CPU.
        HIP_CHECK(hipHostMalloc(&host_alloc_, host_u32_ * 4, hipHostMallocMapped | hipHostMallocNonCoherent));
        void* dev = nullptr;
        HIP_CHECK(hipHostGetDevicePointer(&dev, host_alloc_, 0));
        args_.host = static_cast<uint32_t*>(dev);
        HIP_CHECK(hipHostMalloc(&staging_, kStagingBytes, hipHostMallocDefault));
        HIP_CHECK(hipStreamCreateWithFlags(&load_stream_, hipStreamNonBlocking));

        std::vector<uint2> gate(count), up(count), down(count);
        for (size_t i = 0; i < count; ++i) {
            const ExpertShape& s = shapes_[i];
            const uint32_t flag = slot_[i] < 0 ? kExpertHostBit : 0u;
            gate[i] = make_uint2(offset_[i], static_cast<uint32_t>(s.gate_bpw) | flag);
            up[i]   = make_uint2(offset_[i] + s.gate_u32, static_cast<uint32_t>(s.gate_bpw) | flag);
            down[i] = make_uint2(offset_[i] + 2 * s.gate_u32, static_cast<uint32_t>(s.down_bpw) | flag);
        }

        // One zeroed VRAM block for all tables.
        std::vector<uint8_t> image;
        auto place = [&](const void* data, size_t bytes) {
            const size_t at = image.size();
            image.resize(at + (bytes + 255) / 256 * 256, 0);
            if (data) std::memcpy(image.data() + at, data, bytes);
            return at;
        };
        const size_t slots = slot_expert.size();
        const size_t o_gate  = place(gate.data(), count * sizeof(uint2));
        const size_t o_up    = place(up.data(), count * sizeof(uint2));
        const size_t o_down  = place(down.data(), count * sizeof(uint2));
        const size_t o_eslot = place(slot_.data(), count * sizeof(int32_t));
        const size_t o_eclas = place(expert_class.data(), count * sizeof(int32_t));
        const size_t o_sexp  = place(slot_expert.data(), slots * sizeof(int32_t));
        const size_t o_epoch = place(nullptr, sizeof(unsigned long long));
        const size_t o_sepo  = place(nullptr, slots * sizeof(unsigned long long));
        const size_t o_cbeg  = place(class_begin.data(), class_begin.size() * sizeof(int32_t));
        const size_t o_cu32  = place(class_u32.data(), class_u32.size() * sizeof(uint32_t));
        const size_t o_ctl   = place(nullptr, kExpertCacheCtlWords * sizeof(uint32_t));
        const size_t o_swaps = place(nullptr, kExpertCacheMaxAssign * sizeof(ExpertSwap));
        const size_t o_stats = place(nullptr, kExpertCacheStatWords * sizeof(unsigned long long));
        HIP_CHECK(hipMalloc(&tables_, image.size()));
        HIP_CHECK(hipMemcpy(tables_, image.data(), image.size(), hipMemcpyHostToDevice));
        args_.gate_meta    = reinterpret_cast<uint2*>(tables_ + o_gate);
        args_.up_meta      = reinterpret_cast<uint2*>(tables_ + o_up);
        args_.down_meta    = reinterpret_cast<uint2*>(tables_ + o_down);
        args_.expert_slot  = reinterpret_cast<int32_t*>(tables_ + o_eslot);
        args_.expert_class = reinterpret_cast<const int32_t*>(tables_ + o_eclas);
        args_.slot_expert  = reinterpret_cast<int32_t*>(tables_ + o_sexp);
        args_.epoch        = reinterpret_cast<unsigned long long*>(tables_ + o_epoch);
        args_.slot_epoch   = reinterpret_cast<unsigned long long*>(tables_ + o_sepo);
        args_.class_begin  = reinterpret_cast<const int32_t*>(tables_ + o_cbeg);
        args_.class_u32    = reinterpret_cast<const uint32_t*>(tables_ + o_cu32);
        args_.ctl          = reinterpret_cast<uint32_t*>(tables_ + o_ctl);
        args_.swaps        = reinterpret_cast<ExpertSwap*>(tables_ + o_swaps);
        args_.stats        = reinterpret_cast<unsigned long long*>(tables_ + o_stats);
        args_.experts_per_layer = experts;
        std::printf("[EXPERTS] %.2f of %.2f GiB of routed experts in pinned host RAM (%zu of %zu experts, %zu sizes)\n",
                    host_u32_ * 4 / kGiB, total * 4 / kGiB, count - slots, count, class_u32.size());
    } catch (...) {
        release();
        throw;
    }
}

void ExpertStore::load(int layer, int expert, const void* gate, const void* up, const void* down) {
    const size_t id = static_cast<size_t>(layer) * experts_ + expert;
    const ExpertShape& s = shapes_.at(id);
    const size_t gate_bytes = static_cast<size_t>(s.gate_u32) * 4;
    const size_t bytes = static_cast<size_t>(s.blob_u32()) * 4;
    const size_t off = static_cast<size_t>(offset_[id]) * 4;
    uint8_t* dst;
    if (slot_[id] < 0) {
        dst = static_cast<uint8_t*>(host_alloc_) + off;
    } else {
        if (bytes > kStagingBytes) throw std::runtime_error("ExpertStore: expert larger than the staging buffer");
        if (staged_ + bytes > kStagingBytes) {
            HIP_CHECK(hipStreamSynchronize(load_stream_));
            staged_ = 0;
        }
        dst = staging_ + staged_;
    }
    std::memcpy(dst, gate, gate_bytes);
    std::memcpy(dst + gate_bytes, up, gate_bytes);
    std::memcpy(dst + 2 * gate_bytes, down, bytes - 2 * gate_bytes);
    if (slot_[id] >= 0) {
        HIP_CHECK(hipMemcpyAsync(reinterpret_cast<uint8_t*>(args_.vram) + off, dst, bytes, hipMemcpyHostToDevice, load_stream_));
        staged_ += bytes;
    }
}

void ExpertStore::finish() {
    if (load_stream_) {
        HIP_CHECK(hipStreamSynchronize(load_stream_));
        (void)hipStreamDestroy(load_stream_);
        load_stream_ = nullptr;
    }
    if (staging_) (void)hipHostFree(staging_);
    staging_ = nullptr;
}

void ExpertStore::attach(int layer, MoeLayerExl3Gpu& moe) const {
    const size_t first = static_cast<size_t>(layer) * experts_;
    const auto* vram = reinterpret_cast<const uint16_t*>(args_.vram);
    moe.gate_trellis = moe.up_trellis = moe.down_trellis = vram;
    moe.host_trellis = reinterpret_cast<const uint16_t*>(args_.host);
    moe.gu_meta = args_.gate_meta + first;
    moe.up_meta = args_.up_meta + first;
    moe.down_meta = args_.down_meta + first;
    moe.gate_bpw = moe.up_bpw = moe.down_bpw = kExl3BpwMixed;
    moe.mixed = true;
    moe.cache = &args_;
    moe.cache_layer = layer;
}

void ExpertStore::take_stats(hipStream_t stream, unsigned long long (&out)[kExpertCacheStatWords]) {
    std::fill(std::begin(out), std::end(out), 0ull);
    if (!enabled()) return;
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(out, args_.stats, sizeof(out), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemset(args_.stats, 0, sizeof(out)));
}

void ExpertStore::print_stats(hipStream_t stream) {
    if (!enabled()) return;
    unsigned long long s[kExpertCacheStatWords];
    take_stats(stream, s);
    const unsigned long long used = s[0] + s[1];
    std::printf("[EXPERTS] decode used=%llu hits=%llu misses=%llu hit_rate=%.1f%% swaps=%llu resolves=%llu\n",
                used, s[0], s[1], used ? 100.0 * s[0] / used : 0.0, s[2], s[3]);
    std::fflush(stdout);
}

}  // namespace qwen4
