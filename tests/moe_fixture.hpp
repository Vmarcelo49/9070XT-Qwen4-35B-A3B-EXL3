#pragma once

// Synthetic mul1 MoE layer with the Qwen4-35B-A3B geometry (256 experts, top-8) for bit-parity tests.
// Every expert has its own random weights, so reading the wrong expert changes the output.

#include "core/hip_utils.hpp"
#include "kernels/moe_grouped.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace qwen4 {

struct MoeFixture {
    static constexpr int K = 2048, I = 512, E = 256;

    MoeLayerExl3Gpu layer;
    std::vector<int> gate_bits, down_bits;                // per expert; up uses gate_bits
    std::vector<std::vector<uint16_t>> gate, up, down;    // packed trellis of each expert
    MoeDecodeScratch decode_scratch;
    MoePrefillScratch prefill_scratch;
    __half *d_x = nullptr, *d_y = nullptr;

    MoeFixture(int shared_bpw, std::vector<int> gate_bpw, std::vector<int> down_bpw, uint32_t seed = 11)
        : gate_bits(std::move(gate_bpw)), down_bits(std::move(down_bpw)), rng_(seed) {
        layer.codebook = Exl3Codebook::Mul1;
        layer.shared_bpw = shared_bpw;
        const bool uniform = std::count(gate_bits.begin(), gate_bits.end(), gate_bits[0]) == E &&
                             std::count(down_bits.begin(), down_bits.end(), down_bits[0]) == E;
        layer.gate_bpw = layer.up_bpw = uniform ? gate_bits[0] : kExl3BpwMixed;
        layer.down_bpw = uniform ? down_bits[0] : kExl3BpwMixed;
        layer.mixed = !uniform;

        layer.router_weight = upload_half(noise(E * K));
        layer.shared_gate_weight = upload_half(noise(K));
        std::vector<uint2> gu_meta, down_meta;
        layer.gate_trellis = slab(gate, gate_bits, gu_meta);
        gu_meta.clear();
        layer.up_trellis = slab(up, gate_bits, gu_meta);
        layer.down_trellis = slab(down, down_bits, down_meta);
        layer.gu_meta = layer.up_meta = upload(gu_meta);
        layer.down_meta = upload(down_meta);
        layer.gate_suh = scales(E * K, 1.0f);
        layer.gate_svh = scales(E * I, 0.05f);
        layer.up_suh = scales(E * K, 1.0f);
        layer.up_svh = scales(E * I, 0.05f);
        layer.down_suh = scales(E * I, 0.05f);
        layer.down_svh = scales(E * K, 1.0f);
        layer.shared_gate_trellis = upload(random_words(K, I, shared_bpw));
        layer.shared_up_trellis = upload(random_words(K, I, shared_bpw));
        layer.shared_down_trellis = upload(random_words(I, K, shared_bpw));
        layer.shared_gate_suh = scales(K, 1.0f);
        layer.shared_gate_svh = scales(I, 0.05f);
        layer.shared_up_suh = scales(K, 1.0f);
        layer.shared_up_svh = scales(I, 0.05f);
        layer.shared_down_suh = scales(I, 0.05f);
        layer.shared_down_svh = scales(K, 1.0f);

        auto& d = decode_scratch;
        alloc(d.router_logits, 4 * E);
        alloc(d.topk_ids, 4 * 8);
        alloc(d.topk_weights, 4 * 8);
        alloc(d.shared_gate, 4);
        alloc(d.inter_rot, 4 * 9 * I);
        alloc(d.down_partials, 4 * 9 * K);
        constexpr size_t M = MoePrefillScratch::kMaxPrefillM, A = MoePrefillScratch::kMaxAssign;
        auto& p = prefill_scratch;
        alloc(p.router_logits, M * E);
        alloc(p.topk_ids, A);
        alloc(p.topk_weights, A);
        alloc(p.shared_gate, M);
        alloc(p.expert_counts, E);
        alloc(p.num_tiles, 1);
        alloc(p.tiles, MoePrefillScratch::kMaxTiles);
        alloc(p.sorted_tok_slot, A);
        alloc(p.inv_pos, A);
        alloc(p.sorted_buf_a, A * K);
        alloc(p.sorted_buf_b, A * K);
        alloc(p.sorted_gate_out, A * I);
        alloc(p.sorted_up_out, A * I);
        alloc(p.shared_x_rot, M * K);
        alloc(p.shared_y_rot, M * K);
        alloc(p.shared_gate_out, M * I);
        alloc(p.shared_up_out, M * I);
        alloc(p.shared_down_out, M * K);
        alloc(d_x, M * K);
        alloc(d_y, M * K);
    }
    ~MoeFixture() {
        for (void* p : buffers_) (void)hipFree(p);
    }
    MoeFixture(const MoeFixture&) = delete;
    MoeFixture& operator=(const MoeFixture&) = delete;

    void random_input(int rows) {
        const auto x = noise(static_cast<size_t>(rows) * K);
        HIP_CHECK(hipMemcpy(d_x, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    }

    // Runs `fn`, which must write d_y, and returns the first `rows` rows of it.
    template <typename F>
    std::vector<uint16_t> output(int rows, F&& fn) {
        std::vector<uint16_t> y(static_cast<size_t>(rows) * K);
        HIP_CHECK(hipMemset(d_y, 0xff, y.size() * 2));  // NaN
        fn();
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(y.data(), d_y, y.size() * 2, hipMemcpyDeviceToHost));
        return y;
    }
    std::vector<uint16_t> decode(const MoeLayerExl3Gpu& l, int rows) {
        return output(rows, [&] { moe_decode_exl3_batch(l, d_x, d_y, decode_scratch, rows); });
    }
    std::vector<uint16_t> prefill(const MoeLayerExl3Gpu& l, int rows) {
        return output(rows, [&] { moe_prefill_wmma_exl3(l, d_x, d_y, prefill_scratch, rows); });
    }

    // Finite and not constant: rules out two paths agreeing on an output nobody computed.
    static bool plausible(const std::vector<uint16_t>& y) {
        const bool finite = std::all_of(y.begin(), y.end(), [](uint16_t v) { return (v & 0x7c00u) != 0x7c00u; });
        return finite && std::any_of(y.begin(), y.end(), [&](uint16_t v) { return v != y[0]; });
    }

private:
    std::mt19937 rng_;
    std::vector<void*> buffers_;

    template <typename T>
    void alloc(T*& ptr, size_t n) {
        HIP_CHECK(hipMalloc(&ptr, n * sizeof(T)));
        buffers_.push_back(ptr);
    }
    template <typename T>
    T* upload(const std::vector<T>& v) {
        T* p = nullptr;
        alloc(p, v.size());
        HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
    static std::vector<uint16_t> halves(const std::vector<float>& v) {
        std::vector<uint16_t> out(v.size());
        std::transform(v.begin(), v.end(), out.begin(), [](float f) {
            const __half h = __float2half_rn(f);
            uint16_t bits;
            std::copy_n(reinterpret_cast<const unsigned char*>(&h), 2, reinterpret_cast<unsigned char*>(&bits));
            return bits;
        });
        return out;
    }
    std::vector<uint16_t> noise(size_t n) {
        std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
        std::vector<float> v(n);
        for (float& f : v) f = dist(rng_);
        return halves(v);
    }
    const __half* scales(size_t n, float magnitude) {
        std::vector<float> v(n);
        for (float& f : v) f = (rng_() & 1u) ? magnitude : -magnitude;
        return upload_half(halves(v));
    }
    const __half* upload_half(const std::vector<uint16_t>& v) { return reinterpret_cast<const __half*>(upload(v)); }
    std::vector<uint16_t> random_words(int k, int n, int bpw) {
        std::vector<uint16_t> v(static_cast<size_t>(k / 16) * (n / 16) * exl3_tile_u16(bpw));
        for (auto& w : v) w = static_cast<uint16_t>(rng_());
        return v;
    }
    // Packs one projection of all experts back to back, like the loader.
    const uint16_t* slab(std::vector<std::vector<uint16_t>>& experts, const std::vector<int>& bits,
                         std::vector<uint2>& meta) {
        const bool is_down = &experts == &down;
        std::vector<uint16_t> all;
        for (int e = 0; e < E; ++e) {
            experts.push_back(is_down ? random_words(I, K, bits[e]) : random_words(K, I, bits[e]));
            meta.push_back(make_uint2(static_cast<uint32_t>(all.size() / 2), static_cast<uint32_t>(bits[e])));
            all.insert(all.end(), experts.back().begin(), experts.back().end());
        }
        return upload(all);
    }
};

}  // namespace qwen4
