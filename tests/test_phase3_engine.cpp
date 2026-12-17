#include "core/hip_utils.hpp"
#include "engram/engram_store.hpp"
#include "kernels/exl3_codebook.cuh"
#include "model/qwen4_model.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <vector>

using namespace qwen4;

namespace {

bool test_engram_uring_and_lru(const std::string& tmp_file) {
    // Create a 64 MiB (16,384 x 4 KiB rows) test Engram file on Samsung 990 EVO Plus NVMe
    const uint64_t num_rows = 16384;
    const int D = 2048;
    const size_t row_bytes = D * sizeof(uint16_t);
    {
        std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);
        std::vector<uint16_t> row(D);
        for (uint64_t r = 0; r < num_rows; ++r) {
            // BF16 encoding of (float)(r % 100) * 0.01f
            float val = static_cast<float>(r % 100) * 0.01f;
            uint32_t bits;
            __builtin_memcpy(&bits, &val, 4);
            uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
            std::fill(row.begin(), row.end(), bf16);
            ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
        }
    }

    EngramConfig cfg;
    cfg.lru_cache_bytes = 8ULL << 20;  // 8 MiB (2048 rows) for unit test
    cfg.use_o_direct = true;

    TieredEngramStore store;
    store.init(tmp_file, num_rows, cfg);

    // 1. Verify exact numerical gather against expected BF16 average
    uint64_t test_rows[16];
    double expected = 0.0;
    for (int i = 0; i < 16; ++i) {
        test_rows[i] = static_cast<uint64_t>(i * 777 + 13) % num_rows;
        float val = static_cast<float>(test_rows[i] % 100) * 0.01f;
        uint32_t bits;
        __builtin_memcpy(&bits, &val, 4);
        bits &= 0xFFFF0000u;  // BF16 truncation
        float bf_val;
        __builtin_memcpy(&bf_val, &bits, 4);
        expected += bf_val;
    }
    expected /= 16.0;

    std::vector<__half> out(D);
    store.gather_rows_to_host(test_rows, 16, out.data());
    uint16_t out0;
    __builtin_memcpy(&out0, &out[0], 2);
    double got = fp16_bits_to_f32(out0);
    bool parity_ok = std::abs(got - expected) < 2e-3;

    // 2. Simulate Zipfian access workload (90% hot rows in cache, 10% cold NVMe io_uring misses)
    std::mt19937 rng(777);
    for (int step = 0; step < 200; ++step) {
        uint64_t ids[16];
        for (int i = 0; i < 16; ++i) {
            if ((rng() % 100) < 90) {
                ids[i] = rng() % 1024;           // hot set (fits in 2048-row LRU)
            } else {
                ids[i] = 2048 + (rng() % 14000); // cold NVMe reads
            }
        }
        store.gather_rows_to_host(ids, 16, out.data());
    }

    auto st = store.stats();
    double hit_rate = 100.0 * static_cast<double>(st.cache_hits) / static_cast<double>(st.lookups);
    double avg_nvme_us = st.nvme_reads ? (st.total_nvme_us / 200.0) : 0.0;
    std::printf("[ENGRAM_URING]  parity=%.4f vs %.4f | hit_rate=%.1f%% | avg_miss_io=%.1f us/tok %s\n",
                got, expected, hit_rate, avg_nvme_us, parity_ok ? "PASS" : "FAIL");
    return parity_ok;
}

bool test_trellis_preload(const std::string& tmp_file) {
    // Interpret the same fixture as packed 66-byte rows. Force all token
    // windows to read adjacent heads straddling a 4 MiB preload boundary.
    EngramConfig cfg;
    constexpr uint64_t rows = (64u << 20) / 66;
    for (int h = 0; h < 16; ++h) {
        cfg.head_vocab_sizes[h] = 1;
        cfg.head_offsets[h] = (60u << 20) / 66 + h;
    }
    const char* previous = std::getenv("QWEN4_ENGRAM_RAM");
    const std::string saved = previous ? previous : "";
    setenv("QWEN4_ENGRAM_RAM", "async", 1);
    TieredEngramStore store;
    store.init_trellis(tmp_file, 0, nullptr, rows, cfg);
    if (previous) setenv("QWEN4_ENGRAM_RAM", saved.c_str(), 1);
    else unsetenv("QWEN4_ENGRAM_RAM");

    constexpr int M = TieredEngramStore::kMaxBatchM;
    std::vector<int32_t> ids(M, 123);
    std::vector<__half> first(M * cfg.embed_dim), warm(cfg.embed_dim);
    store.gather_batch_to_host(ids.data(), ids.data(), ids.data(), M, first.data());
    const auto reads = store.stats().nvme_reads;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!store.is_preload_complete() && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    store.gather_batch_to_host(ids.data(), ids.data(), ids.data(), 1, warm.data());
    bool ok = reads <= 2 && store.stats().nvme_reads == reads && store.is_preload_complete();
    for (int m = 0; m < M; ++m) {
        ok &= std::memcmp(first.data() + m * cfg.embed_dim, warm.data(), warm.size() * sizeof(__half)) == 0;
    }
    std::printf("[ENGRAM_PRELOAD] M=%d cold reads=%llu, warm parity %s\n",
                M, static_cast<unsigned long long>(reads), ok ? "PASS" : "FAIL");
    return ok;
}

bool test_continuous_decode(Qwen4DecodeEngine& engine) {
    constexpr int count = 7;
    std::array<std::vector<int32_t>, count> prompts, serial, streamed;
    std::array<GenerateOptions, count> opts;
    std::array<std::shared_ptr<GenerationJob>, count> jobs;
    std::array<std::future<GenerateResult>, count> futures;
    constexpr int lengths[count] = {126, 39, 17, 201, 65, 32, 21};
    constexpr int limits[count] = {19, 5, 11, 15, 8, 12, 4};
    std::mt19937 rng(103);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < lengths[i]; ++j) prompts[i].push_back(rng() % 7000);
        auto& p = opts[i];
        p.use_prefix_cache = p.use_speculative_decode = false;
        p.eos_id = p.im_end_id = -1;
        p.max_new_tokens = limits[i];
        if (i % 2) {
            p.sampling.temperature = 0.7f;
            p.sampling.top_k = 20;
            p.sampling.presence_penalty = 0.5f;
            p.sampling.seed = 17 + i;
        }
        serial[i] = engine.generate_with_stats(prompts[i], p).tokens;
        p.use_prefix_cache = i % 2 == 0;
        if (i == 3) p.should_abort = [&] { return streamed[3].size() == 7; };
        jobs[i] = std::make_shared<GenerationJob>(prompts[i], p, [&, i](int32_t token) {
            streamed[i].push_back(token);
            if (i == 5 && streamed[i].size() == 3) throw std::runtime_error("test callback");
        });
        futures[i] = jobs[i]->result.get_future();
    }
    int next = 0;
    engine.generate_continuous([&](size_t room) -> std::shared_ptr<GenerationJob> {
        if (next == count || prompts[next].size() + limits[next] + Qwen4DecodeEngine::kMaxDecodeM > room) {
            return {};
        }
        return jobs[next++];
    });
    if (next != count) return false;
    bool ok = true;
    for (int i = 0; i < count; ++i) {
        if (futures[i].wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        try {
            auto result = futures[i].get();
            if (i == 3) serial[i].resize(7);
            ok &= i != 5 && result.batched_decode_tokens > 0 && result.tokens == streamed[i];
        } catch (const std::runtime_error& e) {
            ok &= i == 5 && std::string(e.what()) == "test callback";
            serial[i].resize(3);
        }
        if (streamed[i] != serial[i]) {
            std::printf("[CONTINUOUS] request %d differs from serial\n", i);
            ok = false;
        }
    }
    engine.clear_prefix_cache();
    ok &= engine.prefix_cache_stats().kv_pages_used == 0;
    std::printf("[CONTINUOUS] mixed sampling, cancellation, refill, page release %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    print_device_summary(0);
    std::printf("--------------------------------------------------------------------------------\n");

    const std::string tmp_engram = "build/test_engram.bin";
    bool ok = test_engram_uring_and_lru(tmp_engram);
    ok &= test_trellis_preload(tmp_engram);

    // Attach TieredEngramStore to full 40-layer Qwen4DecodeEngine
    EngramConfig ecfg;
    ecfg.lru_cache_bytes = 8ULL << 20;
    TieredEngramStore store;
    store.init(tmp_engram, 16384, ecfg);

    Qwen4ModelConfig mcfg;
    mcfg.num_layers = 40;
    mcfg.max_seq_len = 4096;
    mcfg.max_decode_batch = 4;

    Qwen4DecodeEngine engine;
    engine.init_synthetic_40layer(mcfg, &store);

    auto t_eager = engine.benchmark_decode(3, 20, /*use_hip_graph=*/false);
    auto t_graph = engine.benchmark_decode(3, 20, /*use_hip_graph=*/true);

    std::printf("[QWEN4_40L_EAGER]  40 layers + lm_head + async Engram: %6.2f ms/tok (%6.1f tok/s)\n",
                t_eager.total_ms, t_eager.tok_per_sec);
    std::printf("[QWEN4_40L_GRAPH]  40 layers + lm_head + async Engram: %6.2f ms/tok (%6.1f tok/s) (%.2fx)\n",
                t_graph.total_ms, t_graph.tok_per_sec, t_eager.total_ms / t_graph.total_ms);

    ok &= test_continuous_decode(engine);
    std::filesystem::remove(tmp_engram);
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("PHASE 3 SUITE: %s\n", ok ? "ALL PASSED" : "FAILED");
    return ok ? 0 : 1;
}
