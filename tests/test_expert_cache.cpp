// Expert RAM offload: after any sequence of resolves, every expert must still be readable, intact,
// at the place its tables name, and the requested experts must be in VRAM whenever a slot exists.
// The MoE kernels must then produce the same bits as with every expert in VRAM.

#include "core/hip_graph.hpp"
#include "core/hip_utils.hpp"
#include "model/expert_store.hpp"
#include "moe_fixture.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace qwen4;

namespace {

constexpr int kLayers = 5;
constexpr int kExperts = 64;
constexpr int kCount = kLayers * kExperts;

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

uint32_t word(int id, uint32_t i) { return static_cast<uint32_t>(id + 1) * 2654435761u ^ (i * 40503u + 17u); }

struct Tables {
    std::vector<uint2> gate, up, down;
    std::vector<int32_t> slot;
};

struct Rig {
    ExpertStore store;
    std::vector<ExpertShape> shapes;
    hipStream_t stream = nullptr;
    int32_t* d_ids = nullptr;

    // Three sizes; gate/up and down vary separately, like EXL3-KFC.
    explicit Rig(double host_share) {
        size_t total = 0;
        for (int id = 0; id < kCount; ++id) {
            const uint32_t g = (id * 7 % 5 < 2) ? 4096 : 6144;
            const uint32_t d = (id * 11 % 3 == 0) ? 8192 : 4096;
            shapes.push_back({g, d, g == 4096 ? 2 : 3, d == 4096 ? 2 : 4});
            total += shapes.back().blob_u32() * size_t{4};
        }
        store.init(kLayers, kExperts, shapes, static_cast<size_t>(total * host_share));
        for (int id = 0; id < kCount; ++id) {
            const auto& s = shapes[id];
            std::vector<uint32_t> blob(s.blob_u32());
            for (uint32_t i = 0; i < blob.size(); ++i) blob[i] = word(id, i);
            store.load(id / kExperts, id % kExperts, blob.data(), blob.data() + s.gate_u32, blob.data() + 2 * s.gate_u32);
        }
        store.finish();
        HIP_CHECK(hipStreamCreate(&stream));
        HIP_CHECK(hipMalloc(&d_ids, kExpertCacheMaxAssign * sizeof(int32_t)));
    }
    ~Rig() {
        (void)hipFree(d_ids);
        (void)hipStreamDestroy(stream);
    }

    void resolve(int layer, const std::vector<int32_t>& ids) {
        HIP_CHECK(hipMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        expert_cache_resolve(store.args(), layer, d_ids, static_cast<int>(ids.size()), stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    Tables tables() const {
        Tables t{std::vector<uint2>(kCount), std::vector<uint2>(kCount), std::vector<uint2>(kCount), std::vector<int32_t>(kCount)};
        const auto& a = store.args();
        HIP_CHECK(hipMemcpy(t.gate.data(), a.gate_meta, kCount * sizeof(uint2), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(t.up.data(), a.up_meta, kCount * sizeof(uint2), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(t.down.data(), a.down_meta, kCount * sizeof(uint2), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(t.slot.data(), a.expert_slot, kCount * sizeof(int32_t), hipMemcpyDeviceToHost));
        return t;
    }

    // Tables agree with each other, no two blobs overlap, and every word of every expert is intact.
    bool intact() const {
        const Tables t = tables();
        std::set<std::pair<bool, uint32_t>> used;
        for (int id = 0; id < kCount; ++id) {
            const auto& s = shapes[id];
            const bool host = (t.gate[id].y & kExpertHostBit) != 0;
            if (host != (t.slot[id] < 0)) return false;
            if (t.up[id].x != t.gate[id].x + s.gate_u32 || t.down[id].x != t.gate[id].x + 2 * s.gate_u32) return false;
            const uint32_t flag = host ? kExpertHostBit : 0u;
            if (t.gate[id].y != (s.gate_bpw | flag) || t.up[id].y != (s.gate_bpw | flag) || t.down[id].y != (s.down_bpw | flag)) return false;
            for (uint32_t w = 0; w < s.blob_u32(); w += kExpertChunkU32) {
                if (!used.insert({host, t.gate[id].x + w}).second) return false;
            }
            std::vector<uint32_t> got(s.blob_u32());
            const uint32_t* base = host ? store.args().host : store.args().vram;
            HIP_CHECK(hipMemcpy(got.data(), base + t.gate[id].x, got.size() * 4, hipMemcpyDefault));
            for (uint32_t i = 0; i < got.size(); ++i) {
                if (got[i] != word(id, i)) return false;
            }
        }
        return true;
    }
};

void test_random(double share, int steps, const char* name) {
    Rig r(share);
    std::mt19937 rng(7);
    bool resident = true, intact = r.intact();
    // The smallest number of slots any size has; below it a call is always fully served.
    std::map<uint32_t, int> slots;
    const Tables t0 = r.tables();
    for (int id = 0; id < kCount; ++id) slots[r.shapes[id].blob_u32()] += t0.slot[id] >= 0;
    for (int s = 0; s < steps; ++s) {
        const int layer = s % kLayers;
        const int rows = 1 + static_cast<int>(rng() % 4);
        std::vector<int32_t> ids;
        for (int m = 0; m < rows; ++m) {
            std::set<int32_t> row;
            while (row.size() < 8) row.insert(static_cast<int32_t>(std::min(rng() % kExperts, rng() % kExperts)));
            ids.insert(ids.end(), row.begin(), row.end());
        }
        r.resolve(layer, ids);
        const Tables t = r.tables();
        std::map<uint32_t, std::set<int>> wanted;
        for (int e : ids) wanted[r.shapes[layer * kExperts + e].blob_u32()].insert(layer * kExperts + e);
        for (const auto& [size, set] : wanted) {
            const int in = static_cast<int>(std::count_if(set.begin(), set.end(), [&](int id) { return t.slot[id] >= 0; }));
            resident &= in == std::min<int>(static_cast<int>(set.size()), slots[size]);
        }
        if (s % 40 == 39) intact &= r.intact();
    }
    intact &= r.intact();
    unsigned long long st[kExpertCacheStatWords];
    r.store.take_stats(r.stream, st);
    std::printf("  %s: %llu hits, %llu misses, %llu swaps\n", name, st[0], st[1], st[2]);
    check(resident, (std::string(name) + ": requested experts are resident").c_str());
    check(intact, (std::string(name) + ": every expert is intact and stored once").c_str());
    check(st[1] > 0 && st[2] > 0 && st[3] == static_cast<unsigned long long>(steps), (std::string(name) + ": counters").c_str());
}

// One expert per call leaves a single valid choice, so residency must follow an exact LRU.
void test_lru_order(unsigned long long start, const char* name) {
    Rig r(0.5);
    HIP_CHECK(hipMemcpy(r.store.args().epoch, &start, sizeof(start), hipMemcpyHostToDevice));
    std::vector<uint64_t> last(kCount, 0);
    Tables t = r.tables();
    std::vector<int32_t> slot = t.slot;
    std::mt19937 rng(3);
    bool ok = true;
    for (uint64_t s = 1; s <= 600 && ok; ++s) {
        const int id = static_cast<int>(rng() % kCount);
        if (slot[id] < 0) {
            int victim = -1;
            for (int v = 0; v < kCount; ++v) {
                if (slot[v] < 0 || r.shapes[v].blob_u32() != r.shapes[id].blob_u32()) continue;
                // Ties exist only among never-used slots; the kernel takes the highest index.
                if (victim < 0 || last[v] < last[victim] || (last[v] == last[victim] && slot[v] > slot[victim])) victim = v;
            }
            slot[id] = slot[victim];
            slot[victim] = -1;
            last[victim] = 0;
        }
        last[id] = s;
        r.resolve(id / kExperts, {id % kExperts});
        ok = r.tables().slot == slot;
    }
    check(ok, name);
}

// A budget that rounds to no expert at all must leave the store off instead of paying for an empty host arena.
void test_tiny_budget() {
    std::vector<ExpertShape> shapes(kCount, ExpertShape{4096, 4096, 2, 2});
    const size_t blob = shapes[0].blob_u32() * size_t{4};
    ExpertStore store;
    store.init(kLayers, kExperts, shapes, blob / 4);
    const bool off = !store.enabled() && store.host_bytes() == 0 && store.vram_bytes() == 0;
    store.init(kLayers, kExperts, shapes, blob);
    check(off && store.enabled() && store.host_bytes() == blob, "a budget below one expert disables the store");
}

// The per-expert kernels read all three tables; a missing one must throw instead of reaching the GPU.
void test_missing_tables() {
    MoeFixture f(5, std::vector<int>(MoeFixture::E, 3), std::vector<int>(MoeFixture::E, 3));
    f.random_input(16);
    bool ok = true;
    for (int missing = 0; missing < 3; ++missing) {
        MoeLayerExl3Gpu layer = f.layer;
        layer.mixed = true;
        (missing == 0 ? layer.gu_meta : missing == 1 ? layer.up_meta : layer.down_meta) = nullptr;
        int thrown = 0;
        try { f.decode(layer, 1); } catch (const std::invalid_argument&) { ++thrown; }
        try { f.prefill(layer, 16); } catch (const std::invalid_argument&) { ++thrown; }
        ok &= thrown == 2;
    }
    check(ok, "decode and prefill reject a missing per-expert table");
}

// Mixed bit widths, decode and prefill, against the same layer with all experts in VRAM. Decode also
// runs from one captured graph per row count, as in the engine, with the cache state changing between replays.
void test_moe_output(double share, const char* name) {
    constexpr int E = MoeFixture::E;
    const int gate_choices[] = {2, kExl3Bpw2_5, 3, kExl3Bpw3_5, 4};
    const int down_choices[] = {2, kExl3Bpw2_5, 3, kExl3Bpw3_5, 4, 5};
    std::vector<int> gate(E), down(E);
    std::mt19937 rng(5);
    for (int e = 0; e < E; ++e) {
        gate[e] = gate_choices[rng() % 5];
        down[e] = down_choices[rng() % 6];
    }
    MoeFixture f(5, gate, down);

    ExpertStore store;
    std::vector<ExpertShape> shapes;
    size_t total = 0;
    for (int e = 0; e < E; ++e) {
        shapes.push_back({static_cast<uint32_t>(f.gate[e].size() / 2), static_cast<uint32_t>(f.down[e].size() / 2), gate[e], down[e]});
        total += shapes.back().blob_u32() * size_t{4};
    }
    store.init(1, E, shapes, static_cast<size_t>(total * share));
    for (int e = 0; e < E; ++e) store.load(0, e, f.gate[e].data(), f.up[e].data(), f.down[e].data());
    store.finish();
    MoeLayerExl3Gpu offloaded = f.layer;
    store.attach(0, offloaded);

    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));
    HipGraphRunner graph[5];
    for (int m = 1; m <= 4; ++m) {
        graph[m].capture(stream, [&](hipStream_t s) { moe_decode_exl3_batch(offloaded, f.d_x, f.d_y, f.decode_scratch, m, s); });
    }
    bool decode_ok = true, graph_ok = true, prefill_ok = true;
    for (int step = 0; step < 60; ++step) {
        const int m = 1 + step % 4;
        f.random_input(m);
        const auto want = f.decode(f.layer, m);
        decode_ok &= MoeFixture::plausible(want);
        if (step % 3 == 0) {
            decode_ok &= f.decode(offloaded, m) == want;
        } else {
            graph_ok &= f.output(m, [&] { graph[m].launch(stream); }) == want;
        }
        if (step % 20 == 19) {
            for (int rows : {16, 65, 512, MoePrefillScratch::kMaxPrefillM}) {
                f.random_input(rows);
                const auto all_vram = f.prefill(f.layer, rows);
                prefill_ok &= MoeFixture::plausible(all_vram) && f.prefill(offloaded, rows) == all_vram;
            }
        }
    }
    unsigned long long st[kExpertCacheStatWords];
    store.take_stats(stream, st);
    std::printf("  %s: %llu hits, %llu misses, %llu swaps\n", name, st[0], st[1], st[2]);
    check(st[2] > 0 && st[3] == 60, (std::string(name) + ": decode swapped experts, prefill did not").c_str());
    check(decode_ok, (std::string(name) + ": decode output matches all-VRAM").c_str());
    check(graph_ok, (std::string(name) + ": replayed graph output matches all-VRAM").c_str());
    check(prefill_ok, (std::string(name) + ": prefill output matches all-VRAM").c_str());
    for (auto& g : graph) g.reset();
    HIP_CHECK(hipStreamDestroy(stream));
}

}  // namespace

int main() {
    test_random(0.25, 400, "25% in RAM");
    test_random(0.6, 400, "60% in RAM");
    test_random(1.0, 200, "one VRAM slot per size");
    test_lru_order(0, "eviction order is exact LRU across layers");
    test_lru_order((1ull << 32) - 30, "eviction order survives the 32-bit wrap of the clock");
    test_tiny_budget();
    test_missing_tables();
    test_moe_output(0.5, "MoE, 50% in RAM");
    test_moe_output(1.0, "MoE, one VRAM slot per size");
    std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILURES");
    return g_failures == 0 ? 0 : 1;
}
