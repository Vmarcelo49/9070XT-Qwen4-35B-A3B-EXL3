// KV streaming: decode attention must read exactly the same K/V through the resident
// VRAM page ring (src/kernels/kv_ring.hip, src/model/kv_stream.cpp) as straight from
// the host-backed pool. Every step runs the sparse attention kernel twice, once on the
// ring view and once on the pool view, and requires bit-identical outputs.
//
// Covered: M=1 and M=2..4 steps (shared and per-token selections), speculative-decode
// style rollbacks that rewrite the open pages, appends that bypass the resolver, a
// permuted page table, a ring much smaller than the selected range (evictions), whole
// ring invalidation, and a positive control that must detect a stale ring copy.

#include "core/hip_utils.hpp"
#include "kernels/qsa_attention.hpp"
#include "model/kv_stream.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace qwen4;

namespace {

constexpr int kLayers = 4;          // layer 3 is the only QSA layer (interval 4)
constexpr int kQsaLayer = 3;
constexpr int kMaxPages = 4096;     // 65536 tokens
constexpr int kMaxRows = 4;

QsaConfig g_cfg;
int g_page_groups = 0;              // Int4Group32 groups per page
int g_token_groups = 0;             // groups per token (all KV heads)
size_t g_token_bytes = 0;

uint16_t f32_to_f16(float x) {
    _Float16 h = static_cast<_Float16>(x);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

struct Rig {
    hipStream_t stream = nullptr;
    KvStream kv;
    Int4Group32* pool_k = nullptr;
    Int4Group32* pool_v = nullptr;
    int32_t* d_pt = nullptr;
    std::vector<int32_t> pt;
    QsaStepMeta* d_meta = nullptr;
    int32_t* d_sel = nullptr;
    __half* d_q = nullptr;
    float* d_split_o = nullptr;
    float* d_split_ml = nullptr;
    __half* d_out_ring = nullptr;
    __half* d_out_pool = nullptr;
    std::mt19937 rng{12345};
    std::vector<int> hot;           // slowly drifting set of "important" old blocks
    long long steps = 0, compared = 0, mismatched = 0;
};

// Fresh random K/V bytes for logical tokens [pos, pos + n) of both pools.
void write_tokens(Rig& r, int pos, int n) {
    HIP_CHECK(hipStreamSynchronize(r.stream));  // nothing may still read these tokens
    std::uniform_real_distribution<float> sc(0.02f, 0.08f);
    std::uniform_int_distribution<int> byte(0, 255);
    std::vector<uint8_t> buf(g_token_bytes);
    for (int t = pos; t < pos + n; ++t) {
        const int page = t / g_cfg.page_tokens;
        const int off = t % g_cfg.page_tokens;
        const size_t group0 = (static_cast<size_t>(r.pt[page]) * g_cfg.page_tokens + off) * g_token_groups;
        for (int kv = 0; kv < 2; ++kv) {
            for (int g = 0; g < g_token_groups; ++g) {
                uint8_t* p = buf.data() + static_cast<size_t>(g) * sizeof(Int4Group32);
                const uint16_t s = f32_to_f16(sc(r.rng));
                std::memcpy(p, &s, 2);
                for (int b = 2; b < static_cast<int>(sizeof(Int4Group32)); ++b) p[b] = static_cast<uint8_t>(byte(r.rng));
            }
            Int4Group32* dst = (kv == 0 ? r.pool_k : r.pool_v) + group0;
            HIP_CHECK(hipMemcpy(dst, buf.data(), g_token_bytes, hipMemcpyHostToDevice));
        }
    }
}

// Sorted selection of min(seq_len / 4, budget) complete blocks plus the tail block.
std::vector<int32_t> make_selection(Rig& r, int seq_len) {
    const int budget = g_cfg.indexer_block_budget;
    const int complete = seq_len >> 2;
    const bool tail = (seq_len & 3) != 0;
    std::vector<int32_t> sel;
    if (complete <= budget) {
        sel.resize(static_cast<size_t>(complete));
        std::iota(sel.begin(), sel.end(), 0);
    } else {
        std::vector<char> pick(static_cast<size_t>(complete), 0);
        int n = 0;
        for (int b = complete - 1; b >= 0 && n < 48; --b) { pick[b] = 1; ++n; }
        for (int h : r.hot) {
            if (h < complete && !pick[h] && n < budget) { pick[h] = 1; ++n; }
        }
        std::uniform_int_distribution<int> any(0, complete - 1);
        while (n < budget) {
            const int b = any(r.rng);
            if (!pick[b]) { pick[b] = 1; ++n; }
        }
        for (int b = 0; b < complete; ++b) if (pick[b]) sel.push_back(b);
    }
    if (tail) sel.push_back(complete);
    return sel;
}

void drift_hot(Rig& r, int max_block) {
    if (max_block <= 0) return;
    std::uniform_int_distribution<int> any(0, max_block - 1);
    if (r.hot.empty()) {
        r.hot.resize(400);
        for (int& h : r.hot) h = any(r.rng);
        return;
    }
    std::uniform_int_distribution<int> idx(0, static_cast<int>(r.hot.size()) - 1);
    for (int i = 0; i < 20; ++i) r.hot[idx(r.rng)] = any(r.rng);
}

void attention(Rig& r, const KvStream::View& v, int M, int sel_stride, __half* out) {
    qsa_sparse_flash_decode_int4_batch_devpos(
        r.d_q, v.page_table, v.k, v.v, r.d_sel, r.d_meta, M,
        r.d_split_o, r.d_split_ml, out, g_cfg, 32, r.stream, nullptr, sel_stride);
}

// Uploads q, the selections and the step meta for M rows starting at pos.
int stage_step(Rig& r, int pos, int M, std::vector<std::vector<int32_t>>* sels_out = nullptr) {
    const int budget = g_cfg.indexer_block_budget;
    const bool per_tok = M > 1 && (((pos + M) >> 2) > budget);
    const int sel_stride = per_tok ? budget + 1 : 0;
    std::vector<std::vector<int32_t>> sels;
    if (per_tok) {
        for (int m = 0; m < M; ++m) sels.push_back(make_selection(r, pos + m + 1));
    } else {
        sels.push_back(make_selection(r, pos + M));  // one selection for all rows
    }
    std::vector<int32_t> flat(static_cast<size_t>(kMaxRows) * (budget + 1), -1);
    for (size_t m = 0; m < sels.size(); ++m) {
        std::copy(sels[m].begin(), sels[m].end(), flat.begin() + static_cast<long>(m) * (budget + 1));
    }
    HIP_CHECK(hipMemcpy(r.d_sel, flat.data(), flat.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    QsaStepMeta meta;
    meta.start_pos = pos;
    meta.start_seq_len = pos + 1;
    meta.complete_groups = (pos + M) / g_cfg.indexer_compress_ratio;
    meta.num_selected = static_cast<int32_t>(sels.back().size());
    HIP_CHECK(hipMemcpy(r.d_meta, &meta, sizeof(meta), hipMemcpyHostToDevice));

    std::uniform_real_distribution<float> qd(-1.0f, 1.0f);
    std::vector<uint16_t> q(static_cast<size_t>(M) * g_cfg.num_q_heads * g_cfg.head_dim);
    for (auto& x : q) x = f32_to_f16(qd(r.rng));
    HIP_CHECK(hipMemcpy(r.d_q, q.data(), q.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    if (sels_out) *sels_out = std::move(sels);
    return sel_stride;
}

// Returns true when ring and pool attention agree bit for bit.
bool ring_step(Rig& r, int pos, int M, bool bypass_resolver = false) {
    write_tokens(r, pos, M);
    const int sel_stride = stage_step(r, pos, M);
    const KvStream::View pool{r.d_pt, r.pool_k, r.pool_v};
    ++r.steps;
    if (bypass_resolver) {          // a writer that does not resolve (like a non-ring path)
        attention(r, pool, M, sel_stride, r.d_out_pool);
        HIP_CHECK(hipStreamSynchronize(r.stream));
        return true;
    }
    const KvStream::View ring = r.kv.resolve(kQsaLayer, r.d_pt, r.pool_k, r.pool_v,
                                             r.d_sel, r.d_meta, M, sel_stride, r.stream);
    if (ring.k == r.pool_k) {
        std::fprintf(stderr, "resolve returned the pool view\n");
        std::exit(2);
    }
    attention(r, ring, M, sel_stride, r.d_out_ring);
    attention(r, pool, M, sel_stride, r.d_out_pool);
    HIP_CHECK(hipStreamSynchronize(r.stream));
    const size_t n = static_cast<size_t>(M) * g_cfg.num_q_heads * g_cfg.head_dim;
    std::vector<uint16_t> a(n), b(n);
    HIP_CHECK(hipMemcpy(a.data(), r.d_out_ring, n * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(b.data(), r.d_out_pool, n * 2, hipMemcpyDeviceToHost));
    ++r.compared;
    const bool same = std::memcmp(a.data(), b.data(), n * 2) == 0;
    if (!same) {
        ++r.mismatched;
        size_t diff = 0;
        for (size_t i = 0; i < n; ++i) diff += (a[i] != b[i]);
        std::fprintf(stderr, "  mismatch at pos=%d M=%d sel_stride=%d: %zu of %zu values differ\n",
                     pos, M, sel_stride, diff, n);
    }
    return same;
}

void new_page_table(Rig& r) {
    r.pt.resize(kMaxPages);
    std::iota(r.pt.begin(), r.pt.end(), 0);
    std::shuffle(r.pt.begin(), r.pt.end(), r.rng);
    HIP_CHECK(hipMemcpy(r.d_pt, r.pt.data(), r.pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
}

// Speculative-decode style walk: M rows per step, 1..M of them accepted.
int decode_walk(Rig& r, int pos, int steps, bool allow_bypass) {
    std::uniform_int_distribution<int> mdist(1, kMaxRows);
    std::uniform_int_distribution<int> pct(0, 99);
    for (int s = 0; s < steps; ++s) {
        drift_hot(r, pos >> 2);
        const int M = mdist(r.rng);
        const bool bypass = allow_bypass && pct(r.rng) < 4;
        ring_step(r, pos, M, bypass);
        std::uniform_int_distribution<int> acc(1, M);
        pos += acc(r.rng);
    }
    return pos;
}

}  // namespace

int main() {
    g_page_groups = g_cfg.page_tokens * g_cfg.num_kv_heads * (g_cfg.head_dim / 32);
    g_token_groups = g_cfg.num_kv_heads * (g_cfg.head_dim / 32);
    g_token_bytes = static_cast<size_t>(g_token_groups) * sizeof(Int4Group32);

    Rig r;
    HIP_CHECK(hipStreamCreate(&r.stream));
    KvStream::Options o;
    o.num_layers = kLayers;
    o.full_attention_interval = 4;
    o.host_layers = 1;
    o.resident_tokens = 1;          // clamps to the minimum ring: capacity + 8 pages
    o.ring_allowed = true;
    o.max_pages = kMaxPages;
    o.page_tokens = g_cfg.page_tokens;
    o.page_groups = g_page_groups;
    o.max_rows = kMaxRows;
    o.block_budget = g_cfg.indexer_block_budget;
    r.kv.init(o);
    if (!r.kv.host_backed(kQsaLayer) || !r.kv.ring_enabled()) {
        std::fprintf(stderr, "KvStream did not set up a host-backed layer with a ring\n");
        return 2;
    }
    r.pool_k = r.kv.host_k(kQsaLayer);
    r.pool_v = r.kv.host_v(kQsaLayer);

    const size_t pool_bytes = static_cast<size_t>(kMaxPages) * g_page_groups * sizeof(Int4Group32);
    {
        // Random but valid K/V everywhere, as if a long earlier request had written it.
        std::vector<uint8_t> fill(pool_bytes);
        std::uniform_real_distribution<float> sc(0.02f, 0.08f);
        std::uniform_int_distribution<int> byte(0, 255);
        for (int kv = 0; kv < 2; ++kv) {
            for (size_t g = 0; g < pool_bytes / sizeof(Int4Group32); ++g) {
                uint8_t* p = fill.data() + g * sizeof(Int4Group32);
                const uint16_t s = f32_to_f16(sc(r.rng));
                std::memcpy(p, &s, 2);
                for (int b = 2; b < static_cast<int>(sizeof(Int4Group32)); ++b) p[b] = static_cast<uint8_t>(byte(r.rng));
            }
            HIP_CHECK(hipMemcpy(kv == 0 ? r.pool_k : r.pool_v, fill.data(), pool_bytes, hipMemcpyHostToDevice));
        }
    }
    HIP_CHECK(hipMalloc(&r.d_pt, kMaxPages * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&r.d_meta, sizeof(QsaStepMeta)));
    HIP_CHECK(hipMalloc(&r.d_sel, static_cast<size_t>(kMaxRows) * (g_cfg.indexer_block_budget + 1) * sizeof(int32_t)));
    const size_t q_elems = static_cast<size_t>(kMaxRows) * g_cfg.num_q_heads * g_cfg.head_dim;
    HIP_CHECK(hipMalloc(&r.d_q, q_elems * sizeof(__half)));
    HIP_CHECK(hipMalloc(&r.d_out_ring, q_elems * sizeof(__half)));
    HIP_CHECK(hipMalloc(&r.d_out_pool, q_elems * sizeof(__half)));
    HIP_CHECK(hipMalloc(&r.d_split_o, static_cast<size_t>(kMaxRows) * g_cfg.num_q_heads * 32 * 256 * sizeof(float)));
    HIP_CHECK(hipMalloc(&r.d_split_ml, static_cast<size_t>(kMaxRows) * g_cfg.num_q_heads * 32 * 2 * sizeof(float)));

    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-64s %s\n", what, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    };

    // 1. Short context: every block selected, shared selections, the ring holds it all.
    new_page_table(r);
    r.kv.invalidate(r.stream, /*reset_stats=*/true, /*sync=*/true);
    long long before = r.mismatched;
    int pos = decode_walk(r, 1, 300, /*allow_bypass=*/true);
    check(r.mismatched == before, "short context, M=1..4, shared selections, bypass appends");

    // 2. Long context after a bulk (WMMA-like) prefill: per-token selections spread over
    //    ~2500 pages, more than the 2060-page ring holds, so the clock evicts.
    pos = 40000;
    r.kv.invalidate(r.stream, /*reset_stats=*/false, /*sync=*/false);  // what prefill_chunk_wmma does
    before = r.mismatched;
    pos = decode_walk(r, pos, 400, /*allow_bypass=*/true);
    unsigned long long st2[kKvRingStatWords] = {};
    r.kv.read_stats(r.stream, st2);
    std::printf("  phase 2 so far: hits=%llu misses=%llu evictions=%llu unresolved=%llu\n",
                st2[0], st2[1], st2[4], st2[2]);
    check(r.mismatched == before && st2[4] > 0 && st2[2] == 0,
          "long context, per-token selections, evictions, rollbacks");

    // 3. Positive control: change a resident, closed page in the pool behind the ring's
    //    back. The next step must see the stale copy; invalidation must fix it.
    {
        write_tokens(r, pos, 1);
        std::vector<std::vector<int32_t>> sels;
        int sel_stride = stage_step(r, pos, 1, &sels);
        KvStream::View ring = r.kv.resolve(kQsaLayer, r.d_pt, r.pool_k, r.pool_v, r.d_sel, r.d_meta, 1,
                                           sel_stride, r.stream);
        attention(r, ring, 1, sel_stride, r.d_out_ring);
        HIP_CHECK(hipStreamSynchronize(r.stream));
        // Rewrite the tokens of a selected page far below the open page.
        int victim_block = -1;
        for (int32_t b : sels[0]) {
            if ((b << 2) / g_cfg.page_tokens < pos / g_cfg.page_tokens - 4) { victim_block = b; break; }
        }
        const int victim_page = (victim_block << 2) / g_cfg.page_tokens;
        write_tokens(r, victim_page * g_cfg.page_tokens, g_cfg.page_tokens);
        // Same selection again (re-upload meta/selection, new q).
        std::vector<int32_t> flat(static_cast<size_t>(kMaxRows) * (g_cfg.indexer_block_budget + 1), -1);
        std::copy(sels[0].begin(), sels[0].end(), flat.begin());
        HIP_CHECK(hipMemcpy(r.d_sel, flat.data(), flat.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        ring = r.kv.resolve(kQsaLayer, r.d_pt, r.pool_k, r.pool_v, r.d_sel, r.d_meta, 1, sel_stride, r.stream);
        attention(r, ring, 1, sel_stride, r.d_out_ring);
        attention(r, KvStream::View{r.d_pt, r.pool_k, r.pool_v}, 1, sel_stride, r.d_out_pool);
        HIP_CHECK(hipStreamSynchronize(r.stream));
        const size_t n = static_cast<size_t>(g_cfg.num_q_heads) * g_cfg.head_dim;
        std::vector<uint16_t> a(n), b(n);
        HIP_CHECK(hipMemcpy(a.data(), r.d_out_ring, n * 2, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(b.data(), r.d_out_pool, n * 2, hipMemcpyDeviceToHost));
        check(victim_block >= 0 && std::memcmp(a.data(), b.data(), n * 2) != 0,
              "positive control: stale ring copy is detected");
        r.kv.invalidate(r.stream, /*reset_stats=*/false, /*sync=*/false);
        ring = r.kv.resolve(kQsaLayer, r.d_pt, r.pool_k, r.pool_v, r.d_sel, r.d_meta, 1, sel_stride, r.stream);
        attention(r, ring, 1, sel_stride, r.d_out_ring);
        HIP_CHECK(hipStreamSynchronize(r.stream));
        HIP_CHECK(hipMemcpy(a.data(), r.d_out_ring, n * 2, hipMemcpyDeviceToHost));
        check(std::memcmp(a.data(), b.data(), n * 2) == 0, "positive control: invalidate() restores it");
    }

    // 4. New request: new page table (prefix restore), reset, decode again.
    new_page_table(r);
    r.kv.invalidate(r.stream, /*reset_stats=*/true, /*sync=*/true);
    before = r.mismatched;
    pos = decode_walk(r, 20000, 300, /*allow_bypass=*/false);
    check(r.mismatched == before, "new request with a permuted page table");

    unsigned long long st[kKvRingStatWords] = {};
    r.kv.read_stats(r.stream, st);
    check(st[2] == 0 && st[0] > 0 && st[1] > 0, "ring counters: hits and misses seen, nothing unresolved");
    std::fflush(stdout);
    r.kv.print_stats(r.stream);
    std::printf("steps=%lld compared=%lld mismatched=%lld\n", r.steps, r.compared, r.mismatched);
    std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILED");
    return failures == 0 ? 0 : 1;
}
