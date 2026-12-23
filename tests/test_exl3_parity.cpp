#include "core/hip_utils.hpp"
#include "kernels/exl3_codebook.cuh"
#include "kernels/exl3_gemv.hpp"
#include "kernels/exl3_wmma.hpp"
#include "kernels/moe_grouped.hpp"
#include "loader/safetensors.hpp"
#include "moe_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qwen4;

namespace {

void wht_128_cpu(std::vector<float>& vec) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const size_t n = vec.size();
    for (size_t base = 0; base < n; base += 128) {
        for (size_t len = 1; len < 128; len <<= 1) {
            for (size_t i = base; i < base + 128; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    float a = vec[i + j];
                    float b = vec[i + j + len];
                    vec[i + j]       = a + b;
                    vec[i + j + len] = a - b;
                }
            }
        }
        for (size_t i = base; i < base + 128; ++i) {
            vec[i] *= kInvSqrt128;
        }
    }
}

bool test_reconstruct_bit_exact(int K, int N, int bpw, Exl3Codebook cb = Exl3Codebook::Mcg) {
    std::mt19937 rng(42 + bpw * 100 + K + N + static_cast<int>(cb) * 777);
    const size_t tile_u16 = static_cast<size_t>(exl3_tile_u16(bpw));
    const size_t num_u16 = static_cast<size_t>(K / 16) * (N / 16) * tile_u16;
    std::vector<uint16_t> h_trellis(num_u16);
    for (auto& v : h_trellis) v = static_cast<uint16_t>(rng());

    // CPU reference
    std::vector<uint16_t> h_ref(static_cast<size_t>(K) * N);
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;
    for (int kb = 0; kb < tiles_k; ++kb) {
        for (int nb = 0; nb < tiles_n; ++nb) {
            uint16_t tile[16][16];
            const uint16_t* tptr =
                h_trellis.data() + (static_cast<size_t>(kb) * tiles_n + nb) * tile_u16;
            reconstruct_tile_host(tptr, bpw, cb, tile);
            for (int r = 0; r < 16; ++r) {
                for (int c = 0; c < 16; ++c) {
                    h_ref[static_cast<size_t>(kb * 16 + r) * N + (nb * 16 + c)] = tile[r][c];
                }
            }
        }
    }

    // GPU reconstruct
    uint16_t* d_trellis = nullptr;
    __half* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_trellis, num_u16 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_out, static_cast<size_t>(K) * N * sizeof(__half)));
    HIP_CHECK(hipMemcpy(d_trellis, h_trellis.data(), num_u16 * sizeof(uint16_t), hipMemcpyHostToDevice));

    exl3_reconstruct_mcg(d_trellis, d_out, K, N, bpw, nullptr, cb);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_gpu(static_cast<size_t>(K) * N);
    HIP_CHECK(hipMemcpy(h_gpu.data(), d_out, h_gpu.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_trellis));
    HIP_CHECK(hipFree(d_out));

    size_t mismatches = 0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_ref[i] != h_gpu[i]) {
            if (mismatches < 5) {
                std::printf("  MISMATCH @ %zu: cpu=0x%04x (%.6f) gpu=0x%04x (%.6f)\n",
                            i, h_ref[i], fp16_bits_to_f32(h_ref[i]),
                            h_gpu[i], fp16_bits_to_f32(h_gpu[i]));
            }
            ++mismatches;
        }
    }
    std::printf("[RECONSTRUCT] cb=%s bpw=%d [%d x %d]: mismatches=%zu %s\n",
                cb == Exl3Codebook::Mul1 ? "mul1" : "mcg",
                bpw, K, N, mismatches, mismatches == 0 ? "PASS" : "FAIL");
    return mismatches == 0;
}

bool test_gemv_parity(int M, int K, int N, int bpw, bool force_splitk, Exl3Codebook cb = Exl3Codebook::Mcg) {
    std::mt19937 rng(1337 + M * 10 + bpw * 100 + N + static_cast<int>(cb) * 555);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    const size_t tile_u16 = static_cast<size_t>(exl3_tile_u16(bpw));
    const size_t num_u16 = static_cast<size_t>(K / 16) * (N / 16) * tile_u16;
    std::vector<uint16_t> h_trellis(num_u16);
    for (auto& v : h_trellis) v = static_cast<uint16_t>(rng());

    std::vector<uint16_t> h_suh(K), h_svh(N), h_x(static_cast<size_t>(M) * K);
    for (int i = 0; i < K; ++i) h_suh[i] = f32_to_fp16_bits((rng() & 1) ? 1.0f : -1.0f);
    for (int i = 0; i < N; ++i) h_svh[i] = f32_to_fp16_bits(dist(rng) * 2.0f);
    for (auto& v : h_x) v = f32_to_fp16_bits(dist(rng));

    // Reconstruct W on CPU
    std::vector<float> W(static_cast<size_t>(K) * N);
    const int tiles_k = K / 16;
    const int tiles_n = N / 16;
    for (int kb = 0; kb < tiles_k; ++kb) {
        for (int nb = 0; nb < tiles_n; ++nb) {
            uint16_t tile[16][16];
            reconstruct_tile_host(
                h_trellis.data() + (static_cast<size_t>(kb) * tiles_n + nb) * tile_u16,
                bpw, cb, tile);
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    W[static_cast<size_t>(kb * 16 + r) * N + (nb * 16 + c)] =
                        fp16_bits_to_f32(tile[r][c]);
        }
    }

    // CPU reference forward
    std::vector<float> y_ref(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<float> xr(K);
        for (int k = 0; k < K; ++k) {
            xr[k] = fp16_bits_to_f32(h_x[m * K + k]) * fp16_bits_to_f32(h_suh[k]);
        }
        wht_128_cpu(xr);
        // Round rotated x to fp16 to match GPU intermediate precision
        for (int k = 0; k < K; ++k) xr[k] = fp16_bits_to_f32(f32_to_fp16_bits(xr[k]));

        std::vector<float> yr(N, 0.0f);
        for (int k = 0; k < K; ++k) {
            float xk = xr[k];
            const float* Wrow = W.data() + static_cast<size_t>(k) * N;
            for (int n = 0; n < N; ++n) yr[n] += xk * Wrow[n];
        }
        wht_128_cpu(yr);
        for (int n = 0; n < N; ++n) {
            y_ref[m * N + n] = yr[n] * fp16_bits_to_f32(h_svh[n]);
        }
    }

    // GPU forward
    uint16_t* d_trellis = nullptr;
    __half *d_suh = nullptr, *d_svh = nullptr, *d_x = nullptr, *d_x_rot = nullptr, *d_y = nullptr;
    float* d_partial = nullptr;

    HIP_CHECK(hipMalloc(&d_trellis, num_u16 * sizeof(uint16_t)));
    HIP_CHECK(hipMalloc(&d_suh, K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_svh, N * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_x, static_cast<size_t>(M) * K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_x_rot, static_cast<size_t>(M) * K * sizeof(__half)));
    HIP_CHECK(hipMalloc(&d_y, static_cast<size_t>(M) * N * sizeof(__half)));
    if (force_splitk) {
        HIP_CHECK(hipMalloc(&d_partial, static_cast<size_t>(M) * 16 * N * sizeof(float)));
    }

    HIP_CHECK(hipMemcpy(d_trellis, h_trellis.data(), num_u16 * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_suh, h_suh.data(), K * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_svh, h_svh.data(), N * sizeof(uint16_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    Exl3LinearGpu layer{d_trellis, d_suh, d_svh, K, N, bpw, cb};
    exl3_gemv_forward(layer, d_x, d_y, d_x_rot, d_partial, M);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> h_y(static_cast<size_t>(M) * N);
    HIP_CHECK(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    bool same_rows = true;
    if (M > 1 && force_splitk && K == 4096 && N == 2048 && cb == Exl3Codebook::Mul1) {
        for (int i = 0; i < M; ++i) {
            exl3_gemv_forward(layer, d_x + i * K, d_y + i * N, d_x_rot, d_partial, 1);
        }
        std::vector<uint16_t> serial(h_y.size());
        HIP_CHECK(hipMemcpy(serial.data(), d_y, serial.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        same_rows = h_y == serial;
        std::printf("[GEMV] M=%d vs serial bit parity %s\n", M, same_rows ? "PASS" : "FAIL");
    }

    HIP_CHECK(hipFree(d_trellis));
    HIP_CHECK(hipFree(d_suh));
    HIP_CHECK(hipFree(d_svh));
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_x_rot));
    HIP_CHECK(hipFree(d_y));
    if (d_partial) HIP_CHECK(hipFree(d_partial));

    double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        double r = y_ref[i];
        double g = fp16_bits_to_f32(h_y[i]);
        double diff = std::abs(r - g);
        if (diff > max_abs) max_abs = diff;
        sum_sq_err += diff * diff;
        sum_sq_ref += r * r;
    }
    double rel_l2 = std::sqrt(sum_sq_err / (sum_sq_ref + 1e-12));
    bool ok = same_rows && (rel_l2 < 2e-3);
    std::printf("[GEMV] cb=%s M=%d bpw=%d [%d x %d] (%s): max_abs=%.6f rel_l2=%.6e %s\n",
                cb == Exl3Codebook::Mul1 ? "mul1" : "mcg",
                M, bpw, K, N, force_splitk ? "splitK" : "single",
                max_abs, rel_l2, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_real_checkpoint(const std::string& model_dir) {
    SafetensorsRepo repo;
    repo.open(model_dir);
    auto prefixes = repo.list_exl3_prefixes();
    std::printf("\n[CHECKPOINT] Opened %zu shards, %zu tensors, %zu EXL3 linear layers\n",
                repo.num_shards(), repo.num_tensors(), prefixes.size());
    if (prefixes.empty()) return false;

    // Verify a few real layers (first, middle, lm_head if present)
    std::vector<std::string> targets;
    targets.push_back(prefixes.front());
    if (prefixes.size() > 10) targets.push_back(prefixes[prefixes.size() / 2]);
    Exl3TensorGroup g;
    if (repo.get_exl3_group("lm_head", g)) targets.push_back("lm_head");

    bool all_ok = true;
    for (const auto& pfx : targets) {
        if (!repo.get_exl3_group(pfx, g)) continue;
        std::printf("  Checking real layer: %s | K=%d N=%d bpw=%d mcg=%d\n",
                    pfx.c_str(), g.K, g.N, g.bpw, g.has_mcg ? 1 : 0);
        // Spot-check first 16x16 tile bit-exactness on real weights
        uint16_t cpu_tile[16][16];
        const uint16_t* tdata = static_cast<const uint16_t*>(repo.data_ptr(*g.trellis));
        const Exl3Codebook cb = g.has_mul1 ? Exl3Codebook::Mul1 : Exl3Codebook::Mcg;
        reconstruct_tile_host(tdata, g.bpw, cb, cpu_tile);

        uint16_t* d_t = nullptr;
        __half* d_out = nullptr;
        size_t tile_bytes = static_cast<size_t>(exl3_tile_u16(g.bpw)) * sizeof(uint16_t);
        HIP_CHECK(hipMalloc(&d_t, tile_bytes));
        HIP_CHECK(hipMalloc(&d_out, 16 * 16 * sizeof(__half)));
        HIP_CHECK(hipMemcpy(d_t, tdata, tile_bytes, hipMemcpyHostToDevice));
        exl3_reconstruct_mcg(d_t, d_out, 16, 16, g.bpw, nullptr, cb);
        HIP_CHECK(hipDeviceSynchronize());

        uint16_t gpu_tile[16][16];
        HIP_CHECK(hipMemcpy(gpu_tile, d_out, 16 * 16 * sizeof(uint16_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipFree(d_t));
        HIP_CHECK(hipFree(d_out));

        int mism = 0;
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                if (cpu_tile[r][c] != gpu_tile[r][c]) ++mism;
        std::printf("    tile[0,0] parity: mismatches=%d %s\n", mism, mism == 0 ? "PASS" : "FAIL");
        if (mism != 0) all_ok = false;
    }
    const auto* tensor = repo.find(prefixes.front() + ".trellis");
    if (!tensor) return false;
    repo.unmap_shards();
    repo.unmap_shards();
    try {
        (void)repo.data_ptr(*tensor);
        return false;
    } catch (const std::logic_error&) {
        std::printf("[CHECKPOINT] Released mappings are inaccessible PASS\n");
    }
    return all_ok;
}

// Independent bit-level reference for half-integer KA + 0.5 bpw: position t takes KA bits (even t) or KA + 1
// bits (odd t); its 16-bit state is the window ending at the cumulative bit end, MSB-first across the
// wrapped uint32 stream. Checks the closed-form extractor used by host and device decoders.
bool test_half_bit_reference(int bpw) {
    const int ka = exl3_half_ka(bpw);
    const int words = exl3_tile_u32(bpw);
    std::mt19937 rng(1234 + bpw);
    size_t bad = 0;
    for (int iter = 0; iter < 64; ++iter) {
        std::vector<uint32_t> tile(words);
        for (auto& v : tile) v = static_cast<uint32_t>(rng());
        auto bit = [&](int b) {
            b %= words * 32;
            return (tile[b >> 5] >> (31 - (b & 31))) & 1u;
        };
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t ws[8];
            extract_trellis_lane_half_host(tile.data(), ka, lane, ws);
            for (int j = 0; j < 8; ++j) {
                const int t = lane * 8 + j;
                int end = 0;
                for (int i = 0; i <= t; ++i) end += (i & 1) ? ka + 1 : ka;
                end += words * 32;  // keep the window start non-negative
                uint32_t ref = 0;
                for (int i = 0; i < 16; ++i) ref = (ref << 1) | bit(end - 16 + i);
                if ((ws[j] & 0xffffu) != ref) ++bad;
            }
        }
    }
    std::printf("[%s] half-bit %.1f bpw closed form vs bit-level reference: %zu mismatches\n",
                bad ? "FAIL" : "PASS", bpw / 10.0, bad);
    return bad == 0;
}

// Random EXL3 layer on the device; freed with the object.
struct RandomLayer {
    Exl3LinearGpu w;
    RandomLayer(int K, int N, int bpw, Exl3Codebook cb, std::mt19937& rng) {
        const size_t words = static_cast<size_t>(K / 16) * (N / 16) * exl3_tile_u16(bpw);
        std::vector<uint16_t> trellis(words), suh(K), svh(N);
        for (auto& v : trellis) v = static_cast<uint16_t>(rng());
        for (auto& v : suh) v = f32_to_fp16_bits((rng() & 1) ? 1.0f : -1.0f);
        for (auto& v : svh) v = f32_to_fp16_bits((rng() & 1) ? 0.5f : -0.5f);
        HIP_CHECK(hipMalloc(&buf_, (words + K + N) * sizeof(uint16_t)));
        HIP_CHECK(hipMemcpy(buf_, trellis.data(), words * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(buf_ + words, suh.data(), suh.size() * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(buf_ + words + K, svh.data(), svh.size() * 2, hipMemcpyHostToDevice));
        w = {buf_, reinterpret_cast<__half*>(buf_ + words), reinterpret_cast<__half*>(buf_ + words + K),
             K, N, bpw, cb};
    }
    ~RandomLayer() { (void)hipFree(buf_); }
    RandomLayer(const RandomLayer&) = delete;
    RandomLayer& operator=(const RandomLayer&) = delete;
private:
    uint16_t* buf_ = nullptr;
};

double rel_l2(const __half* d_got, const __half* d_ref, size_t n) {
    std::vector<uint16_t> got(n), ref(n);
    HIP_CHECK(hipMemcpy(got.data(), d_got, n * 2, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(ref.data(), d_ref, n * 2, hipMemcpyDeviceToHost));
    double err = 0.0, sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = fp16_bits_to_f32(got[i]), r = fp16_bits_to_f32(ref[i]);
        err += (g - r) * (g - r);
        sum += r * r;
    }
    return sum > 0.0 ? std::sqrt(err / sum) : 1.0;  // an all-zero reference is a failure
}

__half* random_input(size_t n, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<uint16_t> h(n);
    for (auto& v : h) v = f32_to_fp16_bits(dist(rng));
    __half* d = nullptr;
    HIP_CHECK(hipMalloc(&d, n * 2));
    HIP_CHECK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice));
    return d;
}

// The WMMA prefill path must match the decode GEMV for every mul1 bit width both support.
bool test_wmma_matches_gemv(int M, int bpw) {
    constexpr int K = 2048, N = 512;
    std::mt19937 rng(99 + M + bpw * 1000);
    RandomLayer layer(K, N, bpw, Exl3Codebook::Mul1, rng);
    __half* d_x = random_input(static_cast<size_t>(M) * K, rng);
    __half *d_xr = nullptr, *d_yr = nullptr, *d_wmma = nullptr, *d_gemv = nullptr;
    float* d_partial = nullptr;
    HIP_CHECK(hipMalloc(&d_xr, static_cast<size_t>(M) * K * 2));
    HIP_CHECK(hipMalloc(&d_yr, static_cast<size_t>(M) * N * 2));
    HIP_CHECK(hipMalloc(&d_wmma, static_cast<size_t>(M) * N * 2));
    HIP_CHECK(hipMalloc(&d_gemv, static_cast<size_t>(M) * N * 2));
    HIP_CHECK(hipMalloc(&d_partial, size_t{4} * 16 * N * sizeof(float)));
    exl3_wmma_forward(layer.w, d_x, d_wmma, d_xr, d_yr, M);
    for (int m = 0; m < M; m += 4) {
        exl3_gemv_forward(layer.w, d_x + static_cast<size_t>(m) * K, d_gemv + static_cast<size_t>(m) * N,
                          d_xr, d_partial, std::min(4, M - m));
    }
    HIP_CHECK(hipDeviceSynchronize());
    const double err = rel_l2(d_wmma, d_gemv, static_cast<size_t>(M) * N);
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_xr), static_cast<void*>(d_yr),
                    static_cast<void*>(d_wmma), static_cast<void*>(d_gemv), static_cast<void*>(d_partial)}) {
        HIP_CHECK(hipFree(p));
    }
    const bool ok = err < 2e-3;
    std::printf("[WMMA] mul1 bpw=%d M=%d [%d x %d] vs GEMV: rel_l2=%.6e %s\n", bpw, M, K, N, err, ok ? "PASS" : "FAIL");
    return ok;
}

// exl3_qsa_fused_supported() decides whether the engine takes the fused QSA projection. Every combination
// it accepts must launch and match the separate GEMVs; every other one must throw instead of launching.
bool test_qsa_fused_combinations() {
    constexpr int K = 2048, NQ = 8192, NKV = 512, NI = 640, MAXM = 4;
    std::mt19937 rng(4242);
    __half* d_x = random_input(MAXM * K, rng);
    __half *d_xr = nullptr, *d_out[4]{}, *d_ref[4]{};
    float* d_partial = nullptr;
    const int widths[4] = {NQ, NKV, NKV, NI};
    HIP_CHECK(hipMalloc(&d_xr, MAXM * K * 2));
    HIP_CHECK(hipMalloc(&d_partial, size_t{MAXM} * 16 * NQ * sizeof(float)));
    for (int i = 0; i < 4; ++i) {
        HIP_CHECK(hipMalloc(&d_out[i], static_cast<size_t>(MAXM) * widths[i] * 2));
        HIP_CHECK(hipMalloc(&d_ref[i], static_cast<size_t>(MAXM) * widths[i] * 2));
    }
    int accepted = 0, rejected = 0, bad = 0;
    bool uniform5 = false;
    double worst = 0.0;
    for (Exl3Codebook cb : {Exl3Codebook::Mul1, Exl3Codebook::Mcg}) {
        for (int q : {4, 5, 6}) for (int kv : {4, 5, 6}) for (int idx : {0, 4, 5, 6}) {
            RandomLayer lq(K, NQ, q, cb, rng), lk(K, NKV, kv, cb, rng), lv(K, NKV, kv, cb, rng);
            RandomLayer li(K, NI, idx ? idx : 6, cb, rng);
            const Exl3LinearGpu* w_idx = idx ? &li.w : nullptr;
            const bool supported = exl3_qsa_fused_supported(lq.w, lk.w, lv.w, w_idx);
            if (supported && cb == Exl3Codebook::Mul1 && q == 5 && kv == 5 && idx == 5) uniform5 = true;
            (supported ? accepted : rejected)++;
            for (int M : {1, 4}) {
                bool threw = false;
                try {
                    exl3_qsa_qkv_idx_proj_fused_fp16(lq.w, lk.w, lv.w, w_idx, d_x,
                                                     d_out[0], d_out[1], d_out[2], d_out[3], M);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                bool ok = threw != supported;
                if (ok && supported) {
                    const Exl3LinearGpu* parts[4] = {&lq.w, &lk.w, &lv.w, w_idx};
                    for (int i = 0; i < 4; ++i) {
                        if (!parts[i]) continue;
                        exl3_gemv_forward(*parts[i], d_x, d_ref[i], d_xr, d_partial, M);
                        HIP_CHECK(hipDeviceSynchronize());
                        const double err = rel_l2(d_out[i], d_ref[i], static_cast<size_t>(M) * widths[i]);
                        worst = std::max(worst, err);
                        ok &= err < 2e-3;
                    }
                }
                if (!ok) {
                    ++bad;
                    std::printf("  cb=%s q=%d kv=%d idx=%d M=%d: supported=%d threw=%d FAIL\n",
                                cb == Exl3Codebook::Mul1 ? "mul1" : "mcg", q, kv, idx, M, supported, threw);
                }
            }
        }
    }
    HIP_CHECK(hipFree(d_x));
    HIP_CHECK(hipFree(d_xr));
    HIP_CHECK(hipFree(d_partial));
    for (int i = 0; i < 4; ++i) {
        HIP_CHECK(hipFree(d_out[i]));
        HIP_CHECK(hipFree(d_ref[i]));
    }
    const bool ok = bad == 0 && uniform5;
    std::printf("[QSA FUSED] %d combinations match the separate GEMVs (worst rel_l2=%.3e), %d rejected: %s\n",
                accepted, worst, rejected, ok ? "PASS" : "FAIL");
    return ok;
}

// A uniform mul1 layer with a routed bit width the kernels cannot decode must throw. It used to run
// the per-expert table kernels, which skipped the unknown width and returned zeros.
bool test_moe_rejects_unsupported_bpw() {
    static uint2 meta[256]{};  // never dereferenced: the check comes before the first launch
    int bad = 0;
    auto throws = [&](int gate, int down) {
        MoeLayerExl3Gpu layer;
        layer.codebook = Exl3Codebook::Mul1;
        layer.shared_bpw = 5;
        layer.gate_bpw = layer.up_bpw = gate;
        layer.down_bpw = down;
        layer.gu_meta = layer.up_meta = layer.down_meta = meta;
        MoeDecodeScratch decode;
        MoePrefillScratch prefill;
        int n = 0;
        try { moe_decode_exl3_batch(layer, nullptr, nullptr, decode, 1); } catch (const std::invalid_argument&) { ++n; }
        try { moe_prefill_wmma_exl3(layer, nullptr, nullptr, prefill, 16); } catch (const std::invalid_argument&) { ++n; }
        return n == 2;
    };
    const int cases[][2] = {{5, 3}, {6, 4}, {8, 4}, {3, 6}, {4, 8}, {kExl3BpwMixed, 3}};
    for (const auto& c : cases) {
        if (!throws(c[0], c[1])) {
            ++bad;
            std::printf("  gate=%d down=%d was not rejected FAIL\n", c[0], c[1]);
        }
    }
    std::printf("[MOE] unsupported uniform mul1 bpw rejected by decode and prefill: %s\n", bad ? "FAIL" : "PASS");
    return bad == 0;
}

// Every uniform mul1 (shared, gate/up, down) combination with a dedicated decode instance must match the
// per-expert table kernels bit for bit.
bool test_moe_uniform_matches_table() {
    bool ok = true;
    const int combos[][3] = {{5, kExl3Bpw2_5, kExl3Bpw2_5}, {5, 3, 3}, {4, 4, 4}, {4, 2, 2}};
    for (const auto& c : combos) {
        MoeFixture f(c[0], std::vector<int>(MoeFixture::E, c[1]), std::vector<int>(MoeFixture::E, c[2]));
        MoeLayerExl3Gpu table = f.layer;
        table.mixed = true;
        for (int m = 1; m <= 4; ++m) {
            f.random_input(m);
            const auto a = f.decode(f.layer, m);
            const auto b = f.decode(table, m);
            const bool pass = a == b && MoeFixture::plausible(a);
            std::printf("[MOE] uniform (%d,%d,%d) M=%d vs per-expert table: %s\n", c[0], c[1], c[2], m, pass ? "PASS" : "FAIL");
            ok &= pass;
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    print_device_summary(0);
    bool all_ok = true;

    const int bpws[] = {2, 3, 4, 6, 8};
    for (int bpw : bpws) {
        all_ok &= test_reconstruct_bit_exact(128, 128, bpw);
    }

    for (int bpw : bpws) {
        all_ok &= test_gemv_parity(1, 512, 512, bpw, true);
        all_ok &= test_gemv_parity(1, 512, 512, bpw, false);
        all_ok &= test_gemv_parity(4, 512, 512, bpw, true);
    }
    // Split-K reductions for the DeltaNet output and HC down projections.
    for (int m : {3, 4}) {
        all_ok &= test_gemv_parity(m, 4096, 2048, 6, true);
        all_ok &= test_gemv_parity(m, 8192, 256, 8, true);
    }
    // Exact Qwen4 MoE shapes
    all_ok &= test_gemv_parity(1, 2048, 512, 2, true);
    all_ok &= test_gemv_parity(1, 512, 2048, 4, true);
    all_ok &= test_gemv_parity(4, 2048, 512, 2, true);
    all_ok &= test_gemv_parity(1, 2048, 2048, 6, false);

    all_ok &= test_half_bit_reference(kExl3Bpw2_5);
    all_ok &= test_half_bit_reference(kExl3Bpw3_5);

    // EXL3 v3 mul1 + 2.5/3.5/4/5/6/8 bpw bit-exact parity
    for (int bpw : {kExl3Bpw2_5, kExl3Bpw3_5, 4, 5, 6, 8}) {
        all_ok &= test_reconstruct_bit_exact(128, 128, bpw, Exl3Codebook::Mul1);
        all_ok &= test_gemv_parity(1, 512, 512, bpw, true, Exl3Codebook::Mul1);
        all_ok &= test_gemv_parity(4, 512, 512, bpw, true, Exl3Codebook::Mul1);
    }
    for (int m : {2, 3, 4}) {
        all_ok &= test_gemv_parity(m, 4096, 2048, 5, true, Exl3Codebook::Mul1);
    }
    // M = 32, 128 and 512 pick the 16x64, 64x64 and 128x64 WMMA kernels.
    for (int bpw : {kExl3Bpw2_5, kExl3Bpw3_5, 4, 5, 6}) {
        for (int m : {32, 128, 512}) all_ok &= test_wmma_matches_gemv(m, bpw);
    }
    all_ok &= test_qsa_fused_combinations();
    all_ok &= test_moe_rejects_unsupported_bpw();
    all_ok &= test_moe_uniform_matches_table();

    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--model-dir") {
            all_ok &= test_real_checkpoint(argv[i + 1]);
        }
    }

    std::printf("\nOVERALL PARITY: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
