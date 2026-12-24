#pragma once

#include <cstdint>
#include <cmath>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif

namespace qwen4 {

// ============================================================================
// EXL3 Codebook & Bitwidth Descriptors
// ============================================================================

// Encodes fractional 2.5 bpw (40 uint16 = 20 uint32 per 16x16 tile).
// Integer bitwidths use their literal value: 2, 3, 4, 5, 6, 8.
inline constexpr int kExl3Bpw2_5 = 25;
// Encodes fractional 3.5 bpw (56 uint16 = 28 uint32 per 16x16 tile).
inline constexpr int kExl3Bpw3_5 = 35;

constexpr bool exl3_is_half_bpw(int bpw) {
    return bpw == kExl3Bpw2_5 || bpw == kExl3Bpw3_5;
}

// Integer part KA of a half-integer rate KA + 0.5.
constexpr int exl3_half_ka(int bpw) {
    return bpw == kExl3Bpw3_5 ? 3 : 2;
}

enum class Exl3Codebook : int {
    Mcg  = 0,  // ExLlamaV3 cb == 1 (0xCBAC1FEDu)
    Mul1 = 1,  // ExLlamaV3 cb == 2 (0x83DCD12Du)
};

constexpr int exl3_bpw_x2(int bpw) {
    return (bpw == kExl3Bpw2_5) ? 5 : (bpw == kExl3Bpw3_5) ? 7 : (bpw * 2);
}

constexpr int exl3_tile_u16(int bpw) {
    return exl3_bpw_x2(bpw) * 8;
}

constexpr int exl3_tile_u32(int bpw) {
    return exl3_bpw_x2(bpw) * 4;
}

// ============================================================================
// Host Reference: IEEE-754 binary16 conversion + bit-exact EXL3 mcg/mul1 decoder
// ============================================================================

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (exp < -14) {
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = mant & (round_bit - 1);
        uint32_t res = mant >> shift;
        if ((mant & round_bit) && (sticky || (res & 1u))) ++res;
        return static_cast<uint16_t>(sign | res);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
    uint32_t round_bit = 0x1000u;
    uint32_t sticky = mant & 0x0FFFu;
    uint32_t res = mant >> 13;
    if ((mant & round_bit) && (sticky || (res & 1u))) {
        ++res;
        if (res == 0x400u) {
            res = 0;
            h_exp += 0x400u;
        }
    }
    return static_cast<uint16_t>(sign | h_exp | res);
}

// Bit-exact EXL3 mcg codebook (cb == 1) on CPU.
inline uint16_t decode_mcg_u16_host(uint32_t w) {
    uint32_t x = (w & 0xffffu) * 0xCBAC1FEDu;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    float lo = fp16_bits_to_f32(static_cast<uint16_t>(x & 0xffffu));
    float hi = fp16_bits_to_f32(static_cast<uint16_t>(x >> 16));
    return f32_to_fp16_bits(lo + hi);
}

// Bit-exact EXL3 mul1 codebook (cb == 2) on CPU.
inline uint16_t decode_mul1_u16_host(uint32_t w) {
    uint32_t x = (w & 0xffffu) * 0x83DCD12Du;
    uint32_t sum = 0x6400u +
                   (x & 0xffu) +
                   ((x >> 8) & 0xffu) +
                   ((x >> 16) & 0xffu) +
                   ((x >> 24) & 0xffu);
    float h = fp16_bits_to_f32(static_cast<uint16_t>(sum));
    float k_inv = fp16_bits_to_f32(0x1eeeu);   // 0.00677 = 1/147.7
    float k_bias = fp16_bits_to_f32(0xc931u);  // -10.39 = (-1024 - 510) * k_inv
    return f32_to_fp16_bits(std::fmaf(h, k_inv, k_bias));
}

// Bit-exact EXL3 trellis bit extraction for any integer bits in [1..8] and t_offset in [0..255].
inline uint32_t extract_trellis_window_host(const uint32_t* tile_u32, int bits, int t_offset) {
    const int words = bits * 8;
    const int b0 = t_offset * bits + bits - 16 + 256 * bits;
    const int b1 = b0 + 16;
    const int i0 = b0 / 32;
    const int i1 = (b1 - 1) / 32;
    const int s0 = (i1 + 1) * 32 - b1;
    const uint32_t a = tile_u32[i0 % words];
    const uint32_t b = tile_u32[i1 % words];
    const uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    return static_cast<uint32_t>((merged >> (s0 & 31)) & 0xffffu);
}

// Bit-exact EXL3 half-integer KA + 0.5 bpw trellis extraction for lane in [0..31] (8 consecutive windows).
// Positions alternate KA and KA + 1 bits (odd positions carry the extra bit), as in ExLlamaV3 dq8_half.
inline void extract_trellis_lane_half_host(const uint32_t* tile_u32, int ka, int lane, uint32_t w[8]) {
    const int bits2 = 2 * ka + 1;
    const int words = 4 * bits2;
    const int gspan = 18 + 3 * ka;
    const int e7 = (lane * 4 + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    auto extract_group = [&](int e, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
        const int hi = ((e - 1) >> 5) % words;
        const int lo = ((e - gspan) >> 5) % words;
        const int s = (-e) & 31;
        const uint64_t merged = (static_cast<uint64_t>(tile_u32[lo]) << 32) |
                                static_cast<uint64_t>(tile_u32[hi]);
        const uint32_t t = static_cast<uint32_t>(merged >> s);
        o3 = t & 0xffffu;
        o2 = (t >> (ka + 1)) & 0xffffu;
        o1 = (t >> (2 * ka + 1)) & 0xffffu;
        o0 = (t >> (3 * ka + 2)) & 0xffffu;
    };
    extract_group(e3, w[0], w[1], w[2], w[3]);
    extract_group(e7, w[4], w[5], w[6], w[7]);
}

inline void extract_trellis_lane_2_5bpw_host(const uint32_t* tile_u32, int lane, uint32_t w[8]) {
    extract_trellis_lane_half_host(tile_u32, 2, lane, w);
}

// Reconstruct a single 16x16 EXL3 tile (row-major [16, 16] fp16 bits) on CPU.
inline void reconstruct_tile_host(
    const uint16_t* tile_u16,
    int bpw,
    Exl3Codebook codebook,
    uint16_t out_tile[16][16])
{
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tile_u16);
    for (int lane = 0; lane < 32; ++lane) {
        const int r0 = (lane & 3) << 1;
        const int c0 = lane >> 2;
        const int base = lane << 3;

        uint32_t ws[8];
        if (exl3_is_half_bpw(bpw)) {
            extract_trellis_lane_half_host(tile_u32, exl3_half_ka(bpw), lane, ws);
        } else {
            for (int j = 0; j < 8; ++j) {
                ws[j] = extract_trellis_window_host(tile_u32, bpw, base + j);
            }
        }
        uint16_t v[8];
        for (int j = 0; j < 8; ++j) {
            v[j] = (codebook == Exl3Codebook::Mul1)
                ? decode_mul1_u16_host(ws[j])
                : decode_mcg_u16_host(ws[j]);
        }
        out_tile[r0 + 0][c0 + 0] = v[0];
        out_tile[r0 + 1][c0 + 0] = v[1];
        out_tile[r0 + 8][c0 + 0] = v[2];
        out_tile[r0 + 9][c0 + 0] = v[3];
        out_tile[r0 + 0][c0 + 8] = v[4];
        out_tile[r0 + 1][c0 + 8] = v[5];
        out_tile[r0 + 8][c0 + 8] = v[6];
        out_tile[r0 + 9][c0 + 8] = v[7];
    }
}

inline void reconstruct_tile_mcg_host(const uint16_t* tile_u16, int bits, uint16_t out_tile[16][16]) {
    reconstruct_tile_host(tile_u16, bits, Exl3Codebook::Mcg, out_tile);
}

// ============================================================================
// Device (RDNA 4 / gfx1201 Wave32) Fast EXL3 mcg Decoder + Trellis Extractor
// ============================================================================
#if defined(__HIPCC__)

using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));

// RDNA 4 (gfx1201) native 1-cycle v_dot2_f32_f16: acc + a.x*b.x + a.y*b.y
__device__ __forceinline__ float fdot2_h2(__half2 a, __half2 b, float acc) {
    fp16x2_t va = *reinterpret_cast<const fp16x2_t*>(&a);
    fp16x2_t vb = *reinterpret_cast<const fp16x2_t*>(&b);
    return __builtin_amdgcn_fdot2(va, vb, acc, false);
}

__device__ __forceinline__ uint32_t rshift_pair(uint32_t hi, uint32_t lo, uint32_t shift) {
    // RDNA 4 single-cycle v_alignbit_b32: (((uint64_t)hi << 32) | lo) >> (shift & 31)
    return __builtin_amdgcn_alignbit(hi, lo, shift);
}

__device__ __forceinline__ uint32_t rshift64_u32(uint32_t hi, uint32_t lo, uint32_t shift) {
    uint64_t merged = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(merged >> shift);
}

// Decode two 16-bit mcg trellis states into a packed __half2 (2x v_perm_b32 + v_pk_add_f16).
__device__ __forceinline__ __half2 decode_mcg_2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = (w0 & 0xffffu) * 0xCBAC1FEDu;
    uint32_t x1 = (w1 & 0xffffu) * 0xCBAC1FEDu;
    x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
    x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
    const uint32_t lo_u32 = __builtin_amdgcn_perm(x1, x0, 0x05040100u);
    const uint32_t hi_u32 = __builtin_amdgcn_perm(x1, x0, 0x07060302u);
    const __half2 lo = *reinterpret_cast<const __half2*>(&lo_u32);
    const __half2 hi = *reinterpret_cast<const __half2*>(&hi_u32);
    return __hadd2(lo, hi);
}

// Decode two 16-bit mul1 trellis states into a packed __half2 on RDNA 4 (gfx1201):
//   2x v_mul_lo_u32 + 2x v_sad_u8 + 1x v_perm_b32 + 1x v_pk_fma_f16 (6 instructions!).
__device__ __forceinline__ __half2 decode_mul1_2(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = (w0 & 0xffffu) * 0x83DCD12Du;
    const uint32_t x1 = (w1 & 0xffffu) * 0x83DCD12Du;
    const uint32_t sum0 = __builtin_amdgcn_sad_u8(x0, 0u, 0x6400u);
    const uint32_t sum1 = __builtin_amdgcn_sad_u8(x1, 0u, 0x6400u);
    const uint32_t h01_u32 = __builtin_amdgcn_perm(sum1, sum0, 0x05040100u);
    const uint32_t k_inv_u32 = 0x1eee1eeeu;
    const uint32_t k_bias_u32 = 0xc931c931u;
    const __half2 h01 = *reinterpret_cast<const __half2*>(&h01_u32);
    const __half2 k_inv = *reinterpret_cast<const __half2*>(&k_inv_u32);
    const __half2 k_bias = *reinterpret_cast<const __half2*>(&k_bias_u32);
    return __hfma2(h01, k_inv, k_bias);
}

template <int CB>
__device__ __forceinline__ __half2 decode_cb_2(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 1) {
        return decode_mul1_2(w0, w1);
    } else {
        return decode_mcg_2(w0, w1);
    }
}

// Raw loaded trellis words per Wave32 lane for software-pipelined prefetching.
template <int BITS>
struct TrellisRaw {
    uint32_t u0;
    uint32_t u1;
};

template <>
struct TrellisRaw<2> {
    uint32_t u0;
    uint32_t u1;
};

template <>
struct TrellisRaw<4> {
    uint32_t u0;
    uint32_t u1;
};

// 3.5 bpw: (lo, hi) word pair for each of the two 4-window groups.
template <>
struct TrellisRaw<kExl3Bpw3_5> {
    uint32_t a3;
    uint32_t b3;
    uint32_t a7;
    uint32_t b7;
};

template <>
struct TrellisRaw<5> {
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
};

template <>
struct TrellisRaw<6> {
    uint32_t u0;
    uint32_t u1;
    uint32_t u2;
};

template <>
struct TrellisRaw<8> {
    uint32_t u1;
    uint32_t u2;
};

// Direct L1D-coalesced trellis fetch per Wave32 tile.
// For BITS in {2,4,8}, issues only the minimal non-overlapping load per lane so software
// pipelining stays 100% non-blocking. BITS 2/4 also prefetch the neighbor word u0 directly,
// avoiding the cross-lane __shfl that otherwise blocks loop unrolling.
template <int BITS>
__device__ __forceinline__ TrellisRaw<BITS> load_trellis_raw(
    const uint32_t* __restrict__ ptr,
    int lane_id)
{
    const uint32_t lid = static_cast<uint32_t>(lane_id);
    TrellisRaw<BITS> raw;
    if constexpr (BITS == 2) {
        // 16 uint32 words (64 bytes): 1 load/lane; lane (lid-2)&31 reads the same word u0.
        raw.u1 = ptr[lid >> 1];
        raw.u0 = ptr[((lid - 2u) & 31u) >> 1];
    } else if constexpr (BITS == kExl3Bpw2_5) {
        // 2.5 bpw: 20 uint32 words (80 bytes). All 8 windows per lane span 34 bits inside 2 adjacent words!
        const uint32_t w_start = (20u * lid + 626u) >> 5;
        const uint32_t i0 = (w_start >= 20u) ? (w_start - 20u) : w_start;
        const uint32_t i1 = (i0 == 19u) ? 0u : (i0 + 1u);
        raw.u0 = ptr[i0];
        raw.u1 = ptr[i1];
    } else if constexpr (BITS == kExl3Bpw3_5) {
        // 3.5 bpw: 28 uint32 words (112 bytes). Window ends e7 = 28*lid + 924, e3 = e7 - 14; each group of
        // four windows spans 27 bits = at most 2 words (ExLlamaV3 dq8_half<3>). 8 windows span 41 bits.
        const uint32_t e7 = 28u * lid + 924u;
        const uint32_t e3 = e7 - 14u;
        auto wrap = [](uint32_t i) { return i >= 28u ? i - 28u : i; };
        raw.a3 = ptr[wrap((e3 - 27u) >> 5)];
        raw.b3 = ptr[wrap((e3 - 1u) >> 5)];
        raw.a7 = ptr[wrap((e7 - 27u) >> 5)];
        raw.b7 = ptr[wrap((e7 - 1u) >> 5)];
    } else if constexpr (BITS == 3) {
        // 24 uint32 words (96 bytes). 8 weights span 37 bits -> 2 words.
        const uint32_t b0 = (lid * 8u + 257u) * 3u - 16u;
        const uint32_t b2 = b0 + 37u;
        const uint32_t i0_raw = b0 >> 5;
        const uint32_t i2_raw = (b2 - 1u) >> 5;
        const uint32_t i0 = i0_raw >= 24u ? i0_raw - 24u : i0_raw;
        const uint32_t i2 = i2_raw >= 24u ? i2_raw - 24u : i2_raw;
        raw.u0 = ptr[i0];
        raw.u1 = ptr[i2];
    } else if constexpr (BITS == 4) {
        // 32 uint32 words (128 bytes): 1 aligned load/lane; lane (lid-1)&31 reads the same word u0.
        raw.u1 = ptr[lid];
        raw.u0 = ptr[(lid - 1u) & 31u];
    } else if constexpr (BITS == 5) {
        // 40 uint32 words (160 bytes): 8 weights span 51 bits -> 3 consecutive words.
        const uint32_t idx2 = ((40u * lid + 1319u) >> 5) - 40u;
        const uint32_t idx1 = idx2 - 1u;
        const uint32_t idx0 = (idx1 == 0u) ? 39u : (idx1 - 1u);
        raw.u0 = ptr[idx0];
        raw.u1 = ptr[idx1];
        raw.u2 = ptr[idx2];
    } else if constexpr (BITS == 6) {
        // 48 uint32 words (192 bytes): lane 2k -> (47/3k-1, 3k, 3k+1), lane 2k+1 -> (3k, 3k+1, 3k+2).
        // Keep 3 separate aligned 32-bit loads (zero ds_bpermute LDS contention on gfx1201!).
        const uint32_t i1 = (lid >> 1) * 3u + (lid & 1u);
        const uint32_t i2 = (i1 == 47u) ? 0u : (i1 + 1u);
        const uint32_t i0 = (i1 == 0u) ? 47u : (i1 - 1u);
        raw.u0 = ptr[i0];
        raw.u1 = ptr[i1];
        raw.u2 = ptr[i2];
    } else if constexpr (BITS == 8) {
        // 64 uint32 words (256 bytes = 1 full cacheline): 1 aligned global_load_b64; u0 comes from lane (lid-1)&31 during decode.
        const uint2 pair = *reinterpret_cast<const uint2*>(ptr + (lid << 1));
        raw.u1 = pair.x;
        raw.u2 = pair.y;
    }
    return raw;
}

// Decode previously loaded raw trellis words into 8 weights (4 __half2 pairs) per lane.
template <int BITS, int CB = 0>
__device__ __forceinline__ void decode_trellis_raw(
    const TrellisRaw<BITS>& raw,
    int lane_id,
    __half2& f00, __half2& f01,
    __half2& f10, __half2& f11)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;

    if constexpr (BITS == 2) {
        const uint32_t u0 = raw.u0;
        const uint32_t s = static_cast<uint32_t>(((~(lane_id << 3)) & 8) << 1);
        const uint32_t v = rshift_pair(u0, raw.u1, s);
        w7 = v;
        w6 = v >> 2;
        w5 = v >> 4;
        w4 = v >> 6;
        w3 = v >> 8;
        w2 = v >> 10;
        w1 = v >> 12;
        w0 = v >> 14;
    } else if constexpr (BITS == kExl3Bpw2_5) {
        const uint32_t lid = static_cast<uint32_t>(lane_id);
        const uint32_t s7 = (12u - 20u * lid) & 31u;
        const uint32_t t7 = rshift_pair(raw.u0, raw.u1, s7);
        const uint32_t t3 = rshift64_u32(raw.u0, raw.u1, s7 + 10u);
        w7 = t7;
        w6 = t7 >> 3;
        w5 = t7 >> 5;
        w4 = t7 >> 8;
        w3 = t3;
        w2 = t3 >> 3;
        w1 = t3 >> 5;
        w0 = t3 >> 8;
    } else if constexpr (BITS == kExl3Bpw3_5) {
        const uint32_t e7 = 28u * static_cast<uint32_t>(lane_id) + 924u;
        const uint32_t s7 = (0u - e7) & 31u;
        const uint32_t s3 = (s7 + 14u) & 31u;  // e3 = e7 - 14
        const uint32_t t7 = rshift_pair(raw.a7, raw.b7, s7);
        const uint32_t t3 = rshift_pair(raw.a3, raw.b3, s3);
        w7 = t7;
        w6 = t7 >> 4;
        w5 = t7 >> 7;
        w4 = t7 >> 11;
        w3 = t3;
        w2 = t3 >> 4;
        w1 = t3 >> 7;
        w0 = t3 >> 11;
    } else if constexpr (BITS == 3) {
        const int b2 = (lane_id * 8 + 257) * 3 + 21;
        const uint32_t s2 = static_cast<uint32_t>((-b2) & 31);
        const uint32_t t7 = rshift_pair(raw.u0, raw.u1, s2);
        const uint32_t t3 = rshift64_u32(raw.u0, raw.u1, s2 + 12u);
        w7 = t7;
        w6 = t7 >> 3;
        w5 = t7 >> 6;
        w4 = t7 >> 9;
        w3 = t3;
        w2 = t3 >> 3;
        w1 = t3 >> 6;
        w0 = t3 >> 9;
    } else if constexpr (BITS == 4) {
        const uint32_t u0 = raw.u0;
        const uint32_t b = raw.u1;
        const uint32_t s = rshift_pair(u0, b, 20u);
        w7 = b;
        w6 = b >> 4;
        w5 = b >> 8;
        w4 = b >> 12;
        w3 = b >> 16;
        w2 = s;
        w1 = s >> 4;
        w0 = s >> 8;
    } else if constexpr (BITS == 5) {
        const uint32_t sh  = static_cast<uint32_t>((24 - (lane_id << 3)) & 31);
        const uint32_t lo  = rshift_pair(raw.u1, raw.u2, sh);
        const uint32_t mid = rshift_pair(raw.u0, raw.u1, sh);
        const uint32_t m0  = rshift_pair(mid, lo, 20u);
        w7 = lo;
        w6 = lo >> 5;
        w5 = lo >> 10;
        w4 = lo >> 15;
        w3 = m0;
        w2 = m0 >> 5;
        w1 = m0 >> 10;
        w0 = m0 >> 15;
    } else if constexpr (BITS == 6) {
        const uint32_t sh  = static_cast<uint32_t>(((lane_id & 1) ^ 1) << 4);
        const uint32_t lo  = rshift_pair(raw.u1, raw.u2, sh);
        const uint32_t mid = rshift_pair(raw.u0, raw.u1, sh);
        const uint32_t m0  = rshift_pair(mid, lo, 18u);
        w7 = lo;
        w6 = lo >> 6;
        w5 = lo >> 12;
        w4 = m0;
        w3 = m0 >> 6;
        w2 = m0 >> 12;
        w1 = mid >> 4;
        w0 = mid >> 10;
    } else if constexpr (BITS == 8) {
        const uint32_t u0 = __shfl(raw.u2, (lane_id - 1) & 31, 32);
        const uint32_t u1 = raw.u1;
        const uint32_t u2 = raw.u2;
        w7 = u2;
        w6 = u2 >> 8;
        w5 = u2 >> 16;
        w4 = rshift_pair(u1, u2, 24u);
        w3 = u1;
        w2 = u1 >> 8;
        w1 = u1 >> 16;
        w0 = rshift_pair(u0, u1, 24u);
    }

    f00 = decode_cb_2<CB>(w0, w1);
    f01 = decode_cb_2<CB>(w2, w3);
    f10 = decode_cb_2<CB>(w4, w5);
    f11 = decode_cb_2<CB>(w6, w7);
}

// Extract and decode 8 weights (4 __half2 pairs) for one Wave32 lane from a 16x16 tile.
// Output mapping for lane_id in [0..31], r0 = (lane_id & 3) * 2, c0 = lane_id >> 2:
//   f00 = (w[r0+0, c0],   w[r0+1, c0])
//   f01 = (w[r0+8, c0],   w[r0+9, c0])
//   f10 = (w[r0+0, c0+8], w[r0+1, c0+8])
//   f11 = (w[r0+8, c0+8], w[r0+9, c0+8])
template <int BITS, int CB = 0>
__device__ __forceinline__ void dq8_tile(
    const uint32_t* __restrict__ ptr,
    int lane_id,
    __half2& f00, __half2& f01,
    __half2& f10, __half2& f11)
{
    const TrellisRaw<BITS> raw = load_trellis_raw<BITS>(ptr, lane_id);
    decode_trellis_raw<BITS, CB>(raw, lane_id, f00, f01, f10, f11);
}

template <int BITS>
__device__ __forceinline__ void dq8_mcg_tile(
    const uint32_t* __restrict__ ptr,
    int lane_id,
    __half2& f00, __half2& f01,
    __half2& f10, __half2& f11)
{
    dq8_tile<BITS, 0>(ptr, lane_id, f00, f01, f10, f11);
}

#endif  // __HIPCC__

}  // namespace qwen4
