#pragma once

#include "kernels/exl3_gemv.hpp"

namespace qwen4 {

// One sign bit per coefficient of the output-rotated head. Used only to
// propose tokens. The target always evaluates the complete EXL3 head.
struct MtpShortlist {
    static constexpr int kHidden = 2048;
    static constexpr int kMaxBlocks = 2048;
    static constexpr int kWords = kHidden / 32;
    static constexpr int kBuildRows = 32;

    uint32_t* signs = nullptr;       // [kWords, vocab_size]
    int blocks = 0;
    struct Scratch {
        __half rotated[kHidden];
        uint32_t x[kHidden / 4];
        int sum;
        float scores[kMaxBlocks];
        int32_t selected[kMaxBlocks];
    };
    Scratch* scratch = nullptr;

    static bool supports(const Exl3LinearGpu& head);
    // Each build buffer holds kBuildRows * head.N halfs, reused between slabs.
    void build(const Exl3LinearGpu& head, __half* weights, __half* rotated, hipStream_t stream) const;
    // Write original logits for selected blocks and -inf for all other tokens.
    void project(const Exl3LinearGpu& head, const __half* x, __half* logits, hipStream_t stream) const;
};

}  // namespace qwen4
