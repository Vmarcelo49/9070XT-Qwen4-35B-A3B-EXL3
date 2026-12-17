#pragma once

namespace qwen4 {

// All per-row activation buffers, CPU Engram staging and GPU scratch must
// cover the same prefill chunk, including non-power-of-two remainders.
inline constexpr int kPrefillRows = 2048;

}  // namespace qwen4
