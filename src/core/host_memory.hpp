#pragma once

#include <cstddef>
#include <fstream>
#include <string>

namespace qwen4 {

// Host RAM left for the vision tower and the rest of the system when something large is made resident.
inline constexpr size_t kHostReserveBytes = size_t{2} << 30;

// MemAvailable of /proc/meminfo in bytes, 0 when it cannot be read.
inline size_t host_available_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kib = 0;
    while (f >> key >> kib) {
        if (key == "MemAvailable:") return kib * 1024;
        f.ignore(256, '\n');
    }
    return 0;
}

}  // namespace qwen4
