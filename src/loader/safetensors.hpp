#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class DType {
    Unknown,
    F32,
    F16,
    BF16,
    I16,
    U16,
    I32,
    I64,
    U8,
    I8,
};

size_t dtype_size(DType dt);
const char* dtype_name(DType dt);

struct TensorMeta {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    size_t data_offset = 0;   // absolute byte offset inside its shard file
    size_t nbytes = 0;
    int shard_idx = -1;
};

struct Exl3TensorGroup {
    std::string prefix;       // e.g. "model.language_model.layers.0.mlp.experts.0.gate_proj"
    int K = 0;                // input features (16 * trellis.shape[0])
    int N = 0;                // output features (16 * trellis.shape[1])
    int bpw = 0;              // bits per weight (2, 3, 4, 5, 6, 8, or 25 for 2.5 bpw)
    bool has_mcg = false;
    bool has_mul1 = false;
    const TensorMeta* trellis = nullptr;
    const TensorMeta* suh = nullptr;
    const TensorMeta* svh = nullptr;
};

// Zero-copy mmap safetensors loader supporting single-file and sharded checkpoints.
class SafetensorsRepo {
public:
    SafetensorsRepo() = default;
    ~SafetensorsRepo();

    SafetensorsRepo(const SafetensorsRepo&) = delete;
    SafetensorsRepo& operator=(const SafetensorsRepo&) = delete;

    // Open either a single .safetensors file or a directory containing
    // model.safetensors.index.json / *.safetensors shards.
    void open(const std::string& path);

    // Best effort. Only fault in dense language weights, never the sparse Engram table.
    void prefetch_language() const;

    // Invalidate data pointers after the last reader has finished uploading.
    void unmap_shards();

    // Best-effort OS page cache eviction after GPU upload.
    void release_pages() const;

    const TensorMeta* find(const std::string& name) const;
    const void* data_ptr(const TensorMeta& meta) const;

    // Inspect an EXL3 linear layer by prefix (e.g. "lm_head").
    bool get_exl3_group(const std::string& prefix, Exl3TensorGroup& out) const;

    // List all discovered EXL3 quantized linear prefixes.
    std::vector<std::string> list_exl3_prefixes() const;

    size_t num_tensors() const { return tensors_.size(); }
    size_t num_shards() const { return shards_.size(); }
    const std::string& shard_path(int shard_idx) const { return shards_.at(static_cast<size_t>(shard_idx)).path; }

private:
    struct MappedShard {
        std::string path;
        int fd = -1;
        void* addr = nullptr;
        size_t file_size = 0;
    };

    void map_shard(const std::string& file_path);

    std::vector<MappedShard> shards_;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

}  // namespace qwen4
