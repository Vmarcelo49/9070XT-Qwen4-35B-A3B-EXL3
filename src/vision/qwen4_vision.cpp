#include "vision/qwen4_vision.hpp"

#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct HipBlasLtVisionContext {
    static constexpr size_t kWorkspaceBytes = 4u * 1024u * 1024u;

    enum class EpiKind : uint8_t {
        Default = 0,
        Bias = 1,
        GeluBias = 2,
    };

    struct PlanKey {
        int M, K, N;
        EpiKind epi;
        bool operator==(const PlanKey& o) const {
            return M == o.M && K == o.K && N == o.N && epi == o.epi;
        }
    };
    struct PlanHash {
        size_t operator()(const PlanKey& k) const {
            return (static_cast<size_t>(k.M) * 1000003u) ^
                   (static_cast<size_t>(k.K) * 1009u) ^
                   (static_cast<size_t>(k.N) * 37u) ^
                   static_cast<size_t>(k.epi);
        }
    };
    struct Plan {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr;
        hipblasLtMatrixLayout_t layB = nullptr;
        hipblasLtMatrixLayout_t layC = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        size_t required_ws = 0;
        bool valid = false;
    };

    hipblasLtHandle_t handle = nullptr;
    std::unordered_map<PlanKey, Plan, PlanHash> plans;

    HipBlasLtVisionContext() {
        hipblasStatus_t st = hipblasLtCreate(&handle);
        if (st != HIPBLAS_STATUS_SUCCESS || !handle) {
            throw std::runtime_error("Qwen4VisionEncoder: hipblasLtCreate failed");
        }
    }

    ~HipBlasLtVisionContext() {
        for (auto& kv : plans) {
            if (kv.second.layA) (void)hipblasLtMatrixLayoutDestroy(kv.second.layA);
            if (kv.second.layB) (void)hipblasLtMatrixLayoutDestroy(kv.second.layB);
            if (kv.second.layC) (void)hipblasLtMatrixLayoutDestroy(kv.second.layC);
            if (kv.second.desc) (void)hipblasLtMatmulDescDestroy(kv.second.desc);
        }
        plans.clear();
        if (handle) {
            (void)hipblasLtDestroy(handle);
            handle = nullptr;
        }
    }

    Plan* get_plan(int M, int K, int N, EpiKind epi, size_t max_ws) {
        PlanKey key{M, K, N, epi};
        auto it = plans.find(key);
        if (it != plans.end()) {
            return it->second.valid ? &it->second : nullptr;
        }
        Plan p{};
        hipblasOperation_t opT = HIPBLAS_OP_T;
        hipblasOperation_t opN = HIPBLAS_OP_N;
        hipblasLtEpilogue_t lt_epi = HIPBLASLT_EPILOGUE_DEFAULT;
        if (epi == EpiKind::Bias) lt_epi = HIPBLASLT_EPILOGUE_BIAS;
        else if (epi == EpiKind::GeluBias) lt_epi = HIPBLASLT_EPILOGUE_GELU_BIAS;

        hipblasLtMatmulPreference_t pref = nullptr;
        auto fail = [&]() -> Plan* {
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (p.layA) (void)hipblasLtMatrixLayoutDestroy(p.layA);
            if (p.layB) (void)hipblasLtMatrixLayoutDestroy(p.layB);
            if (p.layC) (void)hipblasLtMatrixLayoutDestroy(p.layC);
            if (p.desc) (void)hipblasLtMatmulDescDestroy(p.desc);
            p = {};
            plans.emplace(key, p);
            return nullptr;
        };

        if (hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &lt_epi, sizeof(lt_epi)) != HIPBLAS_STATUS_SUCCESS) {
            return fail();
        }
        if (epi != EpiKind::Default) {
            hipDataType bias_dt = HIP_R_16BF;
            if (hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                                                &bias_dt, sizeof(bias_dt)) != HIPBLAS_STATUS_SUCCESS) {
                return fail();
            }
        }
        if (hipblasLtMatrixLayoutCreate(&p.layA, HIP_R_16BF, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p.layB, HIP_R_16BF, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p.layC, HIP_R_16BF, N, M, N) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &max_ws, sizeof(max_ws)) != HIPBLAS_STATUS_SUCCESS) {
            return fail();
        }
        hipblasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
            handle, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned);
        (void)hipblasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;
        if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
            return fail();
        }
        p.algo = heur.algo;
        p.required_ws = heur.workspaceSize;
        p.valid = true;
        auto [ins_it, _] = plans.emplace(key, p);
        return &ins_it->second;
    }

    bool run_bf16(const uint16_t* d_x,
                  const uint16_t* d_w,
                  const uint16_t* d_bias,
                  const uint16_t* d_c,
                  uint16_t* d_d,
                  int M, int K, int N,
                  float beta,
                  EpiKind epi,
                  void* workspace,
                  size_t ws_bytes,
                  hipStream_t stream) {
        Plan* p = get_plan(M, K, N, epi, ws_bytes);
        if (!p || p->required_ws > ws_bytes) return false;
        if (epi != EpiKind::Default) {
            const void* bp = d_bias;
            if (hipblasLtMatmulDescSetAttribute(p->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                &bp, sizeof(bp)) != HIPBLAS_STATUS_SUCCESS) {
                return false;
            }
        }
        const float alpha = 1.0f;
        hipblasStatus_t st = hipblasLtMatmul(
            handle, p->desc, &alpha,
            d_w, p->layA,
            d_x, p->layB,
            &beta,
            d_c, p->layC,
            d_d, p->layC,
            &p->algo,
            workspace, ws_bytes,
            stream);
        return st == HIPBLAS_STATUS_SUCCESS;
    }
};

namespace {

inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255);
}

inline uint16_t f32_to_fp16_u16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t mant = bits & 0x007FFFFFu;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t round_bit = (mant & 0x1FFFu);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (round_bit > 0x1000u || (round_bit == 0x1000u && (h & 1u))) {
        ++h;
    }
    return static_cast<uint16_t>(h);
}

struct StreamerStageGuard {
    OnDemandVisionStreamer* streamer = nullptr;
    float stage_ms = 0.0f;

    StreamerStageGuard(OnDemandVisionStreamer* s, hipStream_t stream) : streamer(s) {
        if (streamer) {
            stage_ms = streamer->stage_to_gpu(stream);
        }
    }
    ~StreamerStageGuard() {
        if (streamer) {
            streamer->release_gpu();
        }
    }
    StreamerStageGuard(const StreamerStageGuard&) = delete;
    StreamerStageGuard& operator=(const StreamerStageGuard&) = delete;
};

struct StreamSyncGuard {
    hipStream_t s1 = nullptr;
    hipStream_t s2 = nullptr;

    explicit StreamSyncGuard(hipStream_t a, hipStream_t b = nullptr) : s1(a), s2(b) {}
    ~StreamSyncGuard() {
        if (s1) (void)hipStreamSynchronize(s1);
        if (s2 && s2 != s1) (void)hipStreamSynchronize(s2);
    }
    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
};

using LtCtx = HipBlasLtVisionContext;

void gemm_bf16(LtCtx& ctx,
               const uint16_t* d_x,  // [M, K]
               const uint16_t* d_w,  // [N, K]
               uint16_t* d_y,        // [M, N]
               int M, int K, int N,
               void* workspace, size_t ws_bytes,
               hipStream_t stream) {
    if (!ctx.run_bf16(d_x, d_w, nullptr, d_y, d_y, M, K, N, 0.0f,
                      LtCtx::EpiKind::Default, workspace, ws_bytes, stream)) {
        throw std::runtime_error("Qwen4VisionEncoder: hipblasLtMatmul (BF16 default) failed");
    }
}

void gemm_bf16_bias_residual(LtCtx& ctx,
                             const uint16_t* d_x,
                             const uint16_t* d_w,
                             const uint16_t* d_bias,
                             uint16_t* d_residual,
                             uint16_t* d_fallback_tmp,
                             int M, int K, int N,
                             void* workspace, size_t ws_bytes,
                             hipStream_t stream) {
    // Fused D = W^T * X + 1.0 * residual + bias via ROCm 10.2 hipBLASLt 1.5.0
    if (ctx.run_bf16(d_x, d_w, d_bias, d_residual, d_residual, M, K, N, 1.0f,
                     LtCtx::EpiKind::Bias, workspace, ws_bytes, stream)) {
        return;
    }
    gemm_bf16(ctx, d_x, d_w, d_fallback_tmp, M, K, N, workspace, ws_bytes, stream);
    vision_kernels::add_bias_residual_bf16(d_residual, d_fallback_tmp, d_bias, M, N, stream);
}

void gemm_bf16_bias_gelu(LtCtx& ctx,
                         const uint16_t* d_x,
                         const uint16_t* d_w,
                         const uint16_t* d_bias,
                         uint16_t* d_y,
                         int M, int K, int N,
                         bool exact_gelu,
                         void* workspace, size_t ws_bytes,
                         hipStream_t stream) {
    // Fused D = GELU(W^T * X + bias) via ROCm 10.2 hipBLASLt 1.5.0
    if (ctx.run_bf16(d_x, d_w, d_bias, d_y, d_y, M, K, N, 0.0f,
                     LtCtx::EpiKind::GeluBias, workspace, ws_bytes, stream)) {
        return;
    }
    gemm_bf16(ctx, d_x, d_w, d_y, M, K, N, workspace, ws_bytes, stream);
    if (exact_gelu) {
        vision_kernels::bias_gelu_exact_bf16(d_y, d_bias, M, N, stream);
    } else {
        vision_kernels::bias_gelu_tanh_bf16(d_y, d_bias, M, N, stream);
    }
}

template <typename PtrFn>
void run_vit_block(LtCtx& ctx,
                   const VisionBlockSlices& blk,
                   const Qwen4VisionConfig& cfg,
                   const PreprocessedImage& img,
                   int N,
                   uint16_t* d_x,
                   uint16_t* d_x_norm,
                   uint16_t* d_qkv,
                   uint16_t* d_q,
                   uint16_t* d_k,
                   uint16_t* d_v,
                   uint16_t* d_mlp_h,
                   uint16_t* d_proj_out,
                   void* workspace,
                   size_t ws_bytes,
                   PtrFn&& wptr,
                   hipStream_t stream) {
    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;

    // Attention sub-block
    vision_kernels::layernorm_bf16(
        d_x, wptr(blk.norm1_w), wptr(blk.norm1_b), d_x_norm, N, D, cfg.norm_eps, stream);
    gemm_bf16(ctx, d_x_norm, wptr(blk.qkv_w), d_qkv, N, D, 3 * D, workspace, ws_bytes, stream);
    vision_kernels::qkv_bias_rope_bf16(
        d_qkv, wptr(blk.qkv_b), d_q, d_k, d_v,
        N, img.grid_h, img.grid_w, cfg.spatial_merge_size,
        cfg.num_heads, cfg.head_dim, cfg.rotary_dim, cfg.rope_theta, stream);
    vision_kernels::flash_attn_bidirectional_bf16(
        d_q, d_k, d_v, d_proj_out, N, cfg.num_heads, cfg.head_dim, stream);
    gemm_bf16_bias_residual(
        ctx, d_proj_out, wptr(blk.proj_w), wptr(blk.proj_b), d_x, d_x_norm,
        N, D, D, workspace, ws_bytes, stream);

    // MLP sub-block (fused GEMM + Bias + GELU and GEMM + Bias + Residual)
    vision_kernels::layernorm_bf16(
        d_x, wptr(blk.norm2_w), wptr(blk.norm2_b), d_x_norm, N, D, cfg.norm_eps, stream);
    gemm_bf16_bias_gelu(
        ctx, d_x_norm, wptr(blk.fc1_w), wptr(blk.fc1_b), d_mlp_h,
        N, D, I, /*exact_gelu=*/false, workspace, ws_bytes, stream);
    gemm_bf16_bias_residual(
        ctx, d_mlp_h, wptr(blk.fc2_w), wptr(blk.fc2_b), d_x, d_proj_out,
        N, I, D, workspace, ws_bytes, stream);
}

}  // namespace

Qwen4VisionEncoder::Qwen4VisionEncoder() = default;

Qwen4VisionEncoder::~Qwen4VisionEncoder() {
    for (int i = 0; i < 2; ++i) {
        if (dma_done_ev_[i]) {
            (void)hipEventDestroy(dma_done_ev_[i]);
            dma_done_ev_[i] = nullptr;
        }
        if (compute_done_ev_[i]) {
            (void)hipEventDestroy(compute_done_ev_[i]);
            compute_done_ev_[i] = nullptr;
        }
    }
    if (dma_stream_) {
        (void)hipStreamDestroy(dma_stream_);
        dma_stream_ = nullptr;
    }
    if (compute_stream_) {
        (void)hipStreamDestroy(compute_stream_);
        compute_stream_ = nullptr;
    }
    blas_ctx_.reset();
}

void Qwen4VisionEncoder::ensure_runtime_resources() {
    if (!blas_ctx_) {
        blas_ctx_ = std::make_unique<HipBlasLtVisionContext>();
    }
    if (!compute_stream_) {
        HIP_CHECK(hipStreamCreateWithFlags(&compute_stream_, hipStreamNonBlocking));
    }
    if (!dma_stream_) {
        HIP_CHECK(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking));
    }
    for (int i = 0; i < 2; ++i) {
        if (!dma_done_ev_[i]) {
            HIP_CHECK(hipEventCreateWithFlags(&dma_done_ev_[i], hipEventDisableTiming));
        }
        if (!compute_done_ev_[i]) {
            HIP_CHECK(hipEventCreateWithFlags(&compute_done_ev_[i], hipEventDisableTiming));
        }
    }
}

void Qwen4VisionEncoder::warmup_projection() {
    // Pre-decompress ROCm 10.2 hipBLASLt .dat.zlib BF16 catalogs (default, bias, gelu+bias)
    // during startup so the first real image request avoids one-time catalog load latency.
    ensure_runtime_resources();
    constexpr size_t m = 256, k = 1536, n = 1152;
    const size_t data_bytes = align256((m * k + k * n + m * n + n) * sizeof(uint16_t));
    const size_t ws_bytes = HipBlasLtVisionContext::kWorkspaceBytes;
    VramArena scratch(data_bytes + ws_bytes + 512);
    auto* x = static_cast<uint16_t*>(scratch.alloc(data_bytes));
    void* ws = scratch.alloc(ws_bytes);
    HIP_CHECK(hipMemsetAsync(x, 0, data_bytes, compute_stream_));
    auto* w = x + m * k;
    auto* y = w + k * n;
    auto* b = y + m * n;
    gemm_bf16(*blas_ctx_, x, w, y, m, k, n, ws, ws_bytes, compute_stream_);
    (void)blas_ctx_->run_bf16(x, w, b, y, y, m, k, n, 1.0f,
                              LtCtx::EpiKind::Bias, ws, ws_bytes, compute_stream_);
    (void)blas_ctx_->run_bf16(x, w, b, y, y, m, k, n, 0.0f,
                              LtCtx::EpiKind::GeluBias, ws, ws_bytes, compute_stream_);
    HIP_CHECK(hipStreamSynchronize(compute_stream_));
}

void Qwen4VisionEncoder::init_from_streamer(OnDemandVisionStreamer* streamer, const Qwen4VisionConfig& cfg) {
    owned_streamer_.reset();
    owned_repo_.reset();
    streamer_ = streamer;
    cfg_ = cfg;
    if (streamer_ && streamer_->is_loaded()) {
        cfg_.depth = static_cast<int>(streamer_->weight_index().blocks.size());
    }
}

void Qwen4VisionEncoder::load_from_repo(const SafetensorsRepo& repo, const Qwen4VisionConfig& cfg) {
    owned_repo_.reset();
    owned_streamer_ = std::make_unique<OnDemandVisionStreamer>();
    owned_streamer_->load_from_repo(repo);
    streamer_ = owned_streamer_.get();
    cfg_ = cfg;
    cfg_.depth = static_cast<int>(streamer_->weight_index().blocks.size());
}

void Qwen4VisionEncoder::load_from_checkpoint(const std::string& model_dir, const Qwen4VisionConfig& cfg) {
    auto repo = std::make_unique<SafetensorsRepo>();
    repo->open(model_dir);
    auto st = std::make_unique<OnDemandVisionStreamer>();
    st->load_from_repo(*repo);
    owned_repo_ = std::move(repo);
    owned_streamer_ = std::move(st);
    streamer_ = owned_streamer_.get();
    cfg_ = cfg;
    cfg_.depth = static_cast<int>(streamer_->weight_index().blocks.size());
}

void Qwen4VisionEncoder::init_synthetic(const Qwen4VisionConfig& cfg) {
    owned_streamer_.reset();
    owned_repo_.reset();
    streamer_ = nullptr;
    blas_ctx_.reset();
    cfg_ = cfg;
}

VisualEmbedSpan Qwen4VisionEncoder::encode(
    const PreprocessedImage& img,
    size_t start_pos,
    hipStream_t stream,
    VisionEncodeStats* stats)
{
    if (img.grid_t <= 0 || img.grid_h <= 0 || img.grid_w <= 0 ||
        img.grid_h_merged <= 0 || img.grid_w_merged <= 0) {
        throw std::invalid_argument("Qwen4VisionEncoder::encode: invalid PreprocessedImage grid");
    }
    if (has_real_weights()) {
        return encode_real_gpu(img, start_pos, stream, stats);
    }
    return encode_synthetic(img, start_pos, stats);
}

VisualEmbedSpan Qwen4VisionEncoder::encode_image_bytes(
    const uint8_t* data, size_t size,
    size_t start_pos,
    const VisionPreprocessConfig& pre_cfg,
    hipStream_t stream,
    VisionEncodeStats* stats)
{
    DecodedImage dec;
    std::string err;
    if (!decode_image(data, size, dec, &err)) {
        throw std::runtime_error("encode_image_bytes: " + err);
    }
    PreprocessedImage pre = preprocess_image_for_qwen4(dec, pre_cfg);
    return encode(pre, start_pos, stream, stats);
}

VisualEmbedSpan Qwen4VisionEncoder::encode_image_uri(
    std::string_view uri_or_b64,
    size_t start_pos,
    const VisionPreprocessConfig& pre_cfg,
    hipStream_t stream,
    VisionEncodeStats* stats)
{
    DecodedImage dec;
    std::string err;
    if (!decode_image_from_uri_or_base64(uri_or_b64, dec, &err)) {
        throw std::runtime_error("encode_image_uri: " + err);
    }
    PreprocessedImage pre = preprocess_image_for_qwen4(dec, pre_cfg);
    return encode(pre, start_pos, stream, stats);
}

VisualEmbedSpan Qwen4VisionEncoder::encode_real_gpu(
    const PreprocessedImage& img,
    size_t start_pos,
    hipStream_t stream,
    VisionEncodeStats* stats)
{
    auto t0 = std::chrono::steady_clock::now();

    ensure_runtime_resources();
    hipStream_t exec_stream = (stream != nullptr) ? stream : compute_stream_;
    auto& lt_ctx = *blas_ctx_;

    const int N = img.num_patches();
    const int merge_sq = cfg_.spatial_merge_size * cfg_.spatial_merge_size;
    if (N <= 0 || (N % merge_sq) != 0) {
        throw std::invalid_argument("Qwen4VisionEncoder: patch count must be a positive multiple of merge^2");
    }
    const int M_merged = N / merge_sq;
    const int D = cfg_.hidden_size;           // 1152
    const int I = cfg_.intermediate_size;     // 4304
    const int D_merge = D * merge_sq;         // 4608
    const int D_out = cfg_.out_hidden_size;   // 2048
    const int P_dim = img.patch_dim;          // 1536

    if (img.patches_bf16.size() < static_cast<size_t>(N) * P_dim) {
        throw std::invalid_argument("Qwen4VisionEncoder: patches_bf16 buffer too small");
    }

    const auto& wi = streamer_->weight_index();
    const auto& slices = streamer_->slices();

    // Allocate transient activation scratch VRAM arena (auto-freed on scope exit!)
    const size_t x_bytes       = align256(static_cast<size_t>(N) * D * sizeof(uint16_t));
    const size_t qkv_bytes     = align256(std::max(static_cast<size_t>(N) * 3 * D,
                                                   static_cast<size_t>(N) * P_dim) * sizeof(uint16_t));
    const size_t mlp_bytes     = align256(std::max(static_cast<size_t>(N) * I,
                                                   static_cast<size_t>(M_merged) * D_merge) * sizeof(uint16_t));
    const size_t proj_bytes    = align256(std::max(static_cast<size_t>(N) * D,
                                                   static_cast<size_t>(M_merged) * D_out) * sizeof(uint16_t));
    const size_t out_bytes     = align256(static_cast<size_t>(M_merged) * D_out * sizeof(uint16_t));

    const size_t ws_bytes      = HipBlasLtVisionContext::kWorkspaceBytes;
    const size_t arena_bytes   = x_bytes * 5 + qkv_bytes + mlp_bytes + proj_bytes + out_bytes + ws_bytes + 4096;
    VramArena scratch(arena_bytes);

    auto* d_x         = static_cast<uint16_t*>(scratch.alloc(x_bytes));
    auto* d_x_norm    = static_cast<uint16_t*>(scratch.alloc(x_bytes));
    auto* d_qkv       = static_cast<uint16_t*>(scratch.alloc(qkv_bytes));  // doubles as d_patches
    auto* d_q         = static_cast<uint16_t*>(scratch.alloc(x_bytes));
    auto* d_k         = static_cast<uint16_t*>(scratch.alloc(x_bytes));
    auto* d_v         = static_cast<uint16_t*>(scratch.alloc(x_bytes));
    auto* d_mlp_h     = static_cast<uint16_t*>(scratch.alloc(mlp_bytes));
    auto* d_proj_out  = static_cast<uint16_t*>(scratch.alloc(proj_bytes));
    auto* d_out_fp16  = static_cast<uint16_t*>(scratch.alloc(out_bytes));
    void* d_lt_ws     = scratch.alloc(ws_bytes);

    VisualEmbedSpan span;
    span.start_pos = start_pos;
    span.grid_t = img.grid_t;
    span.grid_h_merged = img.grid_h_merged;
    span.grid_w_merged = img.grid_w_merged;
    span.content_hash = img.content_hash;
    span.embeds_fp16.resize(static_cast<size_t>(M_merged) * D_out);

    const int depth = static_cast<int>(wi.blocks.size());
    float stage_ms = 0.0f;
    float compute_ms = 0.0f;
    size_t peak_weight_bytes = 0;

    if (!cfg_.layer_streaming || wi.block_spans.size() != wi.blocks.size() || wi.max_stage_bytes == 0) {
        // Legacy whole-tower mode: stage all ~852 MiB BF16 weights over PCIe 5.0 at once
        StreamerStageGuard stage_guard(streamer_, exec_stream);
        StreamSyncGuard sync_guard{exec_stream, nullptr};
        auto wptr = [&](int idx) -> const uint16_t* {
            const void* p = streamer_->gpu_tensor_ptr(idx);
            if (!p) throw std::runtime_error("Qwen4VisionEncoder: null GPU weight tensor");
            return static_cast<const uint16_t*>(p);
        };

        GpuTimer compute_timer;
        compute_timer.start(exec_stream);

        HIP_CHECK(hipMemcpyAsync(d_qkv, img.patches_bf16.data(),
                                 static_cast<size_t>(N) * P_dim * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, exec_stream));
        gemm_bf16(lt_ctx, d_qkv, wptr(wi.patch_embed_w), d_x, N, P_dim, D, d_lt_ws, ws_bytes, exec_stream);
        vision_kernels::add_patch_bias_and_pos_embed_bf16(
            d_x, wptr(wi.patch_embed_b), wptr(wi.pos_embed_w),
            N, img.grid_h, img.grid_w, cfg_.spatial_merge_size, cfg_.pos_embed_grid_side, D, exec_stream);

        for (int b = 0; b < depth; ++b) {
            run_vit_block(lt_ctx, wi.blocks[static_cast<size_t>(b)], cfg_, img, N,
                          d_x, d_x_norm, d_qkv, d_q, d_k, d_v, d_mlp_h, d_proj_out,
                          d_lt_ws, ws_bytes, wptr, exec_stream);
        }

        vision_kernels::layernorm_bf16(
            d_x, wptr(wi.merger_norm_w), wptr(wi.merger_norm_b), d_x_norm, N, D, cfg_.norm_eps, exec_stream);
        gemm_bf16_bias_gelu(
            lt_ctx, d_x_norm, wptr(wi.merger_fc1_w), wptr(wi.merger_fc1_b), d_mlp_h,
            M_merged, D_merge, D_merge, /*exact_gelu=*/true, d_lt_ws, ws_bytes, exec_stream);
        gemm_bf16(lt_ctx, d_mlp_h, wptr(wi.merger_fc2_w), d_proj_out,
                  M_merged, D_merge, D_out, d_lt_ws, ws_bytes, exec_stream);
        vision_kernels::add_bias_bf16_to_fp16(
            d_proj_out, wptr(wi.merger_fc2_b), d_out_fp16, M_merged, D_out, exec_stream);

        HIP_CHECK(hipMemcpyAsync(span.embeds_fp16.data(), d_out_fp16,
                                 static_cast<size_t>(M_merged) * D_out * sizeof(uint16_t),
                                 hipMemcpyDeviceToHost, exec_stream));
        compute_ms = compute_timer.stop_ms(exec_stream);
        stage_ms = stage_guard.stage_ms;
        peak_weight_bytes = streamer_->bytes();
    } else {
        // Double-buffered layer-by-layer async DMA + compute streaming (~60 MiB transient weight VRAM)
        const size_t slot_stride = align256(wi.max_block_span_bytes);
        const size_t weight_buf_bytes = std::max({
            align256(wi.embed_span.bytes),
            size_t(2) * slot_stride,
            align256(wi.merger_span.bytes),
        });
        VramArena weight_arena(weight_buf_bytes);
        StreamSyncGuard sync_guard{dma_stream_, exec_stream};

        auto* d_weight_base = static_cast<uint8_t*>(weight_arena.alloc(weight_buf_bytes));
        uint8_t* slot_ptr[2] = {d_weight_base, d_weight_base + slot_stride};

        auto make_wptr = [&](const uint8_t* slot_base, size_t span_host_off) {
            return [slot_base, span_host_off, &slices](int slice_idx) -> const uint16_t* {
                const auto& sl = slices[static_cast<size_t>(slice_idx)];
                return reinterpret_cast<const uint16_t*>(slot_base + (sl.offset - span_host_off));
            };
        };

        GpuTimer compute_timer;
        compute_timer.start(exec_stream);

        // Stage 0: stream patch_embed + pos_embed to slot 0, and immediately prefetch block 0 to slot 1
        streamer_->copy_stage_to_gpu_async(wi.embed_span, slot_ptr[0], dma_stream_);
        HIP_CHECK(hipEventRecord(dma_done_ev_[0], dma_stream_));
        if (depth > 0) {
            streamer_->copy_stage_to_gpu_async(wi.block_spans[0], slot_ptr[1], dma_stream_);
            HIP_CHECK(hipEventRecord(dma_done_ev_[1], dma_stream_));
        }

        // Upload image patches concurrently with initial weight DMA, then execute patch_embed + pos_embed
        HIP_CHECK(hipMemcpyAsync(d_qkv, img.patches_bf16.data(),
                                 static_cast<size_t>(N) * P_dim * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, exec_stream));
        HIP_CHECK(hipStreamWaitEvent(exec_stream, dma_done_ev_[0], 0));
        auto embed_wptr = make_wptr(slot_ptr[0], wi.embed_span.host_offset);
        gemm_bf16(lt_ctx, d_qkv, embed_wptr(wi.patch_embed_w), d_x, N, P_dim, D, d_lt_ws, ws_bytes, exec_stream);
        vision_kernels::add_patch_bias_and_pos_embed_bf16(
            d_x, embed_wptr(wi.patch_embed_b), embed_wptr(wi.pos_embed_w),
            N, img.grid_h, img.grid_w, cfg_.spatial_merge_size, cfg_.pos_embed_grid_side, D, exec_stream);
        HIP_CHECK(hipEventRecord(compute_done_ev_[0], exec_stream));

        // Stages 1..depth: ping-pong ViT blocks across slot 1 / slot 0
        for (int b = 0; b < depth; ++b) {
            const int cur_slot = (b + 1) & 1;
            const int next_slot = cur_slot ^ 1;
            if (b + 1 < depth) {
                HIP_CHECK(hipStreamWaitEvent(dma_stream_, compute_done_ev_[next_slot], 0));
                streamer_->copy_stage_to_gpu_async(
                    wi.block_spans[static_cast<size_t>(b + 1)], slot_ptr[next_slot], dma_stream_);
                HIP_CHECK(hipEventRecord(dma_done_ev_[next_slot], dma_stream_));
            }
            HIP_CHECK(hipStreamWaitEvent(exec_stream, dma_done_ev_[cur_slot], 0));
            auto blk_wptr = make_wptr(
                slot_ptr[cur_slot], wi.block_spans[static_cast<size_t>(b)].host_offset);
            run_vit_block(lt_ctx, wi.blocks[static_cast<size_t>(b)], cfg_, img, N,
                          d_x, d_x_norm, d_qkv, d_q, d_k, d_v, d_mlp_h, d_proj_out,
                          d_lt_ws, ws_bytes, blk_wptr, exec_stream);
            HIP_CHECK(hipEventRecord(compute_done_ev_[cur_slot], exec_stream));
        }

        // Stage Final: merger occupies full weight buffer [0, merger_span.bytes), so wait on both slots
        HIP_CHECK(hipStreamWaitEvent(dma_stream_, compute_done_ev_[0], 0));
        if (depth > 0) {
            HIP_CHECK(hipStreamWaitEvent(dma_stream_, compute_done_ev_[1], 0));
        }
        streamer_->copy_stage_to_gpu_async(wi.merger_span, d_weight_base, dma_stream_);
        HIP_CHECK(hipEventRecord(dma_done_ev_[0], dma_stream_));

        HIP_CHECK(hipStreamWaitEvent(exec_stream, dma_done_ev_[0], 0));
        auto merger_wptr = make_wptr(d_weight_base, wi.merger_span.host_offset);
        vision_kernels::layernorm_bf16(
            d_x, merger_wptr(wi.merger_norm_w), merger_wptr(wi.merger_norm_b),
            d_x_norm, N, D, cfg_.norm_eps, exec_stream);
        gemm_bf16_bias_gelu(
            lt_ctx, d_x_norm, merger_wptr(wi.merger_fc1_w), merger_wptr(wi.merger_fc1_b), d_mlp_h,
            M_merged, D_merge, D_merge, /*exact_gelu=*/true, d_lt_ws, ws_bytes, exec_stream);
        gemm_bf16(lt_ctx, d_mlp_h, merger_wptr(wi.merger_fc2_w), d_proj_out,
                  M_merged, D_merge, D_out, d_lt_ws, ws_bytes, exec_stream);
        vision_kernels::add_bias_bf16_to_fp16(
            d_proj_out, merger_wptr(wi.merger_fc2_b), d_out_fp16, M_merged, D_out, exec_stream);

        HIP_CHECK(hipMemcpyAsync(span.embeds_fp16.data(), d_out_fp16,
                                 static_cast<size_t>(M_merged) * D_out * sizeof(uint16_t),
                                 hipMemcpyDeviceToHost, exec_stream));
        compute_ms = compute_timer.stop_ms(exec_stream);
        HIP_CHECK(hipStreamSynchronize(dma_stream_));
        peak_weight_bytes = weight_buf_bytes;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->pcie_stage_ms = stage_ms;
        stats->compute_ms = compute_ms;
        stats->total_ms = static_cast<float>(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
        stats->num_patches = N;
        stats->num_visual_tokens = M_merged;
        stats->peak_weight_vram_bytes = peak_weight_bytes;
        stats->used_real_weights = true;
        stats->used_layer_streaming = (peak_weight_bytes != streamer_->bytes());
    }
    return span;
}

VisualEmbedSpan Qwen4VisionEncoder::encode_synthetic(
    const PreprocessedImage& img,
    size_t start_pos,
    VisionEncodeStats* stats)
{
    auto t0 = std::chrono::steady_clock::now();
    const int N = img.num_patches();
    const int merge_sq = cfg_.spatial_merge_size * cfg_.spatial_merge_size;
    const int M_merged = N / merge_sq;
    const int P_dim = img.patch_dim;
    const int D_out = cfg_.out_hidden_size;

    VisualEmbedSpan span;
    span.start_pos = start_pos;
    span.grid_t = img.grid_t;
    span.grid_h_merged = img.grid_h_merged;
    span.grid_w_merged = img.grid_w_merged;
    span.content_hash = img.content_hash;
    span.embeds_fp16.resize(static_cast<size_t>(M_merged) * D_out);

    // Deterministic input-sensitive CPU projection when checkpoint weights are not loaded
    for (int m = 0; m < M_merged; ++m) {
        // Summarize RGB channels + spatial coordinates across the 4 patches in this 2x2 block
        float ch_mean[3] = {0.0f, 0.0f, 0.0f};
        float ch_energy[3] = {0.0f, 0.0f, 0.0f};
        const int plane_stride = cfg_.temporal_patch_size * cfg_.patch_size * cfg_.patch_size;  // 512
        for (int sub = 0; sub < merge_sq; ++sub) {
            const int pidx = m * merge_sq + sub;
            const float* p = img.patches_fp32.data() + static_cast<size_t>(pidx) * P_dim;
            for (int c = 0; c < 3; ++c) {
                float sum = 0.0f;
                float sq = 0.0f;
                const float* cp = p + static_cast<size_t>(c) * plane_stride;
                for (int k = 0; k < plane_stride; ++k) {
                    float v = cp[k];
                    sum += v;
                    sq += v * v;
                }
                ch_mean[c] += sum / static_cast<float>(plane_stride * merge_sq);
                ch_energy[c] += sq / static_cast<float>(plane_stride * merge_sq);
            }
        }
        const float pos_phase = static_cast<float>(m + 1) * 0.137f;
        uint16_t* dst = span.embeds_fp16.data() + static_cast<size_t>(m) * D_out;
        for (int d = 0; d < D_out; ++d) {
            const float freq = 0.03125f * static_cast<float>((d % 64) + 1);
            const float c_mix = ch_mean[d % 3] * 0.35f +
                                ch_mean[(d + 1) % 3] * 0.15f -
                                ch_mean[(d + 2) % 3] * 0.10f +
                                0.05f * std::sqrt(ch_energy[d % 3] + 1e-6f);
            const float val = std::tanh(c_mix) * 0.25f * std::cos(freq * pos_phase + static_cast<float>(d) * 0.017f);
            dst[d] = f32_to_fp16_u16(val);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    if (stats) {
        stats->pcie_stage_ms = 0.0f;
        stats->compute_ms = static_cast<float>(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
        stats->total_ms = stats->compute_ms;
        stats->num_patches = N;
        stats->num_visual_tokens = M_merged;
        stats->used_real_weights = false;
    }
    return span;
}

}  // namespace qwen4
