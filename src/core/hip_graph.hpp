#pragma once

#include "core/hip_utils.hpp"
#include <functional>

namespace qwen4 {

// RAII HIP Graph wrapper: captures an entire multi-layer decode step into a single
// executable graph, collapsing ~1,500-2,000 kernel launches/token down to 1 launch (<50 us).
// Uses ThreadLocal capture mode (safe with concurrent non-blocking streams in ROCm 10.2 / HIP 7.17)
// and attempts in-place hipGraphExecUpdate on recapture before falling back to reinstantiation.
class HipGraphRunner {
public:
    HipGraphRunner() = default;
    ~HipGraphRunner() { reset(); }

    HipGraphRunner(const HipGraphRunner&) = delete;
    HipGraphRunner& operator=(const HipGraphRunner&) = delete;

    void capture(hipStream_t stream, const std::function<void(hipStream_t)>& fn) {
        hipGraph_t new_graph = nullptr;
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        try {
            fn(stream);
        } catch (...) {
            hipGraph_t abandoned = nullptr;
            (void)hipStreamEndCapture(stream, &abandoned);
            if (abandoned) (void)hipGraphDestroy(abandoned);
            throw;
        }
        HIP_CHECK(hipStreamEndCapture(stream, &new_graph));

        if (exec_ != nullptr) {
            hipGraphNode_t err_node = nullptr;
            hipGraphExecUpdateResult update_res = hipGraphExecUpdateError;
            hipError_t upd_err = hipGraphExecUpdate(exec_, new_graph, &err_node, &update_res);
            if (upd_err == hipSuccess && update_res == hipGraphExecUpdateSuccess) {
                if (graph_) (void)hipGraphDestroy(graph_);
                graph_ = new_graph;
                captured_ = true;
                return;
            }
            (void)hipGetLastError();  // Clear non-fatal update mismatch error before reinstantiating.
            reset();
        }

        hipError_t inst_err = hipGraphInstantiate(&exec_, new_graph, nullptr, nullptr, 0);
        if (inst_err != hipSuccess) {
            (void)hipGraphDestroy(new_graph);
            HIP_CHECK(inst_err);
        }
        graph_ = new_graph;
        captured_ = true;
    }

    void launch(hipStream_t stream) const {
        if (!captured_) {
            throw std::runtime_error("HipGraphRunner::launch called before capture");
        }
        HIP_CHECK(hipGraphLaunch(exec_, stream));
    }

    bool is_captured() const { return captured_; }

    void reset() {
        if (exec_) { (void)hipGraphExecDestroy(exec_); exec_ = nullptr; }
        if (graph_) { (void)hipGraphDestroy(graph_); graph_ = nullptr; }
        captured_ = false;
    }

private:
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
    bool captured_ = false;
};

}  // namespace qwen4
