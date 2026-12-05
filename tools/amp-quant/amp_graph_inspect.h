#pragma once

#include "amp_cal_format.h"
#include "ggml.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

// Architecture-agnostic DAG observer attached during pass 0 of cb_eval (ask == true).
// Records every graph node's op and input pointers, then resolves:
//   1. All quantizable MUL_MAT / MUL_MAT_ID weight tensors & live ggml_tensor* handles
//   2. Exact shared-input Hessian groups (deduplicating weights sharing the same src1 activation)
//   3. Fail-closed RMSNorm -> linear consumer groups (for algebraic PIS folding)
//   4. SwiGLU / GeGLU (gate, up, down) triplets (for bit pairing & up->down folding)
//   5. Per-head gated norm -> linear folds (e.g., GDN ssm_norm -> ssm_out)
class GraphInspector {
public:
    struct NodeSnap {
        const ggml_tensor * ptr     = nullptr;
        ggml_op             op      = GGML_OP_NONE;
        int32_t             op_sub  = 0; // unary/glu subtype when applicable
        ggml_type           type    = GGML_TYPE_F32;
        int64_t             ne[4]   = { 0, 0, 1, 1 };
        const ggml_tensor * src[4]  = { nullptr, nullptr, nullptr, nullptr };
        const ggml_tensor * view_src = nullptr;
        std::string         name;
    };

    struct MatMulSite {
        const ggml_tensor * node_ptr        = nullptr;
        const ggml_tensor * weight_tensor   = nullptr; // unwrapped model weight tensor
        const ggml_tensor * act_canonical   = nullptr; // unwrapped canonical src1 activation node
        std::string         weight_name;
        bool                is_moe_id       = false;
        uint32_t            hess_group_id   = UINT32_MAX;
    };

    void reset();

    // Call for EVERY node visited during pass 0 of cb_eval(t, ask=true) or over a ggml_cgraph.
    void observe_node(const ggml_tensor * t);

    // Convenience helper for unit tests: inspect all nodes in a ggml_cgraph directly.
    void inspect_cgraph(const ggml_cgraph * gf);

    // Finalize DAG analysis and emit verified AmpTopology + group mappings.
    AmpTopology finalize();

    // Lookup canonical weight name after stripping backend prefixes (e.g. "CUDA0#blk.0.attn_q.weight#0" -> "blk.0.attn_q.weight").
    static std::string canonical_tensor_name(const char * raw_name);

    // Access discovered live model weight handles (for --probe in-place noise injection).
    const std::unordered_map<std::string, const ggml_tensor *> & live_weights() const { return live_weights_; }
    const std::unordered_map<std::string, uint32_t> & weight_to_group() const { return weight_to_group_; }
    const std::vector<MatMulSite> & matmul_sites() const { return matmul_sites_; }

private:
    const ggml_tensor * unwrap_passthrough(const ggml_tensor * t) const;
    const ggml_tensor * unwrap_weight(const ggml_tensor * t) const;

    std::vector<NodeSnap>                                nodes_;
    std::unordered_map<const ggml_tensor *, size_t>      node_idx_;
    std::unordered_map<std::string, const ggml_tensor *> live_weights_;
    std::unordered_map<std::string, uint32_t>            weight_to_group_;
    std::vector<MatMulSite>                              matmul_sites_;
};

} // namespace amp
