#pragma once

#include "amp_cal_format.h"
#include "ggml.h"

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace amp {

// Architecture-agnostic DAG observer attached during pass 0 of cb_eval (ask == true).
// Records every graph node's op and ALL GGML_MAX_SRC (12) input pointers, then resolves:
//   1. Quantizable MUL_MAT / MUL_MAT_ID model weight tensors (strictly GGML_BACKEND_BUFFER_USAGE_WEIGHTS when allocated)
//   2. Exact shared-input Hessian groups (only unwrapping shape/stride/offset-preserving passthroughs)
//   3. Fail-closed RMSNorm -> linear consumer groups (blacklisting any shared norm weight with ANY unsafe use!)
//   4. SwiGLU / GeGLU (gate, up, down) triplets (rejecting non-linear SWIGLU_OAI / SWIGLU_CLAMP, verifying full consumer exclusivity)
//   5. Per-head gated norm -> linear folds (e.g., GDN ssm_norm -> ssm_out)
class GraphInspector {
public:
    struct NodeSnap {
        const ggml_tensor * ptr        = nullptr;
        ggml_op             op         = GGML_OP_NONE;
        int32_t             op_sub     = 0;
        ggml_type           type       = GGML_TYPE_F32;
        int64_t             ne[4]      = { 0, 0, 1, 1 };
        size_t              nb[4]      = { 0, 0, 0, 0 };
        size_t              view_offs  = 0;
        const ggml_tensor * src[GGML_MAX_SRC]{};
        const ggml_tensor * view_src   = nullptr;
        bool                has_buffer = false;
        bool                is_weights_buf = false;
        std::string         name;
    };

    struct MatMulSite {
        const ggml_tensor * node_ptr      = nullptr;
        const ggml_tensor * weight_tensor = nullptr;
        const ggml_tensor * act_canonical = nullptr;
        std::string         weight_name;
        bool                is_moe_id     = false;
        uint32_t            hess_group_id = UINT32_MAX;
    };

    // require_weights_buffer: true for real llama.cpp models (excludes KV caches & scheduler offload copies),
    //                         false only for synthetic no-alloc ggml_cgraph unit tests.
    void reset(bool require_weights_buffer = true);

    // Optional allowlist of exact tensor names present in the input GGUF file.
    // When non-empty, rejects any runtime-synthesized or cache-bank tensors (e.g. moe_cache.*).
    void set_allowed_weight_names(const std::unordered_set<std::string> & names) {
        allowed_weight_names_ = names;
    }

    void observe_node(const ggml_tensor * t);
    void inspect_cgraph(const ggml_cgraph * gf);
    AmpTopology finalize();

    static std::string canonical_tensor_name(const char * raw_name);

    const std::unordered_map<std::string, const ggml_tensor *> & live_weights() const { return live_weights_; }
    const std::unordered_map<std::string, uint32_t> & weight_to_group() const { return weight_to_group_; }
    const std::vector<MatMulSite> & matmul_sites() const { return matmul_sites_; }

private:
    bool is_shape_preserving_passthrough(const NodeSnap & ns, const ggml_tensor * parent) const;
    const ggml_tensor * unwrap_passthrough(const ggml_tensor * t) const;
    const ggml_tensor * unwrap_weight(const ggml_tensor * t) const;
    bool is_admitted_weight_leaf(const ggml_tensor * t) const;

    bool                                                 require_weights_buffer_ = true;
    std::unordered_set<std::string>                      allowed_weight_names_;
    std::vector<NodeSnap>                                nodes_;
    std::unordered_map<const ggml_tensor *, size_t>      node_idx_;
    std::unordered_map<std::string, const ggml_tensor *> live_weights_;
    std::unordered_map<std::string, uint32_t>            weight_to_group_;
    std::vector<MatMulSite>                              matmul_sites_;
};

} // namespace amp
