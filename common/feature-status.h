#pragma once

#include "common.h"

#include <string>
#include <vector>

// fork (FEATLOG): on by default (LLAMA_LOG_FEATURES=0|off|false|no silences it); prints, after the main context is created and after the DEFPATH
// "engaged path" block, one WARN-level "features" block: the main auto / opt-in features ON / OFF / AUTO / NO-OP with a
// short reason, and one WARN line per feature env var that is set but cannot fire in this config (FEATURE-WHY-NOT:
// threshold above -ub, no eligible weight, MoE expert matmuls, a _MIN knob without its switch, LSA without a usable
// map). Log only: it reads env vars, params, the context's -ub and the GGUF tensor tables; no compute path changes.
void common_feature_status_report(const common_params & params, const llama_model * model, const llama_context * ctx);

// false when LLAMA_LOG_FEATURES is 0 / off / false / no (block and WHY-NOT lines both hidden)
bool common_feature_status_enabled();

// pieces of the report, exposed for tests/test-feature-status.cpp
struct common_feature_tensor {
    std::string name;
    ggml_type   type;
    int64_t     ne[4];
};
struct common_feature_census {
    bool ok = false; // false: tables unreadable or incomplete -> no weight-based verdicts
    std::vector<common_feature_tensor> tensors;
};
// header-only read of the model's tensor tables (every split of a split model)
common_feature_census common_feature_read_census(const std::string & path);

struct common_feature_eval {
    std::vector<std::string> rows;    // "  [STATE] name reason"; SET = switch on, weights not checked (census unreadable)
    std::vector<std::string> why_not; // "[FEATURE-WHY-NOT] name: reason and fix"
};
// facts the report knows but common_params does not hold
struct common_feature_extra {
    bool server         = false; // running inside llama-server (only it has a prompt cache)
    bool decision_model = false; // typed decision model (the server leaves the prompt cache off for it)
};
common_feature_eval common_feature_status_eval(const common_params & params, uint32_t n_ubatch, bool moe,
                                               const common_feature_census & census, const common_feature_extra & ex = {});
