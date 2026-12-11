#pragma once

#include "common.h"

// fork (FEATLOG): LLAMA_LOG_FEATURES=1 (default off) prints, after the main context is created and after the DEFPATH
// "engaged path" block, one WARN-level "features" block: the main auto / opt-in features ON / OFF / AUTO / NO-OP with a
// short reason, and one WARN line per feature env var that is set but cannot fire in this config (FEATURE-WHY-NOT:
// threshold above -ub, no eligible weight type, MoE expert matmuls, a _MIN knob without its switch). Log only: it reads
// env vars, params, the context's -ub and the GGUF tensor-type table; no compute path changes.
void common_feature_status_report(const common_params & params, const llama_model * model, const llama_context * ctx);
