#pragma once

#include "common.cuh"

// selector switches for tests and the microbench: -1 = the environment default, else 0/1 (prethresh 0/1/2, min units,
// z x 10). Not thread-safe; set before the ops run.
struct ggml_cuda_lsa_sel_opts {
    int fast;          // GGML_LSA_SEL_FAST
    int wide;          // GGML_LSA_SEL_WIDE
    int shared_once;   // GGML_LSA_SEL_SHARED_ONCE
    int prethresh;     // GGML_LSA_SEL_PRETHRESH
    int prethresh_min; // GGML_LSA_SEL_PRETHRESH_MIN
    int prethresh_z10; // GGML_LSA_SEL_PRETHRESH_Z x 10 (default 45)
    float prethresh_z;     // with prethresh_z_set: z as given (overrides prethresh_z10)
    int   prethresh_z_set; // 0 unset, 1 validated like the environment value, 2 raw (tests of the kernel clamp)
};

void ggml_cuda_lsa_sel_set_test_opts(const ggml_cuda_lsa_sel_opts * o);

// GGML_LSA_SEL_PRETHRESH_Z validation: finite z in [0, 100] (clamped above), else the default 4.5
float ggml_cuda_lsa_sel_prethresh_z_valid(float z);

// GGML_OP_LSA_BLOCK_SELECT on CUDA (fork, opt-in LSA block pick; see ggml.h): one block per row ranks the blocks and
// marks the kb best eligible ones. Same selection as the CPU op, ties included (ties go to the lower block index).
void ggml_cuda_lsa_block_select(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_lsa_block_select_supported(const ggml_tensor * op);

// GGML_OP_LSA_UNIT_LSE on CUDA (fork, opt-in LSA pick; see ggml.h): index scoring + unit logsumexp in one kernel.
void ggml_cuda_lsa_unit_lse(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_lsa_unit_lse_supported(const ggml_tensor * op);
