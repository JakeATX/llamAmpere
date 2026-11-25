// [INKGQA-4] host side of the direct 4/4 tile loader for the packed D128 SJ-KVaRN prefill route (see inkgqa-direct.cuh).
// The kernel is not in the tree yet: every shape is declined and the caller keeps its expand route.

#include "inkgqa-direct.cuh"

bool ggml_cuda_inkgqa_direct_supported(const int device, const int g, const int T, const int n_kv, const bool mask_packed,
        const bool has_lse, const bool has_sinks) {
    GGML_UNUSED_VARS(device, g, T, n_kv, mask_packed, has_lse, has_sinks);
    // (reached only with GGML_CUDA_INKGQA_DIRECT=1 and GGML_CUDA_INKGQA_FAR=1)
    static bool told = false;
    if (!told) {
        told = true;
        GGML_LOG_WARN("[INKGQA] GGML_CUDA_INKGQA_DIRECT=1: the direct 4/4 tile loader is not built in, "
                "the expand route runs (direct ENGAGED 0)\n");
    }
    return false;
}

void ggml_cuda_inkgqa_direct_run(ggml_backend_cuda_context & ctx, const ink_gqa_direct_job & job) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(job);
    GGML_ABORT("INKGQA direct: no kernel (ggml_cuda_inkgqa_direct_supported() declines every shape)");
}
