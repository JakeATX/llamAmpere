#pragma once

// Internal lifecycle hooks invoked by ggml-cuda.cu on backend init/free so keep-warm
// resources (thread, stream, event, mapped host flag) are torn down cleanly when the
// last CUDA backend on the warmed device (or in the process) is freed.
void ggml_cuda_keep_warm_on_backend_init(int device);
void ggml_cuda_keep_warm_on_backend_free(int device);
