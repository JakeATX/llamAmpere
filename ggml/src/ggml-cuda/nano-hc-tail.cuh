#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// [NANO-CLIMB Unit B] Opt-in bit-exact N=1 hyper-connection tail fusions for
// NemoChonk Nano (env LLAMA_NANO_FUSE_TAIL=1, default OFF):
//   1. nano_hc_write_add_f32     : MUL_MAT(w[1,3], u[1,E]) + ADD(p_mix[3,E], p_wu[3,E])
//   2. nano_dual_rms_norm_mul_f32: paired RMS_NORM_0+MUL_0 + RMS_NORM_1+MUL_1 (2 CTAs x 1024)
using ggml_cuda_nano_is_local_fn = bool (*)(const ggml_backend_cuda_context &, const ggml_tensor *);

bool    ggml_cuda_nano_hc_tail_enabled();
void    ggml_cuda_nano_hc_tail_add_alloc_deps(const ggml_cgraph * cgraph,
                                              ggml_backend_graph_optimize_params * params);
int     ggml_cuda_try_nano_hc_write_add(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                        ggml_cuda_nano_is_local_fn is_local);
int     ggml_cuda_try_nano_dual_rms_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                         ggml_cuda_nano_is_local_fn is_local);
bool    ggml_cuda_nano_hc_k1_diag(ggml_backend_cuda_context & ctx, int out_info[4]);
bool    ggml_cuda_nano_hc_tail_guard_selftest();
#ifdef USE_CUDA_GRAPH
bool    ggml_cuda_nano_hc_tail_graph_matches(ggml_cuda_graph * graph, const ggml_cgraph * cgraph, bool update);
bool    ggml_cuda_nano_hc_tail_count_graph_kernels(cudaGraph_t cuda_graph,
                                                   int64_t &   out_write_add,
                                                   int64_t &   out_dual_rms_norm);
#endif
