#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(AMP_TAPE_OPS_HAS_CUDA)
#include <cuda_runtime.h>
#else
struct CUstream_st;
typedef struct CUstream_st * cudaStream_t;
#endif

namespace amp_tape_ops {

// Per-op bitmask read from environment variable AMP_TAPE_OPS_GPU.
// Unset / empty defaults to AMP_TAPE_OPS_GPU_ALL (all bits enabled).
// Set to "0" to force CPU fallback for every op, or combine bits (decimal or 0x hex).
enum AmpTapeOpsGpuBit : uint32_t {
    AMP_TAPE_OPS_GPU_GDN      = 1u << 0,
    AMP_TAPE_OPS_GPU_SSM_CONV = 1u << 1,
    AMP_TAPE_OPS_GPU_ALL      = AMP_TAPE_OPS_GPU_GDN | AMP_TAPE_OPS_GPU_SSM_CONV,
};

enum AmpTapeOpsStatus : int {
    AMP_TAPE_OPS_OK          = 0,
    AMP_TAPE_OPS_DISABLED    = 1, // Kill-switch bit cleared in AMP_TAPE_OPS_GPU
    AMP_TAPE_OPS_UNSUPPORTED = 2, // Invalid args, shape out of range, or overflow
    AMP_TAPE_OPS_CUDA_ERROR  = 3, // CUDA runtime / launch / alloc failure
};

// Reads AMP_TAPE_OPS_GPU from the environment. Unparseable values return 0 (fail-safe to CPU).
uint32_t amp_tape_ops_gpu_mask();

// Returns recommended forward-recompute checkpoint stride C for the active or given CUDA device:
//   C = 1  for A100-class (cc 8.0, 80 GiB HBM: store every state)
//   C = 16 for RTX 3090-class (cc 8.6) and other GPUs
// Respects optional AMP_GDN_CKPT_STRIDE env override if set to a positive integer.
int amp_gdn_bwd_default_ckpt_stride(int device = -1);

// Computes required device workspace size in bytes for amp_gdn_bwd_cuda.
// Returns false on invalid dimensions or size overflow.
// `ckpt_stride == 0` selects amp_gdn_bwd_default_ckpt_stride().
bool amp_gdn_bwd_workspace_bytes(
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        int ckpt_stride,
        size_t * out_bytes,
        int device = -1);

// Exact FP32 GPU backward for GGML_OP_GATED_DELTA_NET matching amp::amp_gdn_bwd_cpu verbatim.
//
// All tensor pointers must be device pointers in FP32 with the exact shapes/layouts of amp_gdn_bwd_cpu:
//   q          : [S_v, H_q, T, B_q]
//   k          : [S_v, H_k, T, B_k]
//   v          : [S_v, H,   T, B]
//   g          : [G_d, H,   T, B]   (G_d == 1 scalar gate, or G_d == S_v vector KDA gate)
//   beta       : [1,   H,   T, B]
//   state_init : [S_v, S_v, H, B]   or nullptr (treated as zeros)
//   g_attn_out : [S_v, H,   T, B]   (prefix of gdn_out)
//   gq_out     : [S_v, H_q, T, B_q]
//   gk_out     : [S_v, H_k, T, B_k]
//   gv_out     : [S_v, H,   T, B]
//   gg_out     : [G_d, H,   T, B]
//   gbeta_out  : [1,   H,   T, B]
//   gstate_out : [S_v, S_v, H, B]   or nullptr
//
// Gate form: decay = expf(clamp(g, -60.0f, 20.0f)). Never inverts the recurrence.
// Workspace: if workspace == nullptr, a temporary device buffer is allocated and freed before return.
//            If provided, workspace_bytes must be >= amp_gdn_bwd_workspace_bytes(...).
// Determinism: when H_q < H || B_q < B (or H_k < H || B_k < B), per-head partials are reduced in
//              ascending (b, h) order, so outputs are bit-identical across ckpt_stride values.
AmpTapeOpsStatus amp_gdn_bwd_cuda(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * state_init,
        const float * g_attn_out,
        int64_t S_v, int64_t H, int64_t H_q, int64_t H_k,
        int64_t T, int64_t B, int64_t B_q, int64_t B_k, int64_t G_d,
        float * gq_out,
        float * gk_out,
        float * gv_out,
        float * gg_out,
        float * gbeta_out,
        float * gstate_out,
        int ckpt_stride,
        void * workspace,
        size_t workspace_bytes,
        cudaStream_t stream);

// Exact FP32 GPU backward for GGML_OP_SSM_CONV matching amp::amp_ssm_conv_bwd_cpu verbatim.
//
// All tensor pointers must be device pointers in FP32:
//   g_out       : [nr,  n_t, n_s]
//   conv_kernel : [nc,  nr]
//   g_src0_out  : [ncs, nr,  n_s]   where ncs == nc - 1 + n_t
AmpTapeOpsStatus amp_ssm_conv_bwd_cuda(
        const float * g_out,
        const float * conv_kernel,
        int64_t nc, int64_t ncs, int64_t nr, int64_t n_t, int64_t n_s,
        float * g_src0_out,
        cudaStream_t stream);

// Human-readable error string for a status code.
const char * amp_tape_ops_status_str(AmpTapeOpsStatus st);

} // namespace amp_tape_ops
