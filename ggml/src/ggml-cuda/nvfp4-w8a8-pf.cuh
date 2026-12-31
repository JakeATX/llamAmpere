#pragma once
// Ampere (sm_80 / sm_86 / sm_89) Dense NVFP4 Symmetric W8A8 INT8 Tensor-Core Prefill.
//
// Motivation:
//   On Ampere (sm_80/sm_86), dense GGML_TYPE_NVFP4 MUL_MAT with K >= 1024 bypasses FP16 HMMA and falls back
//   to legacy 16-element Q8_1 + m16n8k16 MMQ. By default this path uses Group-64 symmetric INT8 quantization
//   (weight ceiling 120 so dominant and half-scale NVFP4 sub-blocks are exact integers) for both weights and
//   activations (one FP32 scale per 64 elements along K, absorbing any fused tensor scale_2 once per group)
//   and runs m16n8k32.s8 cp.async + ldmatrix INT32-accumulated GEMM on Ampere/Ada (sm_80 / sm_86 / sm_89).
//   Group-128 (higher throughput) and per-row modes are opt-in via GGML_CUDA_NVFP4_W8A8_PF_GRP=128|0.
//   Huge vocab/output heads (M > 65536 or output.weight) are excluded by default.
//
// Precision:
//   - Group-64 mode (default): K % 64 == 0 required; INT32 accumulation within each 64-element group,
//     FP32 FMA epilogue per group using s_w[g, row] * s_a[g, col].
//   - Group-128 mode (GGML_CUDA_NVFP4_W8A8_PF_GRP=128): K % 128 == 0 required; higher throughput, coarser grouping.
//   - Per-row mode (GGML_CUDA_NVFP4_W8A8_PF_GRP=0): K % 64 == 0 and K <= 131072 so K * 127 * 127 < INT32_MAX;
//     single epilogue scale Y[col * M + row] = (float)acc * s_w[row] * s_a[col].
//   - Per-(context, device, stream) symmetric INT8 activation cache shares quantized activations across sibling
//     projections (e.g. Q/K/V/gate and ffn_gate/ffn_up) within a single graph evaluation, invalidated on any
//     overlapping write. Buffer growth doubles capacity and retires the old buffer until context teardown or
//     scratch release (zero device sync and zero free on the hot path, so captured CUDA graphs stay valid and
//     concurrent contexts capturing on other threads are never disrupted).
//
// Environment controls:
//   GGML_CUDA_NVFP4_W8A8_PF=0|1        kill switch (default ON unless LLAMA_DEFAULTS=legacy; =0 falls back to legacy MMQ)
//   GGML_CUDA_NVFP4_W8A8_PF_GRP        group size: 64 (default), 128 (opt-in perf), or 0 (opt-in per-row); invalid ignored w/ warn
//   GGML_CUDA_NVFP4_W8A8_PF_GRP_DOWN   optional ffn_down group override: 64 | 128 | 0 (unset follows PF_GRP)
//   GGML_CUDA_NVFP4_W8A8_PF_WCEIL      weight quantization ceiling: 120 (default, exact dominant/half sub-block) or 127
//   GGML_CUDA_NVFP4_W8A8_PF_HEAD=0|1   allow output head / M > 65536 on W8A8 (default 0 = exclude head)
//   GGML_CUDA_NVFP4_W8A8_PF_MIN_N      minimum token count N to engage (default 256)
//   GGML_CUDA_NVFP4_W8A8_PF_STRIP_MB   transient W_i8 pool scratch cap in MiB (default 160 on >=20 GiB, 64 otherwise)
//   GGML_CUDA_NVFP4_W8A8_PF_CFG        per-row tile override: 0=auto, 1=128x128x64x3, 2=128x64x64x3, 3=64x64x64x3,
//                                      4=128x128x128x3(W8), 5=128x128x128x3(W16), 6=64x128x128x3(W8), 7=128x64x128x3(W8)
//   GGML_CUDA_NVFP4_W8A8_PF_DEBUG=1    print summary counters to stderr at process exit

#include <cstddef>
#include <cstdint>

#ifdef GGML_CUDA_NVFP4_W8A8_STANDALONE
#include <cuda_runtime.h>
#else
#include "common.cuh"

bool ggml_cuda_nvfp4_w8a8_pf_enabled();

bool ggml_cuda_nvfp4_w8a8_pf_can_run(
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        int cc);

bool ggml_cuda_nvfp4_w8a8_pf_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        const ggml_tensor * scale = nullptr);

// Fused SwiGLU + optional skip-F32 + NVFP4 W8A8 ffn_down GEMM.
bool ggml_cuda_nvfp4_w8a8_pf_try_glu_mm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate,
        const ggml_tensor * up,
        ggml_tensor * glu_dst,
        const ggml_tensor * w_down,
        ggml_tensor * mm_dst,
        const ggml_tensor * scale,
        bool skip_f32_out);

// Per-graph-eval activation cache lifecycle hooks (O(1) no-ops when cache is empty).
void ggml_cuda_nvfp4_w8a8_pf_reset(ggml_backend_cuda_context * ctx);
void ggml_cuda_nvfp4_w8a8_pf_free(ggml_backend_cuda_context * ctx);
void ggml_cuda_nvfp4_w8a8_pf_invalidate(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes);
void ggml_cuda_nvfp4_w8a8_pf_note_freed(int device);
size_t ggml_cuda_nvfp4_w8a8_pf_retired_count(int device);
size_t ggml_cuda_nvfp4_w8a8_pf_strip_count();
#endif

namespace nvfp4_w8a8_pf {

// Tile config IDs (matches GGML_CUDA_NVFP4_W8A8_PF_CFG)
enum tile_cfg {
    CFG_AUTO              = 0,
    CFG_128x128x64_S3     = 1,
    CFG_128x64x64_S3      = 2,
    CFG_64x64x64_S3       = 3,
    CFG_128x128x128_S3    = 4,
    CFG_128x128x128_S3_W16= 5,
    CFG_64x128x128_S3     = 6,
    CFG_128x64x128_S3     = 7,
};

// Low-level async launchers (device pointers, stream-ordered).
void launch_unpack_row_i8(
        const void * w_nvfp4,
        int64_t stride_blk,
        int8_t * w_i8,
        float * s_w,
        int M,
        int K,
        const float * s_tensor,
        cudaStream_t stream,
        int wceil = 120);

void launch_quant_act_i8(
        const float * x_f32,
        int8_t * x_i8,
        float * s_a,
        int N,
        int K,
        cudaStream_t stream);

void launch_swiglu_quant_act_i8(
        const float * gate_f32,
        const float * up_f32,
        float * glu_f32_opt, // nullptr skips F32 write
        int8_t * x_i8,
        float * s_a,
        int N,
        int K,
        int device,
        cudaStream_t stream);

int pick_tile_cfg(int M, int N, int K, int nsm, int cfg_override);

void launch_gemm_i8(
        const int8_t * w_i8,
        const float * s_w,
        const int8_t * x_i8,
        const float * s_a,
        float * y_f32,
        int64_t ldy,
        int M,
        int N,
        int K,
        int cfg,
        int device,
        cudaStream_t stream);

// Group-128 launchers (default path; K % 128 == 0 required).
void launch_unpack_g128_i8(
        const void * w_nvfp4,
        int64_t stride_blk,
        int8_t * w_i8,
        float * s_w,
        int M,
        int K,
        const float * s_tensor,
        cudaStream_t stream,
        int wceil = 120);

void launch_quant_act_g128_i8(
        const float * x_f32,
        int8_t * x_i8,
        float * s_a,
        int N,
        int K,
        cudaStream_t stream);

void launch_swiglu_quant_act_g128_i8(
        const float * gate_f32,
        const float * up_f32,
        float * glu_f32_opt, // nullptr skips F32 write
        int8_t * x_i8,
        float * s_a,
        int N,
        int K,
        cudaStream_t stream);

void launch_gemm_g128_i8(
        const int8_t * w_i8,
        const float * s_w,
        const int8_t * x_i8,
        const float * s_a,
        float * y_f32,
        int64_t ldy,
        int M,
        int N,
        int K,
        int nsm,
        int device,
        cudaStream_t stream);

// Group-64 launchers (K % 64 == 0 required; BK=64, 52,224 B SMEM, group-aware swizzle).
void launch_unpack_g64_i8(
        const void * w_nvfp4,
        int64_t stride_blk,
        int8_t * w_i8,
        float * s_w,
        int M,
        int K,
        const float * s_tensor,
        cudaStream_t stream,
        int wceil = 120);

void launch_quant_act_g64_i8(
        const float * x_f32,
        int8_t * x_i8,
        float * s_a,
        int N,
        int K,
        cudaStream_t stream);

void launch_swiglu_quant_act_g64_i8(
        const float * gate_f32,
        const float * up_f32,
        float * glu_f32_opt, // nullptr skips F32 write
        int8_t * x_i8,
        float * s_a,
        int N,
        int K,
        cudaStream_t stream);

void launch_gemm_g64_i8(
        const int8_t * w_i8,
        const float * s_w,
        const int8_t * x_i8,
        const float * s_a,
        float * y_f32,
        int64_t ldy,
        int M,
        int N,
        int K,
        int nsm,
        int device,
        cudaStream_t stream);

} // namespace nvfp4_w8a8_pf
