#pragma once
// Ampere (sm_80 / sm_86 / sm_89) Dense NVFP4 Per-Row Symmetric W8A8 INT8 Tensor-Core Prefill.
//
// Motivation:
//   On Ampere (sm_80/sm_86), dense GGML_TYPE_NVFP4 MUL_MAT with K >= 1024 bypasses FP16 HMMA and falls back
//   to legacy 16-element Q8_1 + m16n8k16 MMQ. Real NVFP4 weight rows have tight sub-block scale spread
//   (~1.7x median, <3x max), so unpacking each row on the fly into symmetric INT8 + one FP32 scale per row
//   (absorbing any fused tensor scale_2 once per row) adds <1% weight error while running pure m16n8k32.s8
//   cp.async + ldmatrix INT32-accumulated GEMM at ~190-230 TOPS on RTX 3090 (sm_86).
//
// Precision:
//   - Exact INT32 accumulation across the entire K dimension (guarded to K <= 131072 so K * 127 * 127 < INT32_MAX).
//   - Single epilogue scale: Y[col * M + row] = (float)acc * s_w[row] * s_a[col].
//   - Per-token symmetric INT8 activation cache shares quantized activations across sibling projections
//     (e.g. Q/K/V/gate and ffn_gate/ffn_up) within a single graph evaluation, invalidated on any overlapping write.
//
// Environment controls:
//   GGML_CUDA_NVFP4_W8A8_PF=0|1      kill switch (default ON once verified; =0 falls back to legacy MMQ)
//   GGML_CUDA_NVFP4_W8A8_PF_MIN_N    minimum token count N to engage (default 128)
//   GGML_CUDA_NVFP4_W8A8_PF_STRIP_MB transient W_i8 pool scratch cap in MiB (default 160 on >=20 GiB, 64 otherwise)
//   GGML_CUDA_NVFP4_W8A8_PF_CFG      tile override: 0=auto, 1=128x128x64x3, 2=128x64x64x3, 3=64x64x64x3,
//                                    4=128x128x128x3(W8), 5=128x128x128x3(W16), 6=64x128x128x3(W8), 7=128x64x128x3(W8)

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
void ggml_cuda_nvfp4_w8a8_pf_invalidate(ggml_backend_cuda_context & ctx, const void * ptr, size_t nbytes);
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
        cudaStream_t stream);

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

} // namespace nvfp4_w8a8_pf
