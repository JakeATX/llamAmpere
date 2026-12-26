#pragma once

#include "common.cuh"

// Dense S4G64 W4A8 verify/decode GEMM for 5..16 activation columns (speculative verify widths).
// Streams weights with direct coalesced loads (no SMEM staging, no CTA barrier in the K loop),
// splits K across the warps of a CTA and reduces once at the end, so no separate split-K launch.
// Consumes the same A8 activations (x_q [N][K] int8, xs [K/64][xs_stride] f32) as the existing
// IMMA decode kernel, with the same per-64 integer dot products.
//
// GGML_CUDA_S4G64_VLDG=1|0 (default 0 in code; the muse-glimmer row of common/arch-defaults.cpp sets 1): route dense
// S4G64 products with 5..16 columns here. Rounding-level (float sum order), so other S4G64 models keep the IMMA path.
// GGML_CUDA_S4G64_VLDG_CFG=<nw><nmt><unr> (e.g. 424) forces one launch shape (tuning only).
bool ggml_cuda_s4g64_vldg_enabled();
bool ggml_cuda_s4g64_vldg_try(
        const void *   w_data,
        const int8_t * x_q,
        const float *  xs,
        float *        y,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int            nsm,
        cudaStream_t   stream);

// GGML_CUDA_S4G64_GLU=1|0 (default 1): dense S4G64 MUL_MAT(gate) + MUL_MAT(up) + GLU(SWIGLU, split) with 5..16 columns as one
// VLDG launch (needs GGML_CUDA_S4G64_VLDG=1). Same NW as the unfused products and ggml's swiglu epilogue: bit-identical.
bool ggml_cuda_s4g64_glu_enabled();
bool ggml_cuda_s4g64_vldg_glu_covered(int M, int K, int N, int nsm);
bool ggml_cuda_s4g64_vldg_glu_try(
        const void *   w_gate,
        const void *   w_up,
        const int8_t * x_q,
        const float *  xs,
        float *        y,
        int64_t        y_stride,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int            nsm,
        cudaStream_t   stream);

// GGML_CUDA_S4G64_ACT_SHARE=1|0 (default 1, =0 disables): dense S4G64 products with <= 64 columns that read the same src1 in the
// same graph eval (ffn_gate/ffn_up, attn_gate after another S4G64 reader) run the D*H64 + A8 writer once. The writer
// output depends only on src1 and K (fixed default D*H64 signs), so the second reader is bit-identical.
bool ggml_cuda_s4g64_act_share_enabled();
// only the src1 named here (a graph tensor, never a rotated copy over pool memory) may be shared; nullptr clears it
void ggml_cuda_s4g64_act_share_allow(const ggml_tensor * src1);
// persistent buffer of >= need bytes for (x_q, xs) of src1; hit = it already holds the writer output for this eval
char * ggml_cuda_s4g64_act_share(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int N, size_t need, bool & hit);
void   ggml_cuda_s4g64_act_share_free(ggml_backend_cuda_context * ctx);

// GGML_CUDA_AI8H_ACT_SHARE=1|0 (default 1, =0 disables; bit-exact): AI8H readers of one src1 (attn_k + attn_v) share the rot-quant output
// (same cache as the S4G64 share, keyed by format so an S4G64 reader of the same src1 never sees AI8H bytes).
bool ggml_cuda_ai8h_act_share_enabled();
void ggml_cuda_ai8h_act_share_allow(const ggml_tensor * src1);
char * ggml_cuda_ai8h_act_share(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int N, size_t need, bool & hit, int act_span);
