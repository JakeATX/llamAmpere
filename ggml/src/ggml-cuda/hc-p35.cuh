#pragma once

#include "common.cuh"

// [P35-HCUP] Decode (T == 1) hyper-connection up mix for Q8_0 W_up with every weight load issued before the
// activation staging and the FMA loop (the base hcf_up_gate_q8 walks R/64 passes with `#pragma unroll 1`, so each
// pass waits a full DRAM round trip). Same float operations in the same order as hcf_up_gate_q8<1, 0>: bit-identical.
// GGML_CUDA_P35_HC_UP=1 turns it on (default off until gated).
bool ggml_cuda_p35_hc_up_enabled();
// returns false (nothing launched) when the shape is not covered (T != 1, R not 256 or 512)
bool ggml_cuda_p35_hc_up_q8(cudaStream_t stream, int T, const float * x, const float * wn, const float * act, const float * r,
        const char * wu, int64_t su, int n_embd, int R, float out_scale, float * dst);

// [P35-HCDOWN] Decode (T == 1) Q8_0 hyper-connection down/inject with fused finish, EXACT accumulation only.
// Same arithmetic as q4p_down_partial_q8<1, FOLD, ALIGNED4=true, EXACT=true> (bit-identical) with:
//   - activation staging by 4 warps instead of 1 (warp 0 still sums the ssq terms in the base order)
//   - the last-CTA finish reads its 16 partials with 128 threads instead of 32 (base cc then s order kept)
// GGML_CUDA_P35_HC_DOWN=1 turns it on; =2 also issues all weight loads before the tail-word smem stores (same bits); =3 uses 2 rows per warp (same bits).
struct p35_post_fold {
    const float * blk;
    const float * post;
    const float * res;
    float *       h;
    int64_t       sb1;
    int64_t       sp0;
    int64_t       sp1;
};
bool ggml_cuda_p35_hc_down_enabled();
// row blocks (grid.x) the launch uses for n_rows: the caller sizes ssq as n_rb * n_chunks
int ggml_cuda_p35_hc_down_n_rb(int n_rows);
// fold == false: x is read directly. cnt_off: counter slot offset (slot * 64), >= 0 required. Returns false if not covered.
bool ggml_cuda_p35_hc_down_q8(cudaStream_t stream, bool fold, const float * x, const float * wn,
        const char * wd, int64_t sd, const char * wi, int64_t si, int R, int n_rows, int hc_dim,
        float * P, float * ssq, int cnt_off, int n_embd, float eps, float lo_scale, float inj_scale,
        float * dst, const p35_post_fold & pf);
