#pragma once

#include "common.cuh"

// [P35-HCUP] Decode (T == 1) hyper-connection up mix for Q8_0 W_up with every weight load issued before the
// activation staging and the FMA loop (the base hcf_up_gate_q8 walks R/64 passes with `#pragma unroll 1`, so each
// pass waits a full DRAM round trip). Same float operations in the same order as hcf_up_gate_q8<1, 0>: bit-identical.
// GGML_CUDA_P35_HC_UP=0 turns it off (kill switch).
bool ggml_cuda_p35_hc_up_enabled();
// returns false (nothing launched) when the shape is not covered (T != 1, R not 256 or 512)
bool ggml_cuda_p35_hc_up_q8(cudaStream_t stream, int T, const float * x, const float * wn, const float * act, const float * r,
        const char * wu, int64_t su, int n_embd, int R, float out_scale, float * dst);
