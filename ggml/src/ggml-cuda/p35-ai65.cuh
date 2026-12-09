#pragma once

#include "common.cuh"

// [P35-AI65PF] T=1 AI65NL dp4a full-slab dense matvec (RB 256, SLABS 1, nslabs < 2048) with the first rotation's weight
// words of every warp loaded before the LUT staging and the activation WHT, so the weight fetch overlaps them.
// Same arithmetic in the same order as k_ai65nl_t1_dp4a_full<KW, 256, 1> (bit-identical output).
// GGML_CUDA_P35_AI65PF=1 turns it on (default off until gated).
bool ggml_cuda_p35_ai65pf_enabled();
// kw: the warp count the base dispatch picked (3, 4, 5, 8, 9, 10, 12 or 16). Returns false if not covered.
bool ggml_cuda_p35_ai65pf_full(const uint8_t * W, const float * X, float * Y, int nslabs, int K, int kw, cudaStream_t stream);
