#pragma once

#include "qsa-resident-clock.cuh"

// Opt-in coalesced QSA CLOCK 4-cell resolve and miss-page copy
// (GGML_CUDA_QSA_CLOCK_FAST=1, default OFF; =2 adds device byte-exact self-check).
int ggml_cuda_qsa_clock_fast_mode();

bool ggml_cuda_qsa_clock_fast_prepare(
        const ggml_cuda_qsa_clock_map & m,
        const int32_t * desc,
        const int32_t * ids,
        size_t          ids_pitch,
        int             width,
        int             queries,
        const char *    mask,
        size_t          mask_pitch,
        int             mask_n,
        int             mask_kind,
        cudaStream_t    stream);
