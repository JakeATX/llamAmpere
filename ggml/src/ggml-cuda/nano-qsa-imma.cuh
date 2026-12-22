#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

// Ampere (sm_80+) INT8 Tensor-Core (m16n8k32.s8) decode QSA indexer for Q8_0 keys (n_embd=128, n_head=4, n_batch=1..4).
// Controlled by GGML_CUDA_NANO_QSA_IMMA (default OFF; flag-off byte-identical to stock qsa_decode_q8_dp4a_kernel).
// Computes exact block-32 INT8 dot products matching qsa_prefill_q8_tc_kernel; vs stock DP4A decode, measured
// healthy-case error on RTX 3090 is max_abs <= 0.00000381 (3.81e-6), NMSE ~7e-15 (ULP distance is unbounded near ReLU zero).

bool ggml_cuda_nano_qsa_decode_imma_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor *               dst,
        const char *                kp,
        size_t                      kstride,
        size_t                      kstream,
        const int32_t *             krows,
        bool                        rows_skip_dead,
        bool                        rotate,
        bool                        single_pass);
