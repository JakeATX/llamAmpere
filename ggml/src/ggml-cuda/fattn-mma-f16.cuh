#pragma once

#include "common.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-config.h"
#include "fattn-tilerot.h"
#include "fattn-query-layout.cuh"
#include "../ggml-sjkvarn.h"

#include <atomic>
#include <initializer_list>

using namespace ggml_cuda_mma;

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_turing(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 128, 2,  64, 128, 128,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  64, 128, 128,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_volta(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8,  64, 4,  32, 256, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16,  64, 4,  32, 256, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512,  8,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 16,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 32, 128, 2,  32, 160, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 64, 256, 1,  32, 160, 128,  64, 1, false);

    // TODO tune specifically for Volta
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_rdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 128, 2,  64,  32,  32,  32, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 128, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 128, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8,  64, 2,  32,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16,  64, 2,  32,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 128, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 128, 2,  64,  48,  48,  48, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8,  64, 2,  32,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16,  64, 2,  32,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 128, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 128, 2,  64,  56,  56,  56, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8,  64, 2,  32,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16,  64, 2,  32,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 128, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 128, 2,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8,  64, 2,  32,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16,  64, 2,  32,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 128, 2,  64,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 128, 2,  64,  96,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8,  64, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16,  64, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 256, 2,  64, 128, 128,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 256, 2,  64, 128, 128,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 128, 2,  32, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 128, 2,  32, 128, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 128, 2,  32, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    // Fall back to ampere config rather than upstream's zero-sentinel —
    // template instances (e.g. fattn-mma-f16-instance-ncols1_1-ncols2_16.cu)
    // do constexpr arithmetic on the returned config (np = nwarps * cols_per_warp /
    // ncols, etc); a sentinel with nwarps=0 triggers compile-time div/mod-by-zero
    // under -Werror,-Wdivision-by-zero on the HIP quality build.
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_cdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 1,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 256, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 256, 3,  64,  32,  32,  32, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 256, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 256, 2,  64,  48,  48,  48, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 256, 2,  64,  56,  56,  56, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 256, 2,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 512, 1,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 512, 1,  64, 128, 128,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  64, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  64, 128, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  64, 160, 128, 128, 1, true);

    // D=640: padded turbo KV cache for GLM-4.7 Flash (ncols2=16 only, same tiles as D=576)
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(640, 512, 64, 256, 1,  64, 160, 128, 128, 1, true);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

template <bool preserve_cand = false>
static __host__ fattn_mma_config ggml_cuda_fattn_mma_get_config(const int DKQ, const int DV, const int ncols, const int cc) {
    if (ampere_mma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols, preserve_cand);
    }
    if (turing_mma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_turing(DKQ, DV, ncols);
    }
    if (amd_mfma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_cdna(DKQ, DV, ncols);
    }
    if (amd_wmma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_rdna(DKQ, DV, ncols);
    }
    GGML_ASSERT(volta_mma_available(cc));
    return ggml_cuda_fattn_mma_get_config_volta(DKQ, DV, ncols);
}

template <bool preserve_cand = false>
static constexpr __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config(const int DKQ, const int DV, const int ncols) {
#if defined(AMPERE_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols, preserve_cand);
#elif defined(TURING_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_turing(DKQ, DV, ncols);
#elif defined(AMD_MFMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_cdna(DKQ, DV, ncols);
#elif defined(VOLTA_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_volta(DKQ, DV, ncols);
#elif defined(AMD_WMMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_rdna(DKQ, DV, ncols);
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols);
    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
#endif // defined(AMPERE_MMA_AVAILABLE)
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nthreads(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).nthreads;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nthreads(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).nthreads;
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_occupancy(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).occupancy;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_occupancy(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).occupancy;
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).nbatch_fa;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).nbatch_fa;
}

// [#39] nbatch_fa seam for the fused packed-KV decode: KV rows per tile for tq5_0 / tq6_0 K at head size 256 and
// ncols 8 / 16 on Ampere, set at build time (-DGGML_CUDA_FATTN_TQ_NBFA_C8=32|64, -DGGML_CUDA_FATTN_TQ_NBFA_C16=32|64;
// 0 = the config table: 64 at ncols 8, 32 at ncols 16). Other K types and head sizes keep the table. The online
// softmax rescales once per tile, so another value changes the rounding order: not bit-exact, check KLD with speed.
#ifndef GGML_CUDA_FATTN_TQ_NBFA_C8
#define GGML_CUDA_FATTN_TQ_NBFA_C8 0
#endif
#ifndef GGML_CUDA_FATTN_TQ_NBFA_C16
#define GGML_CUDA_FATTN_TQ_NBFA_C16 0
#endif
static_assert(GGML_CUDA_FATTN_TQ_NBFA_C8  == 0 || GGML_CUDA_FATTN_TQ_NBFA_C8  == 32 || GGML_CUDA_FATTN_TQ_NBFA_C8  == 64, "bad GGML_CUDA_FATTN_TQ_NBFA_C8");
static_assert(GGML_CUDA_FATTN_TQ_NBFA_C16 == 0 || GGML_CUDA_FATTN_TQ_NBFA_C16 == 32 || GGML_CUDA_FATTN_TQ_NBFA_C16 == 64, "bad GGML_CUDA_FATTN_TQ_NBFA_C16");

static constexpr __host__ __device__ int ggml_cuda_fattn_tq_nbatch_fa(
        const int DKQ, const int DV, const int ncols, const ggml_type type_K, const bool ampere, const int nbatch_fa) {
    // Full 512-channel rows need 64 token rows for the four-warp, eight-column MMA tile.
    if (DKQ == 512 && DV == 512 && type_K == GGML_TYPE_I8) { return 64; }
    if (!ampere || DKQ != 256 || DV != 256 || (type_K != GGML_TYPE_TQ5_0 && type_K != GGML_TYPE_TQ6_0)) {
        return nbatch_fa;
    }
    if (ncols == 8 && GGML_CUDA_FATTN_TQ_NBFA_C8 != 0) {
        return GGML_CUDA_FATTN_TQ_NBFA_C8;
    }
    if (ncols == 16 && GGML_CUDA_FATTN_TQ_NBFA_C16 != 0) {
        return GGML_CUDA_FATTN_TQ_NBFA_C16;
    }
    return nbatch_fa;
}

// nbatch_fa for a K type: the host launcher and the kernel must agree (tile count, mask and KV smem, staging)
template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols, const ggml_type type_K, const int cc) {
    return ggml_cuda_fattn_tq_nbatch_fa(DKQ, DV, ncols, type_K, ampere_mma_available(cc), ggml_cuda_fattn_mma_get_nbatch_fa<preserve_cand>(DKQ, DV, ncols, cc));
}

template <ggml_type type_K, bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_fa_t(const int DKQ, const int DV, const int ncols) {
#if defined(AMPERE_MMA_AVAILABLE)
    return ggml_cuda_fattn_tq_nbatch_fa(DKQ, DV, ncols, type_K, true, ggml_cuda_fattn_mma_get_nbatch_fa<preserve_cand>(DKQ, DV, ncols));
#else
    return ggml_cuda_fattn_mma_get_nbatch_fa<preserve_cand>(DKQ, DV, ncols);
#endif // defined(AMPERE_MMA_AVAILABLE)
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nbatch_K2(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).nbatch_K2;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_K2(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).nbatch_K2;
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nbatch_V2(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).nbatch_V2;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_V2(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).nbatch_V2;
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nbatch_combine(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).nbatch_combine;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_combine(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).nbatch_combine;
}

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nstages_target(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).nstages_target;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages_target(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).nstages_target;
}

template <bool preserve_cand = false>
static __host__ bool ggml_cuda_fattn_mma_get_Q_in_reg(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols, cc).Q_in_reg;
}

template <bool preserve_cand = false>
static constexpr __device__ bool ggml_cuda_fattn_mma_get_Q_in_reg(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols).Q_in_reg;
}

// Swizzling needs a tile stride that is a multiple of 32 half2 columns.
static constexpr __host__ __device__ bool ggml_cuda_fattn_mma_bank_aligned(const int nbatch_2) {
    return nbatch_2 >= 32 && nbatch_2 % 32 == 0;
}

// Swizzling needs ldmatrix, on other hardware the tiles keep the row padding.
template <bool preserve_cand = false>
static __host__ bool ggml_cuda_fattn_mma_get_swizzled(const int DKQ, const int DV, const int ncols1, const int ncols2, const int cc) {
    const fattn_mma_config cfg = ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols1*ncols2, cc);
    return turing_mma_available(cc) && ggml_cuda_fattn_mma_bank_aligned(cfg.nbatch_K2) && ggml_cuda_fattn_mma_bank_aligned(cfg.nbatch_V2);
}

template <bool preserve_cand = false>
static constexpr __device__ bool ggml_cuda_fattn_mma_get_swizzled(const int DKQ, const int DV, const int ncols1, const int ncols2) {
#if defined(TURING_MMA_AVAILABLE)
    const fattn_mma_config cfg = ggml_cuda_fattn_mma_get_config<preserve_cand>(DKQ, DV, ncols1*ncols2);
    return ggml_cuda_fattn_mma_bank_aligned(cfg.nbatch_K2) && ggml_cuda_fattn_mma_bank_aligned(cfg.nbatch_V2);
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols1, ncols2);
    return false;
#endif // defined(TURING_MMA_AVAILABLE)
}

// Row padding is only needed if the tile is not swizzled.
static constexpr __host__ __device__ int ggml_cuda_fattn_mma_get_stride_tile(const int nbatch_2, const bool swizzled) {
    return swizzled ? nbatch_2 : nbatch_2 + 4;
}

static constexpr __device__ int get_cols_per_thread() {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    return 1; // AMD has a single column per thread.
#else
    return 2; // This is specifically KQ columns, Volta only has a single VKQ column.
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

static __host__ int get_cols_per_warp(const int cc) {
    if (turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc)) {
        return 16;
    } else {
        // Volta
        return 32;
    }
}

// ------------------------------------------------------------------------------------------------------------------

template <bool preserve_cand = false>
static __host__ int ggml_cuda_fattn_mma_get_nstages(const int DKQ, const int DV, const int ncols1, const int ncols2, const int cc) {
    return cp_async_available(cc) && ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target<preserve_cand>(DKQ, DV, ncols1*ncols2, cc) : 0;
}

template <bool preserve_cand = false>
static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages(
        const int DKQ, const int DV, const int ncols1, const int ncols2, const bool use_sparse) {
#ifdef CP_ASYNC_AVAILABLE
    const int nstages_target = ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target<preserve_cand>(DKQ, DV, ncols1*ncols2) : 0;
    // sparse gather is not implemented for multi-stage loading
    return use_sparse && nstages_target > 1 ? 1 : nstages_target;
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols1, ncols2, use_sparse);
    return 0;
#endif // CP_ASYNC_AVAILABLE
}

// ------------------------------------------------------------------------------------------------------------------

template<int stride_tile, bool swz, int nwarps, int nbatch_fa, bool use_cp_async, bool oob_check, bool use_sparse>
static __device__ __forceinline__ void flash_attn_ext_f16_load_tile(
        const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int k_VKQ_0, const int i_sup, const int32_t * const __restrict__ indices) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
    // The minimum granularity is 16 bytes.
    constexpr int h2_per_chunk = 16/sizeof(half2);
    const int chunks_per_row = D2 / h2_per_chunk;
    if constexpr (use_cp_async) {
        static_assert(warp_size == 32, "bad warp_size");
        static_assert(!oob_check || use_sparse, "OOB check not compatible with cp_async");
        constexpr int preload = 64;

        const unsigned int tile_KV_32 = ggml_cuda_cvta_generic_to_shared(tile_KV);

        auto load = [&] __device__ (auto n) {
            const int stride_k = warp_size >> n;
            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > nbatch_fa && i >= nbatch_fa) {
                    break;
                }

                int64_t i_KV;
                if constexpr (use_sparse) {
                    // padded slots gather row 0, the -inf mask removes their contribution
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : 0;
                    i_KV = index >= 0 ? index : 0;
                } else if (indices) {
                    // K/V rows given per mask column, negative rows are padding (never read DRAM cell 0)
                    i_KV = indices[i];
                } else {
                    i_KV = k_VKQ_0 + i;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);
                    const unsigned int smem_off = swizzle_bytes<swz, half2>(i, k*h2_per_chunk, stride_tile);
                    if (indices == nullptr || i_KV >= 0) { // without indices the compiler must not see a zero row
                        cp_async_cg_16<preload>(tile_KV_32 + smem_off, KV + i_KV*stride_KV + k*h2_per_chunk);
                    } else {
                        *(uint4 *) ((char *) tile_KV + smem_off) = uint4{};
                    }
                }
            }
        };
        // 1: max 32*16=512 bytes, 256 half
        // 2: max 16*16=256 bytes, 128 half
        // 3: max  8*16=128 bytes,  64 half
        // 4: max  4*16= 64 bytes,  32 half
        // 5: max  2*16= 32 bytes,  16 half
        // 6: max  1*16= 16 bytes,   8 half
        ggml_cuda_unroll<6>{}(load);
    } else {
        const half2 zero[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        auto load = [&] __device__ (const int n) {
            const int stride_k = 32 >> n;
            const int k0_start = stride_k == 32 ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                      chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > nbatch_fa && i >= nbatch_fa) {
                    break;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        src = index >= 0 ? KV + int64_t(index)*stride_KV + k*h2_per_chunk : zero;
                    } else if (!oob_check || i < i_sup) {
                        const int64_t i_KV = indices ? indices[i] : k_VKQ_0 + i;
                        src = indices == nullptr || i_KV >= 0 ? KV + i_KV*stride_KV + k*h2_per_chunk : zero;
                    } else {
                        src = zero;
                    }
                    ggml_cuda_memcpy_1<16>((char *) tile_KV + swizzle_bytes<swz, half2>(i, k*h2_per_chunk, stride_tile), src);
                }
            }
        };
        // 1: max 32*16=512 bytes, 256 half
        // 2: max 16*16=256 bytes, 128 half
        // 3: max  8*16=128 bytes,  64 half
        // 4: max  4*16= 64 bytes,  32 half
        // 5: max  2*16= 32 bytes,  16 half
        // 6: max  1*16= 16 bytes,   8 half
        ggml_cuda_unroll<6>{}(load);
    }
}

// ---------------------------------------------------------------------------
// turbo4 (4-bit PolarQuant) shared-memory tile loader for the MMA decode path.
//
// OUR Lloyd-Max centroids (copied verbatim from turbo-quant.cuh:297). Each .cu
// object needs its own __constant__, so we keep a fattn-local copy here. DO NOT
// substitute buun's table (-0.241556..) — different codebook => corrupt dequant.
// (These match the live TURBO_CENTROIDS_4BIT exactly.)
static __constant__ float TURBO_CENTROIDS_4BIT_FATTN[16] = {
    -0.241529f, -0.182877f, -0.143016f, -0.111036f,
    -0.083292f, -0.058050f, -0.034299f, -0.011349f,
     0.011349f,  0.034299f,  0.058050f,  0.083292f,
     0.111036f,  0.143016f,  0.182877f,  0.241529f
};

// Dequantize a turbo4_0-quantized tile (block_turbo4_0 = ggml_half norm + uint8_t qs[64],
// sizeof()==66, NO rnorm) into the SRAM `tile_KV` in the SAME half2 row-major layout the
// f16 loader produces, so the downstream load_ldmatrix / load_ldmatrix_trans paths are
// byte-identical to f16.
//
// Mirrors the call convention of flash_attn_ext_f16_load_tile:
//   KV_raw      : RAW byte base of the first KV row to load (already advanced past
//                 k_VKQ_0 rows and `col_offset` half2-columns by the caller in BYTES).
//   tile_KV     : SRAM destination (half2), row pitch `stride_tile`.
//   D2          : number of half2 columns to load for this call (== nbatch_K2/V2; for
//                 D=128 turbo this is always 64 == DKQ/2 == one full block per row).
//   stride_bytes: true byte pitch between KV rows (nb11 for K, nb21 for V). NOT /sizeof.
//   col_offset  : starting half2 column within the row (== k0_start; 0 for full-row D=128).
//   i_sup       : OOB row supremum for the masked (oob_check) tail.
//
// Layout proof: half2 column `c` of a row holds elements (2c, 2c+1). In block_turbo4_0
// element j lives in qs[j/2] nibble (j&1). So elements (2c,2c+1) are both in qs[c]:
// low nibble = elem 2c, high nibble = elem 2c+1. Hence one byte qs[col_offset+c] yields
// the half2 for tile column c. sizeof(block_turbo4_0)-driven pointer math; never assume
// 66/68 or a qs offset constant.
// Writes one half2 element (row, c) into a turbo tile at the same swizzled byte offset the
// f16 loader and every ldmatrix read use (ggml_cuda_mma::swizzle_bytes), so turbo K/V tiles
// stay readable once swz makes stride_tile bank-aligned. Linear layout when swz is false.
template<int stride_tile, bool swz>
static __device__ __forceinline__ void turbo_store_h2(half2 * const __restrict__ tile_KV, const int row, const int c, const half2 v) {
    if constexpr (swz) {
        *(half2 *) ((char *) tile_KV + swizzle_bytes<swz, half2>(row, c, stride_tile)) = v;
    } else {
        tile_KV[row*stride_tile + c] = v;
    }
}

// fork: four-cell resident pages hold token-major nibbles and the codec's original half scales.
template <bool is_v>
static __device__ __forceinline__ half2 fattn_sj_resident_pair(
        const fattn_sj_kvarn_ctx & kv, const int record, const int token, const int pair) {
    const auto & m = *kv.resident_map;
    const int page = record*(m.group/4) + token/4;
    const int slot = m.table[page];
    const char * row = (slot >= 0)
            ? m.card + (size_t(slot)*m.heads + kv.resident_head)*GGML_QSA_PAGE_HEAD_BYTES
            : (slot <= -3 && m.stage != nullptr)
                ? m.stage + (size_t(-3 - slot)*m.heads + kv.resident_head)*GGML_QSA_PAGE_HEAD_BYTES
                : nullptr;
    const char * meta = m.meta + (size_t(record)*m.heads + kv.resident_head)*GGML_QSA_META_HEAD_BYTES;
    const int t = token%4, d = 2*pair;
    if (!row) {
        // Host-master fallback (slot == -1): decode exact nibbles + token scales from pinned master (never silent zeros)
        if (!m.host || record < 0 || uint32_t(record) >= m.records || token < 0 || token >= 128) {
            return make_half2(0.0f, 0.0f);
        }
        const char * hsrc = m.host + size_t(record)*m.stride + size_t(kv.resident_head)*(m.stride/m.heads);
        const uint32_t * payload = reinterpret_cast<const uint32_t *>(hsrc + (is_v ? 16384 : 0));
        const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d,     is_v, 256, 128, 4);
        const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, is_v, 256, 128, 4);
        const half2 code = __floats2half2_rn((payload[b0/32] >> (b0%32)) & 15, (payload[b1/32] >> (b1%32)) & 15);
        if constexpr (is_v) {
            const half2 scale = __half2half2(reinterpret_cast<const half *>(hsrc + 34560)[token]);
            const half2 zero  = __half2half2(reinterpret_cast<const half *>(hsrc + 34816)[token]);
            const half2 ch = __halves2half2(
                reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d,     256, 128, 4)],
                reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)]);
            return __hmul2(__hfma2(code, scale, zero), ch);
        } else {
            const int kd = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
            const half2 scale = reinterpret_cast<const half2 *>(meta)[kd/2];
            const half2 zero  = reinterpret_cast<const half2 *>(meta + 512)[kd/2];
            const half2 tok   = __half2half2(reinterpret_cast<const half *>(hsrc + 33792)[token]);
            return __hmul2(__hfma2(code, scale, zero), tok);
        }
    }
    const uint8_t packed = reinterpret_cast<const uint8_t *>(row)[(is_v ? 512 : 0) + t*128 + pair];
    const half2 code = __floats2half2_rn(packed & 15, packed >> 4);
    if constexpr (is_v) {
        const half2 scale = __half2half2(reinterpret_cast<const half *>(row + 1032)[t]);
        const half2 zero = __half2half2(reinterpret_cast<const half *>(row + 1040)[t]);
        const half2 ch = __halves2half2(
            reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d, 256, 128, 4)],
            reinterpret_cast<const half *>(meta + 1024)[ggml_sj_kvarn::v_ch_idx(d + 1, 256, 128, 4)]);
        return __hmul2(__hfma2(code, scale, zero), ch);
    } else {
        const int kd = ggml_sj_kvarn::k_ch_idx(d, 256, 128, 4);
        const half2 scale = reinterpret_cast<const half2 *>(meta)[kd/2];
        const half2 zero = reinterpret_cast<const half2 *>(meta + 512)[kd/2];
        const half2 tok = __half2half2(reinterpret_cast<const half *>(row + 1024)[t]);
        return __hmul2(__hfma2(code, scale, zero), tok);
    }
}

// Same map as turbo_store_h2 for the loaders that decode four half2 at a time. c must be a
// multiple of 4, so the 16 bytes sit in one chunk and the swizzle XOR only moves the chunk.
template<int stride_tile, bool swz>
static __device__ __forceinline__ void turbo_store_u4(half2 * const __restrict__ tile_KV, const int row, const int c, const uint4 v) {
    if constexpr (swz) {
        *(uint4 *) ((char *) tile_KV + swizzle_bytes<swz, half2>(row, c, stride_tile)) = v;
    } else {
        *(uint4 *) (tile_KV + row*stride_tile + c) = v;
    }
}

// ---------------------------------------------------------------------------
// SJ-KVaRN sealed-record tile loaders (record layout: ggml_sj_kvarn::code_bit, context: fattn_sj_kvarn_ctx).
//
// A 4-bit payload word holds one tensor-core A fragment of a lane: nibbles (l, l+4) are the half2 pair of
// fragment register l. Masking bits 0-3 and 16-19 of a word therefore yields pair 0, bits 4-7 and 20-23 pair 1,
// and the same masks on word>>8 give pairs 2 and 3. Each masked word is turned into a half2 with the fp16 magic
// number 1024 (0x6400): 0x6400|v is 1024+v exactly, and for the shifted nibble (1024+16v)/16-64 = v exactly, so
// no rounding happens before the affine step.
static __device__ __forceinline__ half2 fattn_sj_kvarn_u32_as_half2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

static __device__ __forceinline__ void fattn_sj_kvarn_decode_word(const uint32_t x, half2 * const __restrict__ q /* [4] */) {
    const half2 m1024 = make_half2(1024.0f, 1024.0f);
    const half2 c16   = make_half2(0.0625f, 0.0625f);
    const half2 m64   = make_half2(-64.0f, -64.0f);
    const uint32_t y = x >> 8;
    q[0] = __hsub2(fattn_sj_kvarn_u32_as_half2((x & 0x000F000FU) | 0x64006400U), m1024);
    q[1] = __hfma2(fattn_sj_kvarn_u32_as_half2((x & 0x00F000F0U) | 0x64006400U), c16, m64);
    q[2] = __hsub2(fattn_sj_kvarn_u32_as_half2((y & 0x000F000FU) | 0x64006400U), m1024);
    q[3] = __hfma2(fattn_sj_kvarn_u32_as_half2((y & 0x00F000F0U) | 0x64006400U), c16, m64);
}

// Trellis-coded word (body type GGML_TYPE_I16): nibble n of word w reconstructs as cb[window], window = the L bits
// ending at nibble n of the lane's stream (w on top of the previous strip's word wp, zero for the first strip).
template <bool is_V>
static __device__ __forceinline__ void fattn_sj_kvarn_decode_word_trellis(const uint32_t w, const uint32_t wp, half2 * const __restrict__ q /* [4] */) {
    constexpr int L = FATTN_SJKVARN_TR_L;
    const uint16_t * cb = is_V ? fattn_sj_kvarn_cb_v : fattn_sj_kvarn_cb_k;
    half v[8];
#pragma unroll
    for (int nib = 0; nib < 8; ++nib) {
        constexpr int base = 32 + 4 - L;
        const int sh = base + 4*nib;
        const uint32_t idx = (sh < 32 ? __funnelshift_r(wp, w, sh) : (w >> (sh - 32))) & (FATTN_SJKVARN_TR_NWIN - 1);
        v[nib] = __ushort_as_half(cb[idx]);
    }
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        q[l] = __halves2half2(v[l], v[l + 4]);
    }
}

// Decode tokens [t0, t0+nbatch_fa) of one record into a [nbatch_fa][D2] half2 tile (row = token, col = channel pair),
// the same layout the f16 loader produces, from the fragment-ordered record (ggml_sj_kvarn::code_bit: one 32-bit word per
// (16-token strip, 16-channel tile, lane) holding a tensor-core A fragment). K: (q*Kscale[d] + Kzero[d]) * Ktok[t];
// V: (q*Vscale[t] + Vzero[t]) * Vch[d]. Each warp owns channel tiles c = warp, warp + nwarps, ... and walks the strips
// of the tile, so the per-channel metadata of a tile is loaded once per warp. This is the fallback (shared-memory
// tile) path; the decode kernel in fattn-sjkvarn-direct.cuh consumes the same words straight into registers.
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool is_V>
static __device__ __forceinline__ void flash_attn_ext_sj_kvarn_load_tile(
        const char * const __restrict__ rec, const int t0, const fattn_sj_kvarn_ctx & kv,
        half2 * const __restrict__ tile_KV, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int D         = 2*D2;
    constexpr int ntiles_c  = D/16;
    constexpr int nstrips   = nbatch_fa/16;
    constexpr int nwarps    = nthreads/warp_size;
    static_assert(nbatch_fa % 16 == 0 && D % 16 == 0, "SJ-KVaRN fragment tiles are 16 tokens x 16 channels");

    const int lane = threadIdx.x;
    const int wg   = threadIdx.y;
    if (kv.resident_map && kv.resident_map->ctl[3]) {
        const int record = (rec - kv.body)/kv.rec_stride;
        for (int i = wg*warp_size + lane; i < nbatch_fa*D2; i += nthreads) {
            const int row = i/D2, pair = i%D2;
            const half2 value = oob_check && row >= i_sup ? make_half2(0.0f, 0.0f) :
                fattn_sj_resident_pair<is_V>(kv, record, t0 + row, pair);
            turbo_store_h2<stride_tile, swz>(tile_KV, row, pair, value);
        }
        return;
    }

    if (kv.body_type == GGML_TYPE_TURBO4_0) {
        constexpr int blocks_per_row = D/QK_TURBO4;
        const block_turbo4_0 * payload = (const block_turbo4_0 *) rec + (is_V ? kv.G*blocks_per_row : 0);
        for (int i = wg*warp_size + lane; i < nbatch_fa*D2; i += nthreads) {
            const int row = i/D2, pair = i%D2;
            const block_turbo4_0 * block = payload + (t0+row)*blocks_per_row + (2*pair)/QK_TURBO4;
            const int col = (2*pair)%QK_TURBO4;
            const float norm = __half2float(block->norm);
            const half2 value = oob_check && row >= i_sup ? make_half2(0.0f, 0.0f) :
                __floats2half2_rn(turbo4_dequant_element(block, col, norm), turbo4_dequant_element(block, col+1, norm));
            turbo_store_h2<stride_tile, swz>(tile_KV, row, pair, value);
        }
        return;
    }
    const int s0   = t0/16; // first strip of the record covered by this tile
    const uint32_t * payload = (const uint32_t *) (rec + (is_V ? kv.v_payload : 0));

    for (int c = wg; c < ntiles_c; c += nwarps) {
        if constexpr (!is_V) {
            // Kscale/Kzero: class lane%4, 4 halves per channel tile = the 2 half2 columns of this lane
            half2 ks[2], kz[2];
            const int moff = 2*((lane & 3)*(D/4) + c*4);
            const uint2 us = __ldg((const uint2 *) (rec + kv.k_scale + moff));
            const uint2 uz = __ldg((const uint2 *) (rec + kv.k_zero  + moff));
            memcpy(ks, &us, 8);
            memcpy(kz, &uz, 8);
#pragma unroll
            for (int s = 0; s < nstrips; ++s) {
                const uint32_t w = __ldg(payload + ((s0 + s)*ntiles_c + c)*32 + lane);
                half2 q[4];
                if (kv.body_type == GGML_TYPE_I16) {
                    const uint32_t wp = s0 + s > 0 ? __ldg(payload + ((s0 + s - 1)*ntiles_c + c)*32 + lane) : 0u;
                    fattn_sj_kvarn_decode_word_trellis<false>(w, wp, q);
                } else {
                    fattn_sj_kvarn_decode_word(w, q);
                }
                const int tt0 = s*16 + (lane >> 2);
                const half2 tok0 = __half2half2(__ldg((const half *) (rec + kv.k_tok) + t0 + tt0));
                const half2 tok1 = __half2half2(__ldg((const half *) (rec + kv.k_tok) + t0 + tt0 + 8));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = tt0 + (l & 1)*8;
                    const int col = c*8 + (l >> 1)*4 + (lane & 3);
                    half2 v = __hmul2(__hfma2(q[l], ks[l >> 1], kz[l >> 1]), (l & 1) ? tok1 : tok0);
                    if (oob_check && row >= i_sup) {
                        v = make_half2(0.0f, 0.0f);
                    }
                    turbo_store_h2<stride_tile, swz>(tile_KV, row, col, v);
                }
            }
        } else {
            // Vch: class lane/4, 2 halves per channel tile = channels 16c + lane/4 and +8
            half2 vch;
            {
                const uint32_t u = __ldg((const uint32_t *) (rec + kv.v_ch + 2*((lane >> 2)*(D/8) + c*2)));
                memcpy(&vch, &u, 4);
            }
            const half2 vch0 = __low2half2(vch), vch1 = __high2half2(vch);
            const int d0 = c*16 + (lane >> 2);   // channel of pairs l = 0, 2; l = 1, 3 use d0 + 8
#pragma unroll
            for (int s = 0; s < nstrips; ++s) {
                const uint32_t w = __ldg(payload + ((s0 + s)*ntiles_c + c)*32 + lane);
                half2 q[4];
                if (kv.body_type == GGML_TYPE_I16) {
                    const uint32_t wp = s0 + s > 0 ? __ldg(payload + ((s0 + s - 1)*ntiles_c + c)*32 + lane) : 0u;
                    fattn_sj_kvarn_decode_word_trellis<true>(w, wp, q);
                } else {
                    fattn_sj_kvarn_decode_word(w, q);
                }
                // token pairs p = lane%4 (l < 2) and lane%4 + 4 (l >= 2): tokens 2p, 2p+1 of the strip
                const int tp0 = s*16 + 2*(lane & 3);
                half2 vs[2], vz[2];
                {
                    const uint32_t a0 = __ldg((const uint32_t *) (rec + kv.v_scale + 2*(t0 + tp0)));
                    const uint32_t a1 = __ldg((const uint32_t *) (rec + kv.v_scale + 2*(t0 + tp0 + 8)));
                    const uint32_t b0 = __ldg((const uint32_t *) (rec + kv.v_zero  + 2*(t0 + tp0)));
                    const uint32_t b1 = __ldg((const uint32_t *) (rec + kv.v_zero  + 2*(t0 + tp0 + 8)));
                    memcpy(vs + 0, &a0, 4); memcpy(vs + 1, &a1, 4);
                    memcpy(vz + 0, &b0, 4); memcpy(vz + 1, &b1, 4);
                }
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const half2 v   = __hmul2(__hfma2(q[l], vs[l >> 1], vz[l >> 1]), (l & 1) ? vch1 : vch0);
                    const int   d   = d0 + (l & 1)*8;
                    const int   row = tp0 + (l >> 1)*8;
                    const half  v0  = (oob_check && row     >= i_sup) ? __float2half(0.0f) : __low2half(v);
                    const half  v1  = (oob_check && row + 1 >= i_sup) ? __float2half(0.0f) : __high2half(v);
                    half * h0;
                    half * h1;
                    if constexpr (swz) {
                        h0 = (half *) ((char *) tile_KV + swizzle_bytes<swz, half2>(row, d/2, stride_tile)) + (d & 1);
                        h1 = (half *) ((char *) tile_KV + swizzle_bytes<swz, half2>(row + 1, d/2, stride_tile)) + (d & 1);
                    } else {
                        h0 = (half *) (tile_KV + row*stride_tile + d/2) + (d & 1);
                        h1 = (half *) (tile_KV + (row + 1)*stride_tile + d/2) + (d & 1);
                    }
                    *h0 = v0;
                    *h1 = v1;
                }
            }
        }
    }
}


template<int stride_tile, bool swz, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo4_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int D2, const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int row = tid; row < nbatch_fa; row += nthreads) {
        if (oob_check && row >= i_sup) {
            for (int c = 0; c < D2; ++c) {
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, make_half2(0.0f, 0.0f));
            }
            continue;
        }
        const char * row_ptr = KV_raw + (int64_t)row * stride_bytes;
        // For D=128 there is exactly one block per row and col_offset==0.
        // norm is constant within a block; precompute the 16 possible
        // centroid*norm values once instead of recomputing per element.
        int c = 0;
        while (c < D2) {
            const int col         = col_offset + c;                // absolute half2 column
            const int blk_idx     = col / (QK_TURBO4 / 2);         // 64 half2 cols per turbo4 block
            const int blk_col_end = (blk_idx + 1) * (QK_TURBO4 / 2) - col_offset;
            const int c_end       = min(D2, blk_col_end);

            const block_turbo4_0 * blk = (const block_turbo4_0 *)(row_ptr) + blk_idx;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const float norm = __half2float(__ldcs((const half *)&blk->norm));
#else
            const float norm = __half2float(blk->norm);
#endif

            half scaled[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                scaled[i] = __float2half(TURBO_CENTROIDS_4BIT_FATTN[i] * norm);
            }

            for (; c < c_end; ++c) {
                const int in_blk = (col_offset + c) % (QK_TURBO4 / 2);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint8_t byte = __ldcs(&blk->qs[in_blk]);
#else
                const uint8_t byte = blk->qs[in_blk];
#endif
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, __halves2half2(scaled[byte & 0xF], scaled[byte >> 4]));
            }
        }
    }
}

// tq6 (6-bit PolarQuant) tile loader for the MMA decode path. Same row / half2-col
// layout as the turbo4 loader, block_tq6_0 = norm + qs[64] (low nibbles) + qh[32] (high
// 2 bits, 4 codes per byte).
//
// Layout proof: half2 column c of a row holds elements (2c, 2c+1). Element j has its low
// nibble in qs[j/2] nibble (j&1) and its high 2 bits in qh[j/4] at shift (j%4)*2. For
// j = 2c and j+1 both nibbles are in qs[c] and both 2-bit fields are in qh[c/2], at
// shifts (c%2)*4 and (c%2)*4+2. So one qs byte plus one qh byte yield the half2 for
// tile column c.
//
// Unlike turbo4 this does NOT materialise a scaled[] centroid array in registers: 64
// entries per block would blow the MMA kernel register budget (and spill).
//
// A 6-bit code is divergent across lanes: a divergent __constant__ read is replayed once
// per distinct address by the constant unit (~27 replays for random 6-bit indices) and a
// divergent shared-memory table costs bank conflicts. The TQ6 centroids are exactly
// antisymmetric (c[63-i] == -c[i]), so the warp only needs the 32 positive magnitudes:
// lane L keeps c[32+L] in one register and a lookup is a single __shfl_sync, which routes
// an arbitrary per-lane source lane in one instruction. For idx < 32 the source lane is
// mirrored (31-idx) and the sign bit is flipped.
static __device__ __forceinline__ float flash_attn_ext_tq6_centroid(const float mag, const int idx) {
    const int neg = ((idx >> 5) & 1) - 1; // 0 for idx >= 32, -1 (all ones) for idx < 32
    const float v = __shfl_sync(0xFFFFFFFF, mag, (idx ^ neg) & 31, 32);
    return __uint_as_float(__float_as_uint(v) ^ ((uint32_t) neg & 0x80000000u));
}

// One lane decodes sixteen consecutive values (eight half2) per iteration and writes two
// aligned uint4, like the q8_0 and turbo3 flat loaders: every thread of the block works,
// and the packed reads of a row stay inside one cache line. Sixteen values need only six
// 16-bit loads (eight qs bytes, four qh bytes) plus the block norm.
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads>
static __device__ __forceinline__ void flash_attn_ext_tq6_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid  = threadIdx.y * warp_size + threadIdx.x;
    const int lane = threadIdx.x % warp_size;
    constexpr int half2_per_chunk = 8;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 8");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;
    // every lane must reach the shuffles, so no lane may leave the loop early
    static_assert(nchunks % nthreads == 0, "nchunks must be a multiple of nthreads");

    const float mag = TQ6_CENTROIDS[32 + lane]; // this lane's positive magnitude

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        const bool oob = oob_check && row >= i_sup;

        float norm = 0.0f;
        uint32_t qs0 = 0, qs1 = 0, qh = 0;
        if (!oob) {
            const char * row_ptr = KV_raw + (int64_t) row * stride_bytes;
            const int j0 = 2*(col_offset + col); // first of sixteen values, multiple of 16
            const block_tq6_0 * blk = (const block_tq6_0 *) row_ptr + j0 / QK_TQ6;
            const int in_blk = j0 % QK_TQ6;
            // qs offset in_blk/2 is a multiple of 8 and qh offset in_blk/4 a multiple of 4 -> 16-bit aligned
            const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk/2);
            const uint16_t * qhp = (const uint16_t *) (blk->qh + in_blk/4);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if constexpr (stream_loads) { // global source: streaming loads
                norm = __half2float(__ldcs((const half *) &blk->norm));
                qs0  = __byte_perm((uint32_t) __ldcs(qsp + 0), (uint32_t) __ldcs(qsp + 1), 0x5410); // low nibbles, values 0..7
                qs1  = __byte_perm((uint32_t) __ldcs(qsp + 2), (uint32_t) __ldcs(qsp + 3), 0x5410); // low nibbles, values 8..15
                qh   = __byte_perm((uint32_t) __ldcs(qhp + 0), (uint32_t) __ldcs(qhp + 1), 0x5410); // high 2 bits, 2 per value
            } else
#endif
            { // shared-memory source (staged tile)
                norm = __half2float(blk->norm);
                qs0  = __byte_perm((uint32_t) qsp[0], (uint32_t) qsp[1], 0x5410);
                qs1  = __byte_perm((uint32_t) qsp[2], (uint32_t) qsp[3], 0x5410);
                qh   = __byte_perm((uint32_t) qhp[0], (uint32_t) qhp[1], 0x5410);
            }
        }

        uint4 decoded[2];
        half2 * values = reinterpret_cast<half2 *>(decoded);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qsw = k < 4 ? qs0 : qs1; // byte k&3 of this word holds the pair
            const int idx0 = ((qsw >> (8*(k & 3)    )) & 0xF) | (((qh >> (4*k    )) & 0x3) << 4);
            const int idx1 = ((qsw >> (8*(k & 3) + 4)) & 0xF) | (((qh >> (4*k + 2)) & 0x3) << 4);
            values[k] = __floats2half2_rn(flash_attn_ext_tq6_centroid(mag, idx0) * norm,
                                          flash_attn_ext_tq6_centroid(mag, idx1) * norm);
        }
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col,     oob ? uint4{} : decoded[0]);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col + 4, oob ? uint4{} : decoded[1]);
    }
}

// FA66 tq6 loader (matched tq6_0/tq6_0 turbo path). Bit-identical to flash_attn_ext_tq6_load_tile.
//
// Work split: one lane decodes eight consecutive values (four half2, one uint4) per chunk, so the sixteen lanes of a
// half-warp cover exactly one 128-value block of one row and share its norm. That makes a pre-scaled fp16 table
// possible: lane l of the half-warp holds half2(rn(c[32+l]*norm), rn(c[48+l]*norm)) (the 32 positive magnitudes;
// c[63-i] == -c[i]) and a lookup is one width-16 __shfl_sync plus a byte select. rn(-x) == -rn(x) and the products
// are the same fp32 c*norm products the shuffle loader rounded, so the tile is bit-identical.
//
// Latency: all packed words of the tile are loaded up front (fully unrolled, compile-time trip count) before any
// decode, so one tile costs about one memory latency instead of one per loop iteration.
//
// Code layout: value v of a chunk (v = 0..7) has its low nibble in qs byte v/2 nibble v&1 and its 2 high bits at
// bits 2v..2v+1 of the chunk's 16-bit qh word. Index i (6 bits): i >= 32 -> +c[i] = +T[i-32], i < 32 -> -T[31-i].
// m = (i ^ (i >= 32 ? 0 : 31)) & 31 is the magnitude index, the shuffle source lane is m & 15 (width 16 uses only
// bits 0..3 of the source lane) and bit 4 of m picks the half of the half2.
static __device__ __forceinline__ uint32_t fa66_tq6_quad(const uint32_t q_spread, const uint32_t h8) {
    // q_spread: bytes [b0,b0,b1,b1] of the two qs bytes of this quad; h8: the qh byte of this quad (2 bits per value)
    const uint32_t lo = (q_spread & 0x000F000Fu) | ((q_spread >> 4) & 0x0F000F00u);              // low nibbles
    const uint32_t hi = (((h8 & 0x33u) * 0x00010010u) | ((h8 & 0xCCu) * 0x00400400u)) & 0x30303030u; // bits 4-5
    return lo | hi;                                                                                  // 4 x idx
}

static __device__ __forceinline__ uint2 fa66_tq6_lookup4(const uint32_t I, const half2 T2) {
    const uint32_t NP  = (~I >> 5) & 0x01010101u;      // 1 where the value is negative (i < 32)
    const uint32_t M   = (I ^ (NP * 0x1Fu)) & 0x1F1F1F1Fu; // magnitude index per byte
    const uint32_t S80 = NP << 7;                       // 0x80 in the bytes of negative values
    const uint32_t Hs  = (M >> 3) & 0x02020202u;        // 2 where m >= 16 (high half of the table entry)
    const uint32_t sel01 = (Hs & 0xFFFFu) * 0x11u + 0x5410u;
    const uint32_t sel23 = (Hs >> 16)     * 0x11u + 0x5410u;
    uint32_t T;
    memcpy(&T, &T2, sizeof(T)); // half2 bits
    const uint32_t t0 = __shfl_sync(0xFFFFFFFF, T, (int) (M      ), 16);
    const uint32_t t1 = __shfl_sync(0xFFFFFFFF, T, (int) (M >>  8), 16);
    const uint32_t t2 = __shfl_sync(0xFFFFFFFF, T, (int) (M >> 16), 16);
    const uint32_t t3 = __shfl_sync(0xFFFFFFFF, T, (int) (M >> 24), 16);
    uint2 r;
    r.x = __byte_perm(t0, t1, sel01) ^ __byte_perm(S80, 0u, 0x1404); // sign of value 0 -> bit 15, value 1 -> bit 31
    r.y = __byte_perm(t2, t3, sel23) ^ __byte_perm(S80, 0u, 0x3424);
    return r;
}

// Load group size (chunks loaded before any is decoded). 0 = auto: 4 on the 64-column tiles, whose accumulators leave
// the least register room (group 8 spilled 440 B there and ran 26% slower at 102.4K), else 8. On the 32-column tiles
// group 8 spills 40..128 B and is still faster than group 4 (444 vs 476 us at width 3, 102.4K).
#ifndef GGML_CUDA_FA66_GROUP
#define GGML_CUDA_FA66_GROUP 0
#endif
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads, int ncols = 0>
static __device__ __forceinline__ void flash_attn_ext_tq6_load_tile_fa66(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == 32, "FA66 tq6 loader assumes 32-lane warps");
    const int tid  = threadIdx.y * warp_size + threadIdx.x;
    const int l16  = threadIdx.x & 15;
    constexpr int half2_per_chunk = 4;                   // eight values
    static_assert(D2 % (QK_TQ6/2) == 0, "D2 must be whole tq6 blocks");
    constexpr int chunks_per_row = D2 / half2_per_chunk; // 16 per block
    constexpr int nchunks = nbatch_fa * chunks_per_row;
    static_assert(nthreads % warp_size == 0 && nchunks % nthreads == 0, "every lane must reach the shuffles");
    constexpr int niter = nchunks / nthreads;

    const float mag_lo = TQ6_CENTROIDS[32 + l16];
    const float mag_hi = TQ6_CENTROIDS[48 + l16];

    // Loads are issued in groups of `group` chunks (all loads of a group before any decode of it): one memory latency
    // per group, and a bounded register footprint at the narrow widths where niter is largest.
    constexpr int group_max = GGML_CUDA_FA66_GROUP > 0 ? GGML_CUDA_FA66_GROUP : (ncols >= 64 ? 4 : 8);
    constexpr int group = niter < group_max ? niter : group_max;
    static_assert(niter % group == 0, "niter must be a multiple of the load group");

#pragma unroll 1
    for (int it0 = 0; it0 < niter; it0 += group) {
    uint32_t qsw[group];
    uint32_t hnw[group]; // qh word (bits 0..15) | norm bits (16..31)
#pragma unroll
    for (int ig = 0; ig < group; ++ig) {
        const int linear = tid + (it0 + ig)*nthreads;
        const int row = linear / chunks_per_row;
        const int col = (linear - row*chunks_per_row) * half2_per_chunk;
        qsw[ig] = 0; hnw[ig] = 0;
        if (!(oob_check && row >= i_sup)) {
            const int j0 = 2*(col_offset + col);            // first of eight values, multiple of 8
            const block_tq6_0 * blk = (const block_tq6_0 *) (KV_raw + (int64_t) row * stride_bytes) + j0 / QK_TQ6;
            const int in_blk = j0 % QK_TQ6;
            const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk/2); // 2-byte aligned
            const uint16_t * qhp = (const uint16_t *) (blk->qh + in_blk/4);
            const uint16_t * nrp = (const uint16_t *) &blk->norm;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if constexpr (stream_loads) {
                qsw[ig] = __byte_perm((uint32_t) __ldcs(qsp), (uint32_t) __ldcs(qsp + 1), 0x5410);
                hnw[ig] = __byte_perm((uint32_t) __ldcs(qhp), (uint32_t) __ldcs(nrp),     0x5410);
            } else
#endif
            {
                qsw[ig] = __byte_perm((uint32_t) qsp[0], (uint32_t) qsp[1], 0x5410);
                hnw[ig] = __byte_perm((uint32_t) qhp[0], (uint32_t) nrp[0], 0x5410);
            }
        }
    }

#pragma unroll
    for (int ig = 0; ig < group; ++ig) {
        const int linear = tid + (it0 + ig)*nthreads;
        const int row = linear / chunks_per_row;
        const int col = (linear - row*chunks_per_row) * half2_per_chunk;
        const float norm = __half2float(__ushort_as_half((unsigned short) (hnw[ig] >> 16)));
        const half2 T2 = __floats2half2_rn(mag_lo * norm, mag_hi * norm);
        const uint32_t q = qsw[ig];
        const uint2 a = fa66_tq6_lookup4(fa66_tq6_quad(__byte_perm(q, 0u, 0x1100), hnw[ig]        & 0xFFu), T2);
        const uint2 b = fa66_tq6_lookup4(fa66_tq6_quad(__byte_perm(q, 0u, 0x3322), (hnw[ig] >> 8) & 0xFFu), T2);
        uint4 decoded = make_uint4(a.x, a.y, b.x, b.y);
        if (oob_check && row >= i_sup) {
            decoded = uint4{};
        }
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
    }
}

// Turbo-path tq6 tile loader (K and V of every tq6_0 pair on the compressed MMA path). 1 = the FA66 loader (default),
// 0 = the previous shuffle loader. Both write identical tiles.
#ifndef GGML_CUDA_FA66_TQ6_LOADER
#define GGML_CUDA_FA66_TQ6_LOADER 1
#endif
#if GGML_CUDA_FA66_TQ6_LOADER
#define FA66_TQ6_LOADER flash_attn_ext_tq6_load_tile_fa66
#define FA66_NCOLS_ARG , ncols1*ncols2
#else
#define FA66_TQ6_LOADER flash_attn_ext_tq6_load_tile
#define FA66_NCOLS_ARG
#endif

static __constant__ float TURBO_CENTROIDS_3BIT_FATTN[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
     0.021663f,  0.066822f,  0.118786f,  0.190207f
};

// bit-cast helpers for the conversion-free loaders (P5 L1)
static __device__ __forceinline__ half2 ggml_cuda_u32_as_half2(const uint32_t x) {
    half2 r; memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ uint32_t ggml_cuda_half2_as_u32(const half2 x) {
    uint32_t r; memcpy(&r, &x, sizeof(r)); return r;
}
static __device__ __forceinline__ half2 __ushort_as_half2_pair(const uint16_t bits) {
    return ggml_cuda_u32_as_half2(((uint32_t) bits << 16) | bits);
}

// Q8_0 tile loader for the fused mixed-KV MMA path (P5 L1, conversion-free).
// Each lane decodes eight consecutive values (four half2) per iteration and writes one
// aligned uint4. int8 -> half is done without I2F: the byte is XORed with 0x80 (u = q+128,
// 0..255) and placed in the low byte of an fp16 word whose high byte is 0x64, which is
// exactly 1024+u in fp16 (ulp is 1 on [1024,2048)); subtracting 1152 (0x6480) is exact and
// gives q. The final d*q multiply is the same __hmul2 as the old loader, so the result is
// bit-identical to d2 * make_half2(q0, q1).
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_q8_0_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 4");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    const half2 bias = __ushort_as_half2_pair(0x6480); // (1152, 1152)

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        if (oob_check && row >= i_sup) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, uint4{});
            continue;
        }

        const int i0 = 2 * (col_offset + col); // first of eight values, 8-aligned so inside one block
        const block_q8_0 * blocks = (const block_q8_0 *) (KV_raw + (int64_t) row * stride_bytes);
        const block_q8_0 & block = blocks[i0 / QK8_0];
        const int iq = i0 % QK8_0;
        const half2 d2 = __half2half2(block.d);
        // block.qs + iq is 2-byte aligned (sizeof(block_q8_0) == 34, iq even)
        const uint16_t * qp = (const uint16_t *) (block.qs + iq);
        const uint32_t w0 = __byte_perm((uint32_t) qp[0], (uint32_t) qp[1], 0x5410) ^ 0x80808080u; // q0..q3 + 128
        const uint32_t w1 = __byte_perm((uint32_t) qp[2], (uint32_t) qp[3], 0x5410) ^ 0x80808080u; // q4..q7 + 128
        uint4 decoded;
        half2 * values = reinterpret_cast<half2 *>(&decoded);
        values[0] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x5140)), bias);
        values[1] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x7362)), bias);
        values[2] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x5140)), bias);
        values[3] = d2 * __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x7362)), bias);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
}

// Q5_1 V tile loader (SLOWKV q8_0 K / q5_1 V pair), same shape as the q8_0 loader: each lane decodes eight
// consecutive values (four half2) of one block_q5_1 (d, m, qh[4], qs[16]) and writes one aligned uint4. Value j of a
// block is q = (qs[j % 16] >> (4*(j / 16)) & 0xF) | ((qh >> j) & 1) << 4 and x = d*q + m. The eight values of a chunk
// share one nibble half of eight consecutive qs bytes and eight consecutive qh bits. q (0..31) becomes an exact fp16
// through the 0x64 high byte (1024 + q, minus 1024), and x is one __hfma2 (a single rounding of d*q + m).
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_q5_1_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 4");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    const half2 bias = __ushort_as_half2_pair(0x6400); // (1024, 1024)

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        if (oob_check && row >= i_sup) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, uint4{});
            continue;
        }

        const int i0 = 2 * (col_offset + col); // first of eight values, 8-aligned so inside one block
        const block_q5_1 * blocks = (const block_q5_1 *) (KV_raw + (int64_t) row * stride_bytes);
        const block_q5_1 & block = blocks[i0 / QK5_1];
        const int iq = i0 % QK5_1;                                  // 0, 8, 16 or 24
        const half2 dm = block.dm;
        const half2 d2 = __low2half2(dm);
        const half2 m2 = __high2half2(dm);
        // 16-bit loads: block_q5_1 is 24 bytes with 2-byte alignment
        const uint16_t * qhp = (const uint16_t *) block.qh;
        const uint16_t * qsp = (const uint16_t *) (block.qs + (iq & 15));
        const uint32_t qh    = __byte_perm((uint32_t) qhp[0], (uint32_t) qhp[1], 0x5410);
        const int      shift = (iq & 16) >> 2;                      // 0: low nibbles, 4: high nibbles
        const uint32_t n0    = (__byte_perm((uint32_t) qsp[0], (uint32_t) qsp[1], 0x5410) >> shift) & 0x0F0F0F0Fu;
        const uint32_t n1    = (__byte_perm((uint32_t) qsp[2], (uint32_t) qsp[3], 0x5410) >> shift) & 0x0F0F0F0Fu;
        const uint32_t hb    = qh >> iq;                            // bit k = fifth bit of value iq + k
        // bit k of hb -> bit 4 of byte k (k = 0..3 for w0, 4..7 for w1)
        const uint32_t h0    = ((hb & 0x01u) << 4) | ((hb & 0x02u) << 11) | ((hb & 0x04u) << 18) | ((hb & 0x08u) << 25);
        const uint32_t h1    = ((hb & 0x10u)     ) | ((hb & 0x20u) <<  7) | ((hb & 0x40u) << 14) | ((hb & 0x80u) << 21);
        const uint32_t w0    = n0 | h0;                             // q0..q3, 0..31
        const uint32_t w1    = n1 | h1;                             // q4..q7
        uint4 decoded;
        half2 * values = reinterpret_cast<half2 *>(&decoded);
        values[0] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x5140)), bias), m2);
        values[1] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w0, 0x64646464u, 0x7362)), bias), m2);
        values[2] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x5140)), bias), m2);
        values[3] = __hfma2(d2, __hsub2(ggml_cuda_u32_as_half2(__byte_perm(w1, 0x64646464u, 0x7362)), bias), m2);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
}

template<int stride_tile, bool swz, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo3_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int D2, const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int row = tid; row < nbatch_fa; row += nthreads) {
        if (oob_check && row >= i_sup) {
            for (int c = 0; c < D2; ++c) turbo_store_h2<stride_tile, swz>(tile_KV, row, c, make_half2(0.0f, 0.0f));
            continue;
        }
        const char * row_ptr = KV_raw + (int64_t)row * stride_bytes;
        int c = 0;
        while (c < D2) {
            const int col         = col_offset + c;
            const int blk_idx     = col / (QK_TURBO3 / 2);
            const int blk_col_end = (blk_idx + 1) * (QK_TURBO3 / 2) - col_offset;
            const int c_end       = min(D2, blk_col_end);

            const block_turbo3_0 * blk = (const block_turbo3_0 *)(row_ptr) + blk_idx;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const float norm = __half2float(__ldcs((const half *)&blk->norm));
#else
            const float norm = __half2float(blk->norm);
#endif

            half scaled[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                scaled[i] = __float2half(TURBO_CENTROIDS_3BIT_FATTN[i] * norm);
            }

            for (; c < c_end; ++c) {
                const int in_blk = (col_offset + c) % (QK_TURBO3 / 2);
                const int j0     = in_blk * 2;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint8_t qs_byte  = __ldcs(&blk->qs[j0 / 4]);
                const uint8_t sgn_byte = __ldcs(&blk->signs[j0 / 8]);
#else
                const uint8_t qs_byte  = blk->qs[j0 / 4];
                const uint8_t sgn_byte = blk->signs[j0 / 8];
#endif
                const int     shift    = (j0 % 4) * 2;
                const uint8_t idx0 = ((qs_byte >> shift)     & 0x3) | (((sgn_byte >> (j0 % 8))     & 0x1) << 2);
                const uint8_t idx1 = ((qs_byte >> (shift+2)) & 0x3) | (((sgn_byte >> (j0 % 8 + 1)) & 0x1) << 2);
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, __halves2half2(scaled[idx0], scaled[idx1]));
            }
        }
    }
}

// Register-select decode of one turbo3 value: pick the centroid magnitude from the
// 2-bit index q with selects and apply the 1-bit sign by flipping the FP32 sign bit.
// Bit-identical to TURBO_CENTROIDS_3BIT_FATTN[(sign << 2) | q] (entries 0..3 are the
// negative centroids with descending magnitude, 4..7 the positive ones ascending),
// without a per-lane divergent __constant__ load that serialises through the ADU.
static __device__ __forceinline__ float flash_attn_ext_turbo3_centroid(const uint32_t q, const uint32_t sign) {
    const uint32_t m   = sign ? q : (3u - q);
    const float    mag = (m & 2u) ? ((m & 1u) ? 0.190207f : 0.118786f)
                                  : ((m & 1u) ? 0.066822f : 0.021663f);
    return __uint_as_float(__float_as_uint(mag) | ((sign ^ 1u) << 31));
}

// Mixed Q8-K/Turbo3-V variant (P5 L1, conversion-free): distribute packed V elements
// across lanes so global reads and shared-memory stores are contiguous within a cache
// row. Decoding is a byte-permute table lookup instead of per-value select/multiply/
// convert chains: the eight 3-bit indices of a chunk are spread into the eight nibbles
// of one word (idx = q | sign<<2, matching TURBO_CENTROIDS_3BIT_FATTN order), the eight
// centroid*norm fp16 values are built once per chunk and split into a low-byte table
// and a high-byte table (8 bytes each, i.e. two PRMT source registers), and each PRMT
// then resolves four indices at once. The table entries are rn(centroid_f32 * norm_f32)
// exactly as before, so the decoded tile is bit-identical to the old loader.
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads = true>
static __device__ __forceinline__ void flash_attn_ext_turbo3_load_tile_flat(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4; // eight decoded values per lane
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    // A 256-value row has exactly 32 eight-value chunks, so one Ampere warp
    // consumes it with contiguous packed reads. Each lane writes one aligned
    // uint4 (four half2 values), avoiding the old lane-per-row strided traffic.
    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        if (oob_check && row >= i_sup) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col, uint4{});
            continue;
        }

        const char * row_ptr = KV_raw + (int64_t)row * stride_bytes;
        const int j0 = 2 * (col_offset + col);
        const block_turbo3_0 * blk = (const block_turbo3_0 *) row_ptr + j0 / QK_TURBO3;
        const int in_blk = j0 % QK_TURBO3; // multiple of 8: qs offset in_blk/4 is even -> 16-bit aligned
        const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 4);
        float norm; uint32_t qs16, sgn;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (stream_loads) { // global source: streaming loads
            norm = __half2float(__ldcs((const half *)&blk->norm));
            qs16 = __ldcs(qsp);
            sgn  = __ldcs(&blk->signs[in_blk / 8]);
        } else
#endif
        { // shared-memory source (staged tile)
            norm = __half2float(blk->norm);
            qs16 = *qsp;
            sgn  = blk->signs[in_blk / 8];
        }

        // spread the eight 2-bit magnitudes (bits 2j..2j+1) into nibbles j, then OR the sign bit in at bit 2
        uint32_t x = qs16;
        x = (x | (x << 8)) & 0x00FF00FFu;
        x = (x | (x << 4)) & 0x0F0F0F0Fu;
        x = (x | (x << 2)) & 0x33333333u;
        uint32_t s = sgn;
        s = (s | (s << 12)) & 0x000F000Fu;
        s = (s | (s << 6))  & 0x03030303u;
        s = (s | (s << 3))  & 0x11111111u;
        const uint32_t idx = x | (s << 2);

        // per-chunk fp16 table T[0..7] = norm * {-m3,-m2,-m1,-m0, m0,m1,m2,m3}
        const uint32_t W0 = ggml_cuda_half2_as_u32(__floats2half2_rn(-0.190207f * norm, -0.118786f * norm));
        const uint32_t W1 = ggml_cuda_half2_as_u32(__floats2half2_rn(-0.066822f * norm, -0.021663f * norm));
        const uint32_t W2 = ggml_cuda_half2_as_u32(__floats2half2_rn( 0.021663f * norm,  0.066822f * norm));
        const uint32_t W3 = ggml_cuda_half2_as_u32(__floats2half2_rn( 0.118786f * norm,  0.190207f * norm));
        const uint32_t A_lo = __byte_perm(W0, W1, 0x6420), A_hi = __byte_perm(W0, W1, 0x7531); // T0..T3 low / high bytes
        const uint32_t B_lo = __byte_perm(W2, W3, 0x6420), B_hi = __byte_perm(W2, W3, 0x7531); // T4..T7

        const uint32_t sel0 = idx & 0xFFFFu, sel1 = idx >> 16;
        const uint32_t lo0 = __byte_perm(A_lo, B_lo, sel0), hi0 = __byte_perm(A_hi, B_hi, sel0); // values 0..3
        const uint32_t lo1 = __byte_perm(A_lo, B_lo, sel1), hi1 = __byte_perm(A_hi, B_hi, sel1); // values 4..7
        uint4 decoded;
        decoded.x = __byte_perm(lo0, hi0, 0x5140);
        decoded.y = __byte_perm(lo0, hi0, 0x7362);
        decoded.z = __byte_perm(lo1, hi1, 0x5140);
        decoded.w = __byte_perm(lo1, hi1, 0x7362);
        turbo_store_u4<stride_tile, swz>(tile_KV, row, col, decoded);
    }
}

// turbo4 flat loader, same shape as the turbo3 flat loader: one lane decodes 32 consecutive values (a quarter
// block, four aligned uint4) per iteration from sixteen packed nibble bytes, so a 256-wide row is eight lanes of
// contiguous packed reads. The 16 centroids are exactly antisymmetric (c[15-i] == -c[i]), so the lookup uses an
// 8-entry fp16 magnitude table T[m] = rn(c[8+m] * norm) built ONCE per 32 values and selected with PRMT; the sign
// bit is XORed in afterwards. rn(-x) == -rn(x), so the decoded tile is bit-identical to flash_attn_ext_turbo4_load_tile.
// block_turbo4_0 = norm + qs[64] (66 B): rows are only 2-byte aligned, hence the 16-bit packed loads.
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads = true>
static __device__ __forceinline__ void flash_attn_ext_turbo4_load_tile_flat(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 16; // 32 decoded values per lane: one table build per four uint4 stores
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 16");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        if (oob_check && row >= i_sup) {
#pragma unroll
            for (int c = 0; c < half2_per_chunk; c += 4) {
                turbo_store_u4<stride_tile, swz>(tile_KV, row, col + c, uint4{});
            }
            continue;
        }

        const char * row_ptr = KV_raw + (int64_t)row * stride_bytes;
        const int j0 = 2 * (col_offset + col);          // first of 32 values, multiple of 32
        const block_turbo4_0 * blk = (const block_turbo4_0 *) row_ptr + j0 / QK_TURBO4;
        const int in_blk = j0 % QK_TURBO4;              // qs offset in_blk/2 is a multiple of 16 -> 16-bit aligned
        const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk / 2);
        float norm; uint32_t x[4];                      // nibble k of x[w] is the 4-bit code of value 8w+k
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (stream_loads) { // global source: streaming loads
            norm = __half2float(__ldcs((const half *)&blk->norm));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                x[w] = __byte_perm((uint32_t) __ldcs(qsp + 2*w), (uint32_t) __ldcs(qsp + 2*w + 1), 0x5410);
            }
        } else
#endif
        { // shared-memory source (staged tile)
            norm = __half2float(blk->norm);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                x[w] = __byte_perm((uint32_t) qsp[2*w], (uint32_t) qsp[2*w + 1], 0x5410);
            }
        }

        // per-chunk fp16 table T[0..7] = norm * {m0..m7}, split into low / high byte planes for PRMT
        const uint32_t W0 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.011349f * norm, 0.034299f * norm));
        const uint32_t W1 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.058050f * norm, 0.083292f * norm));
        const uint32_t W2 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.111036f * norm, 0.143016f * norm));
        const uint32_t W3 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.182877f * norm, 0.241529f * norm));
        const uint32_t A_lo = __byte_perm(W0, W1, 0x6420), A_hi = __byte_perm(W0, W1, 0x7531); // T0..T3 low / high bytes
        const uint32_t B_lo = __byte_perm(W2, W3, 0x6420), B_hi = __byte_perm(W2, W3, 0x7531); // T4..T7

#pragma unroll
        for (int w = 0; w < 4; ++w) {
            // code >= 8: +T[code-8]; code < 8: -T[7-code]
            const uint32_t hi   = (x[w] >> 3) & 0x11111111u;                 // bit 3 of each code (1 = positive)
            const uint32_t idx  = (x[w] & 0x77777777u) ^ ((hi ^ 0x11111111u) * 7u); // 3-bit magnitude selectors
            const uint32_t neg  = hi ^ 0x11111111u;                          // 1 in nibble k where value k is negative

            const uint32_t sel0 = idx & 0xFFFFu, sel1 = idx >> 16;
            const uint32_t lo0 = __byte_perm(A_lo, B_lo, sel0), hi0 = __byte_perm(A_hi, B_hi, sel0); // values 0..3
            const uint32_t lo1 = __byte_perm(A_lo, B_lo, sel1), hi1 = __byte_perm(A_hi, B_hi, sel1); // values 4..7
            uint4 decoded;
            // sign: word v holds values 2v (bit 15) and 2v+1 (bit 31); nibbles 2v, 2v+1 of neg sit at bits 8v and 8v+4
            decoded.x = __byte_perm(lo0, hi0, 0x5140) ^ ((((neg      ) & 0x11u) * 0x08008000u) & 0x80008000u);
            decoded.y = __byte_perm(lo0, hi0, 0x7362) ^ ((((neg >>  8) & 0x11u) * 0x08008000u) & 0x80008000u);
            decoded.z = __byte_perm(lo1, hi1, 0x5140) ^ ((((neg >> 16) & 0x11u) * 0x08008000u) & 0x80008000u);
            decoded.w = __byte_perm(lo1, hi1, 0x7362) ^ ((((neg >> 24) & 0x11u) * 0x08008000u) & 0x80008000u);
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col + 4*w, decoded);
        }
    }
}

// prmt.b32 with the full 4-bit selectors: __byte_perm() masks each selector nibble to 3 bits, but PRMT's
// bit 3 (sign-replicate mode: the selected byte's msb fills the output byte) is what turns a bit sitting on a
// byte msb into a 0x00/0xFF byte mask in one instruction.
static __device__ __forceinline__ uint32_t turbo_prmt(const uint32_t a, const uint32_t b, const uint32_t sel) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
#else
    const uint64_t src = ((uint64_t) b << 32) | a;
    uint32_t d = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (4*i)) & 0xF;
        uint32_t byte = (uint32_t) (src >> (8*(s & 7))) & 0xFF;
        if (s & 8) { byte = (byte & 0x80) ? 0xFF : 0x00; }
        d |= byte << (8*i);
    }
    return d;
#endif
}

// tq5 (5-bit PolarQuant) tile loader for the MMA decode path. block_tq5_0 = norm + qs[64] (low nibbles) +
// qh[16] (high bit, 8 codes per byte, bit i%8). One lane decodes 32 consecutive values (a quarter block: sixteen
// half2, four aligned uint4) per iteration: eight 16-bit qs loads, two 16-bit qh loads and the norm.
//
// The 32 centroids are exactly antisymmetric (c[31-i] == -c[i]) and the high bit is the sign (qh bit set = c[16+lo]
// = +m[lo], clear = c[lo] = -m[15-lo]). So the lookup is a 16-entry fp16 magnitude table T[m] = rn(c[16+m] * norm)
// built once per chunk and kept as byte planes (four registers of low bytes, four of high bytes); each group of four
// values is one PRMT select per plane and table half, merged by bit 3 of the index, and the sign is XORed into the
// high byte. rn(-x) == -rn(x) and the fp32 products are the same ones the shuffle loader formed, so the tile is
// bit-identical to the previous (one __shfl_sync + one fp32 multiply + half a conversion per value) loader.
//
// Layout proof: half2 column c of a row holds elements (2c, 2c+1); element j has its low nibble in qs[j/2] nibble
// (j&1) and its high bit in qh[j/8] bit (j%8), so 32 consecutive values starting at a multiple of 32 are 16 qs
// bytes (nibble k of 32-bit word w = value 8w+k) and 4 qh bytes (bit v = value v).
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, int D2, bool oob_check, bool stream_loads>
static __device__ __forceinline__ void flash_attn_ext_tq5_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 16; // 32 values per lane: one quarter of a 128-value block
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 16");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int chunk = linear - row * chunks_per_row;
        const int col = chunk * half2_per_chunk;
        if (oob_check && row >= i_sup) {
#pragma unroll
            for (int c = 0; c < half2_per_chunk; c += 4) {
                turbo_store_u4<stride_tile, swz>(tile_KV, row, col + c, uint4{});
            }
            continue;
        }

        const char * row_ptr = KV_raw + (int64_t) row * stride_bytes;
        const int j0 = 2*(col_offset + col);                // first of 32 values, multiple of 32
        const block_tq5_0 * blk = (const block_tq5_0 *) row_ptr + j0 / QK_TQ5;
        const int in_blk = j0 % QK_TQ5;                      // 0, 32, 64 or 96
        // qs offset in_blk/2 is a multiple of 16 and qh offset in_blk/8 a multiple of 4 -> 16-bit aligned
        const uint16_t * qsp = (const uint16_t *) (blk->qs + in_blk/2);
        const uint16_t * qhp = (const uint16_t *) (blk->qh + in_blk/8);
        float norm; uint32_t qs[4]; uint32_t qh;             // qs[w] nibble k = magnitude index of value 8w+k; qh bit v = 1: value v negative
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        if constexpr (stream_loads) { // global source: streaming loads
            norm = __half2float(__ldcs((const half *) &blk->norm));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                qs[w] = __byte_perm((uint32_t) __ldcs(qsp + 2*w), (uint32_t) __ldcs(qsp + 2*w + 1), 0x5410);
            }
            qh = __byte_perm((uint32_t) __ldcs(qhp), (uint32_t) __ldcs(qhp + 1), 0x5410);
        } else
#endif
        { // shared-memory source (staged tile)
            norm = __half2float(blk->norm);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                qs[w] = __byte_perm((uint32_t) qsp[2*w], (uint32_t) qsp[2*w + 1], 0x5410);
            }
            qh = __byte_perm((uint32_t) qhp[0], (uint32_t) qhp[1], 0x5410);
        }

        // fp16 magnitude table T[m] = rn(c[16+m] * norm), m = 0..15 (TQ5_CENTROIDS[16..31]), as byte planes
        const uint32_t W0 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.005827f * norm, 0.017515f * norm));
        const uint32_t W1 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.029304f * norm, 0.041269f * norm));
        const uint32_t W2 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.053491f * norm, 0.066064f * norm));
        const uint32_t W3 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.079097f * norm, 0.092730f * norm));
        const uint32_t W4 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.107141f * norm, 0.122569f * norm));
        const uint32_t W5 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.139353f * norm, 0.158003f * norm));
        const uint32_t W6 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.179348f * norm, 0.204892f * norm));
        const uint32_t W7 = ggml_cuda_half2_as_u32(__floats2half2_rn(0.237892f * norm, 0.288236f * norm));
        const uint32_t A_lo = __byte_perm(W0, W1, 0x6420), A_hi = __byte_perm(W0, W1, 0x7531); // T0..T3
        const uint32_t B_lo = __byte_perm(W2, W3, 0x6420), B_hi = __byte_perm(W2, W3, 0x7531); // T4..T7
        const uint32_t C_lo = __byte_perm(W4, W5, 0x6420), C_hi = __byte_perm(W4, W5, 0x7531); // T8..T11
        const uint32_t D_lo = __byte_perm(W6, W7, 0x6420), D_hi = __byte_perm(W6, W7, 0x7531); // T12..T15

        uint4 decoded[4];
        uint32_t * out = reinterpret_cast<uint32_t *>(decoded);
        // Sign-magnitude storage: nibble k of qs[w] is the magnitude index of value 8w+k, bit v of qh its sign.
        // Per 32-bit qs word (8 values) the byte-msb copy of index bit 3 is made once; per 4-value group the
        // work is the selector, the bit-3 byte mask, the two table selects per byte plane and the sign XOR.
#pragma unroll
        for (int w = 0; w < 4; ++w) { // values 8w..8w+7
            const uint32_t idx32 = qs[w];
            const uint32_t idxs4 = idx32 << 4;
#pragma unroll
            for (int h = 0; h < 2; ++h) { // values 8w+4h..8w+4h+3
                const uint32_t sel = (idx32 >> (16*h)) & 0x7777u;             // PRMT selector: index bits 0..2
                // 0xFF in byte k where index k has bit 3 set: bit 4k+3 lands on a byte msb in idxs4 for k even
                // and in idx32 for k odd; PRMT replicate mode (selector bit 3) spreads that msb over the byte
                const uint32_t bm3 = turbo_prmt(idxs4, idx32, h ? 0xFBEA : 0xD9C8);
                const uint32_t neg = (qh >> (8*w + 4*h)) & 0xFu;              // bit k = 1: value 8w+4h+k negative
                // sign into bit 7 of high byte k: neg bit k * 2^(7+7k) is bit 8k+7 (no carries), masked to the msbs
                const uint32_t sgn = (neg * 0x10204080u) & 0x80808080u;
                const uint32_t lo  = (__byte_perm(A_lo, B_lo, sel) & ~bm3) | (__byte_perm(C_lo, D_lo, sel) & bm3);
                const uint32_t hi  = ((__byte_perm(A_hi, B_hi, sel) & ~bm3) | (__byte_perm(C_hi, D_hi, sel) & bm3)) ^ sgn;
                out[4*w + 2*h    ] = __byte_perm(lo, hi, 0x5140); // values 8w+4h,   8w+4h+1
                out[4*w + 2*h + 1] = __byte_perm(lo, hi, 0x7362); // values 8w+4h+2, 8w+4h+3
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            turbo_store_u4<stride_tile, swz>(tile_KV, row, col + 4*c, decoded[c]);
        }
    }
}

// turbo2 (2-bit PolarQuant) tile loader. Plain 2-bit indices (qs, 4/byte), no signs.
static __constant__ float TURBO_CENTROIDS_2BIT_FATTN[4] = {
    -0.133462f, -0.039994f, 0.039994f, 0.133462f
};
template<int stride_tile, bool swz, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo2_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int D2, const int stride_bytes, const int col_offset, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
#pragma unroll
    for (int row = tid; row < nbatch_fa; row += nthreads) {
        if (oob_check && row >= i_sup) {
            for (int c = 0; c < D2; ++c) turbo_store_h2<stride_tile, swz>(tile_KV, row, c, make_half2(0.0f, 0.0f));
            continue;
        }
        const char * row_ptr = KV_raw + (int64_t)row * stride_bytes;
        int c = 0;
        while (c < D2) {
            const int col         = col_offset + c;
            const int blk_idx     = col / (QK_TURBO2 / 2);
            const int blk_col_end = (blk_idx + 1) * (QK_TURBO2 / 2) - col_offset;
            const int c_end       = min(D2, blk_col_end);

            const block_turbo2_0 * blk = (const block_turbo2_0 *)(row_ptr) + blk_idx;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const float norm = __half2float(__ldcs((const half *)&blk->norm));
#else
            const float norm = __half2float(blk->norm);
#endif

            half scaled[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scaled[i] = __float2half(TURBO_CENTROIDS_2BIT_FATTN[i] * norm);
            }

            for (; c < c_end; ++c) {
                const int in_blk = (col_offset + c) % (QK_TURBO2 / 2);
                const int j0     = in_blk * 2;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint8_t qs_byte = __ldcs(&blk->qs[j0 / 4]);
#else
                const uint8_t qs_byte = blk->qs[j0 / 4];
#endif
                const int     shift   = (j0 % 4) * 2;
                const uint8_t idx0 = (qs_byte >> shift)     & 0x3;
                const uint8_t idx1 = (qs_byte >> (shift+2)) & 0x3;
                turbo_store_h2<stride_tile, swz>(tile_KV, row, c, __halves2half2(scaled[idx0], scaled[idx1]));
            }
        }
    }
}

template<int ncols1, int nwarps, int nbatch_fa, bool use_cp_async, bool oob_check, bool use_sparse>
static __device__ __forceinline__ void flash_attn_ext_f16_load_mask(
        const half * const __restrict__ mask_h, half * const __restrict__ tile_mask,
        const int stride_mask, const int k_VKQ_0, const int i_sup, const int j0, const uint3 ne01,
        const int32_t * const __restrict__ indices) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if (stride_mask == INT_MIN) {
        const int64_t * limits = (const int64_t *) mask_h;
        for (int j = threadIdx.y; j < ncols1; j += nwarps) {
            const int row = fastmodulo(j0 + j, ne01);
            const int64_t limit = limits[row];
            for (int i = threadIdx.x; i < nbatch_fa; i += warp_size) {
                tile_mask[j*(nbatch_fa + 8) + i] = half((!oob_check || i < i_sup) && k_VKQ_0 + i >= limit ? -INFINITY : 0.0f);
            }
        }
        return;
    }
    if (stride_mask < 0) {
        // [#175] packed mask: -stride_mask I32 words per row, bit k%32 of word k/32 set = visible (0), clear = -inf.
        // The values match the f16 mask element for element; the stores are synchronous, the caller's barrier publishes them.
        const uint32_t * __restrict__ words = (const uint32_t *) mask_h;
        const int64_t stride_w = -stride_mask;
        if constexpr (!use_sparse && nbatch_fa % 8 == 0 &&
                (nbatch_fa % (8*warp_size) == 0 || (8*warp_size) % nbatch_fa == 0)) {
            if ((k_VKQ_0 & 7) == 0) {
                constexpr int cols_per_warp = nbatch_fa < 8*warp_size ? 8*warp_size/nbatch_fa : 1;
#pragma unroll
                for (int j1 = 0; j1 < ncols1; j1 += nwarps*cols_per_warp) {
                    const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x/(warp_size/cols_per_warp);
                    if (j_sram >= ncols1) {
                        break;
                    }
                    const int j_vram = fastmodulo(j0 + j_sram, ne01);
                    const uint32_t * __restrict__ row = words + int64_t(j_vram)*stride_w;
#pragma unroll
                    for (int i0 = 0; i0 < nbatch_fa; i0 += 8*warp_size) {
                        const int i = i0 + 8*(threadIdx.x % (warp_size/cols_per_warp));
                        uint32_t values[4] = {};
                        if (!oob_check || i < i_sup) {
                            const int k = k_VKQ_0 + i;
                            const uint32_t bits = row[k >> 5] >> (k & 31);
#pragma unroll
                            for (int pair = 0; pair < 4; ++pair) {
                                if (!oob_check || i + 2*pair < i_sup) {
                                    values[pair] = ((bits & (1u << (2*pair))) ? 0u : 0xfc00u) |
                                                  ((bits & (2u << (2*pair))) ? 0u : 0xfc000000u);
                                    if (oob_check && i + 2*pair + 1 >= i_sup) {
                                        values[pair] &= 0xffffu;
                                    }
                                }
                            }
                        }
                        // Match the f16 loader's 16-byte shared-store granularity without an expansion buffer.
                        ((uint4 *) tile_mask)[j_sram*((nbatch_fa + 8)/8) + i/8] =
                            make_uint4(values[0], values[1], values[2], values[3]);
                    }
                }
                return;
            }
        }
        if constexpr (!use_sparse && nbatch_fa % 4 == 0 &&
                (nbatch_fa % (4*warp_size) == 0 || (4*warp_size) % nbatch_fa == 0)) {
            if ((k_VKQ_0 & 3) == 0) {
                constexpr int cols_per_warp = nbatch_fa < 4*warp_size ? 4*warp_size/nbatch_fa : 1;
#pragma unroll
                for (int j1 = 0; j1 < ncols1; j1 += nwarps*cols_per_warp) {
                    const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x/(warp_size/cols_per_warp);
                    if (j_sram >= ncols1) {
                        break;
                    }
                    const int j_vram = fastmodulo(j0 + j_sram, ne01);
                    const uint32_t * __restrict__ row = words + int64_t(j_vram)*stride_w;
#pragma unroll
                    for (int i0 = 0; i0 < nbatch_fa; i0 += 4*warp_size) {
                        const int i = i0 + 4*(threadIdx.x % (warp_size/cols_per_warp));
                        uint2 values = make_uint2(0, 0);
                        if (!oob_check || i < i_sup) {
                            const int k = k_VKQ_0 + i;
                            const uint32_t bits = row[k >> 5] >> (k & 31);
                            values.x = ((bits & 1u) ? 0u : 0xfc00u) | ((bits & 2u) ? 0u : 0xfc000000u);
                            if (!oob_check || i + 2 < i_sup) {
                                values.y = ((bits & 4u) ? 0u : 0xfc00u) | ((bits & 8u) ? 0u : 0xfc000000u);
                            }
                            if (oob_check && i + 1 >= i_sup) {
                                values.x &= 0xffffu;
                            }
                            if (oob_check && i + 3 >= i_sup) {
                                values.y &= 0xffffu;
                            }
                        }
                        // fork: four adjacent bits share one word load and one aligned shared store.
                        ((uint2 *) tile_mask)[j_sram*((nbatch_fa + 8)/4) + i/4] = values;
                    }
                }
                return;
            }
        }
        if constexpr (!use_sparse && nbatch_fa % 2 == 0 &&
                (nbatch_fa % (2*warp_size) == 0 || (2*warp_size) % nbatch_fa == 0)) {
            constexpr int cols_per_warp = nbatch_fa < 2*warp_size ? 2*warp_size/nbatch_fa : 1;
#pragma unroll
            for (int j1 = 0; j1 < ncols1; j1 += nwarps*cols_per_warp) {
                const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x/(warp_size/cols_per_warp);
                if (j_sram >= ncols1) {
                    break;
                }
                const int j_vram = fastmodulo(j0 + j_sram, ne01);
                const uint32_t * __restrict__ row = words + int64_t(j_vram)*stride_w;
#pragma unroll
                for (int i0 = 0; i0 < nbatch_fa; i0 += 2*warp_size) {
                    const int i = i0 + 2*(threadIdx.x % (warp_size/cols_per_warp));
                    // Bounds-checked kernels also use this path for their full tiles. Padded lanes stay zero.
                    uint32_t pair = 0;
                    if (!oob_check || i < i_sup) {
                        const int k = k_VKQ_0 + i;
                        const uint32_t bits = row[k >> 5] >> (k & 31);
                        pair = ((bits & 1u) ? 0u : 0xfc00u) | ((bits & 2u) ? 0u : 0xfc000000u);
                        if (oob_check && i + 1 >= i_sup) {
                            pair &= 0xffffu;
                        }
                    }
                    ((uint32_t *) tile_mask)[j_sram*((nbatch_fa + 8)/2) + i/2] = pair;
                }
            }
            return;
        }
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

            const uint32_t * __restrict__ row = words + int64_t(j_vram)*stride_w;
#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                if (nbatch_fa % warp_size != 0 && i >= nbatch_fa) {
                    break;
                }
                half v;
                if constexpr (use_sparse) {
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                    v = index >= 0 && ((row[index >> 5] >> (index & 31)) & 1u) ? half(0.0f) : half(-INFINITY);
                } else if constexpr (oob_check) {
                    const int k = k_VKQ_0 + i;
                    v = i < i_sup ? (((row[k >> 5] >> (k & 31)) & 1u) ? half(0.0f) : half(-INFINITY)) : half(0.0f);
                } else {
                    const int k = k_VKQ_0 + i;
                    v = ((row[k >> 5] >> (k & 31)) & 1u) ? half(0.0f) : half(-INFINITY);
                }
                tile_mask[j_sram*(nbatch_fa + 8) + i] = v;
            }
        }
        return;
    }
    if constexpr (use_cp_async) {
        static_assert(nbatch_fa <= 8*warp_size && nbatch_fa % 8 == 0, "bad nbatch_fa");
        static_assert(!oob_check, "OOB check incompatible with cp_async");
        static_assert(!use_sparse, "sparse gather incompatible with cp_async");
        constexpr int preload = nbatch_fa >= 32 ? nbatch_fa * sizeof(half) : 64;
        constexpr int cols_per_warp = 8*warp_size/nbatch_fa;
        constexpr int stride_j = nwarps * cols_per_warp;

        const unsigned int tile_mask_32 = ggml_cuda_cvta_generic_to_shared(tile_mask);

#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
            const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x / (warp_size/cols_per_warp);
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
                break;
            }

            const int i = 8 * (threadIdx.x % (nbatch_fa/8));

            cp_async_cg_16<preload>(tile_mask_32 + j_sram*(nbatch_fa*sizeof(half) + 16) + i*sizeof(half), mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + i);
        }
    } else if constexpr (oob_check || use_sparse) {
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (use_sparse) {
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = index >= 0 ? mask_h[int64_t(j_vram)*stride_mask + index] : half(-INFINITY);
                } else {
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = i < i_sup ? mask_h[int64_t(j_vram)*stride_mask + k_VKQ_0 + i] : half(0.0f);
                }
            }
        }
    } else if constexpr (nbatch_fa < 2*warp_size) {
        constexpr int cols_per_warp = 2*warp_size/nbatch_fa;
        constexpr int stride_j = nwarps * cols_per_warp;
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
            const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x / (warp_size/cols_per_warp);
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
                break;
            }

            const int i = threadIdx.x % (warp_size/cols_per_warp);

            ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + 2*i, mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + 2*i);
        }
    } else {
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += 2*warp_size) {
                const int i = i0 + 2*threadIdx.x;

                ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + i, mask_h + int64_t(j_vram)*stride_mask + k_VKQ_0 + i);
            }
        }
    }
}


// Raw-byte staging of compressed KV tiles (q8_0 K / turbo3 V, GQA-packed instances only):
// the packed tile is copied global->shared with cp.async one tile ahead and the loaders
// dequantize from shared memory, so DRAM latency overlaps the previous tile's work.
#ifndef GGML_CUDA_NO_TURBO_STAGE
#define GGML_CUDA_TURBO_STAGE 1
#else
#define GGML_CUDA_TURBO_STAGE 0
#endif
// turbo4 flat PRMT loader for turbo4 K and for turbo4 V behind any K (backlog #66). The flat loader decodes
// bit-identically to the row loader; 0 restores the row loader for those tiles (the q8_0/tq6_0/tq5_0 + turbo4 V
// pairs use the flat loader either way).
#ifndef GGML_CUDA_TURBO4_FLAT_ALL
#define GGML_CUDA_TURBO4_FLAT_ALL 1
#endif
// K staging: a q8_0 / tq6_0 / tq5_0 K tile is staged under turbo3 / q8_0 / turbo4 / tq5_0 V of the D=256 GQA-packed
// instances. tq6_0 V is left out: K-only staging under it measured -0.5% at 100K in two runs (tq5_0 V: +1.8..1.9%).
// q5_1 V (SLOWKV q8_0/q5_1 only) gets K-only staging like tq5_0 V; not measured separately.
// FA66: matched tq6_0/tq6_0 staging (0 = none as before, 1 = K only, 2 = K and V).
#ifndef GGML_CUDA_FA66_STAGE
#define GGML_CUDA_FA66_STAGE 0
#endif
template<int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static constexpr __host__ __device__ bool ggml_cuda_fattn_turbo_stage() {
    return GGML_CUDA_TURBO_STAGE && (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_TQ6_0 || type_K == GGML_TYPE_TQ5_0) &&
        (type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_Q8_0 || type_V == GGML_TYPE_TURBO4_0 ||
         type_V == GGML_TYPE_TQ5_0 || (type_V == GGML_TYPE_Q5_1 && type_K == GGML_TYPE_Q8_0) ||
         (GGML_CUDA_FA66_STAGE >= 1 && type_K == GGML_TYPE_TQ6_0 && type_V == GGML_TYPE_TQ6_0)) &&
        ncols2 > 1 && DKQ == 256 && DV == 256;
}
// V staging: only turbo3 / q8_0 / turbo4 V tiles. tq5_0 V stays unstaged: its streaming tile loader already
// coalesces the 164 B rows, and staging it measured neutral at 100K on the 3090 Ti, so that pair gets K-only
// staging (raw_V is not allocated). tq6_0 V: V staging -6%, K-only staging -0.5%, so neither.
template<int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static constexpr __host__ __device__ bool ggml_cuda_fattn_turbo_stage_v() {
    return ggml_cuda_fattn_turbo_stage<DKQ, DV, ncols2, type_K, type_V>() &&
        (type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_Q8_0 || type_V == GGML_TYPE_TURBO4_0 ||
         (GGML_CUDA_FA66_STAGE >= 2 && type_K == GGML_TYPE_TQ6_0 && type_V == GGML_TYPE_TQ6_0));
}
// packed K row bytes: q8_0 272 B (16-byte aligned rows), tq6_0 196 B / tq5_0 164 B (only 4-byte aligned per head)
template<int DKQ, ggml_type type_K>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_k_row() {
    return type_K == GGML_TYPE_TQ6_0 ? (DKQ/QK_TQ6) * (int) sizeof(block_tq6_0) :
           type_K == GGML_TYPE_TQ5_0 ? (DKQ/QK_TQ5) * (int) sizeof(block_tq5_0) : (DKQ/QK8_0) * (int) sizeof(block_q8_0);
}
template<int DV, ggml_type type_V>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_v_row() {
    // q8_0 272 B, tq6_0 196 B, tq5_0 164 B, turbo4 132 B, turbo3 100 B per 256-wide row; all but q8_0 only 4-byte aligned
    return type_V == GGML_TYPE_Q8_0     ? (DV/QK8_0)     * (int) sizeof(block_q8_0)     :
           type_V == GGML_TYPE_TQ6_0    ? (DV/QK_TQ6)    * (int) sizeof(block_tq6_0)    :
           type_V == GGML_TYPE_TQ5_0    ? (DV/QK_TQ5)    * (int) sizeof(block_tq5_0)    :
           type_V == GGML_TYPE_TURBO4_0 ? (DV/QK_TURBO4) * (int) sizeof(block_turbo4_0) :
                                          (DV/QK_TURBO3) * (int) sizeof(block_turbo3_0);
}
// Shared-memory pitch of a staged row. Rows whose length is not a multiple of 16 are copied as the 16-byte
// chunks that cover [row start, row end) at the row's own alignment (0/4/8/12 mod 16 in the interleaved-head
// KV-cache layout), so the staged row needs room for up to 12 leading bytes: 164 -> 176 (tq5_0), 196 -> 208
// (tq6_0), 100 -> 112 (turbo3), 132 -> 144 (turbo4); 272 (q8_0) stays 272.
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_pitch(const int row_bytes) {
    return row_bytes % 16 == 0 ? row_bytes : 16 * ((row_bytes + 12 + 15) / 16);
}
template<int DKQ, ggml_type type_K>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_k_pitch() {
    return ggml_cuda_fattn_turbo_stage_pitch(ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>());
}
template<int DV, ggml_type type_V>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_v_pitch() {
    return ggml_cuda_fattn_turbo_stage_pitch(ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>());
}
// nbatch_fa is a runtime value in the launcher (ggml_cuda_fattn_mma_get_nbatch_fa), so it is a function argument here.
template<int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_bytes(const int nbatch_fa) {
    return nbatch_fa * (ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>() +
        (ggml_cuda_fattn_turbo_stage_v<DKQ, DV, ncols2, type_K, type_V>() ? ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>() : 0));
}
static constexpr __host__ __device__ int ggml_cuda_fattn_align16(int x) { return (x + 15) & ~15; }

// Staging of nbatch_fa packed KV rows (row_bytes each, source pitch stride_bytes) into a compact shared buffer,
// one of three copy shapes, all 16-byte cp.async where the layout allows it:
//  - rows that are multiples of 16 bytes (q8_0, 272 B) are copied row-wise with 16-byte chunks;
//  - rows that are contiguous (pitch == row_bytes, the per-head-contiguous tensors of test-backend-ops) are one
//    flat byte range, copied with 16-byte chunks when it is 16-byte aligned;
//  - rows in the interleaved-head KV-cache layout (pitch a multiple of 16, at least 16 bytes longer than a row:
//    llama-server's K/V views have pitch n_head_kv * row_bytes, e.g. 4 * 164 = 656 for tq5_0) are copied as the
//    16-byte chunks covering [row start, row end) at the row's own alignment a = src mod 16 (identical for every
//    row of the tile because the pitch is a multiple of 16), landing at the same offset a inside a staged row of
//    pitch ggml_cuda_fattn_turbo_stage_pitch(row_bytes). The extra bytes read before / after a row belong to the
//    neighbouring heads of the same token, i.e. to the same tensor row of the parent view; the first head's row
//    starts on the 16-byte-aligned tensor base.
//  - anything else falls back to 4-byte cp.async.ca copies at the staged pitch.
// The consumer recomputes the copy shape from the same (src, pitch) pair with flash_attn_ext_turbo_stage_layout,
// which returns the staged pitch and the in-row byte offset of the row data.
// cache_global selects cp.async.cg (L2 only) for the 16-byte copies: a staged tile is read exactly once.
template<int row_bytes>
static __device__ __forceinline__ bool flash_attn_ext_turbo_stage_is_flat(const char * src, const int stride_bytes) {
    return row_bytes % 16 != 0 && stride_bytes == row_bytes && ((uintptr_t) src & 15) == 0;
}
template<int row_bytes>
static __device__ __forceinline__ bool flash_attn_ext_turbo_stage_is_rounded(const int stride_bytes) {
    return row_bytes % 16 != 0 && stride_bytes % 16 == 0 && stride_bytes >= row_bytes + 16;
}
// staged pitch and in-row offset the consumer must use for a tile whose first row is at src
template<int row_bytes>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_layout(const char * src, const int stride_bytes, int & pitch, int & off) {
    if (flash_attn_ext_turbo_stage_is_flat<row_bytes>(src, stride_bytes)) {
        pitch = row_bytes; off = 0;
    } else if (flash_attn_ext_turbo_stage_is_rounded<row_bytes>(stride_bytes)) {
        pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes); off = (int) ((uintptr_t) src & 15);
    } else {
        pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes); off = 0;
    }
}
template<bool cache_global>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_cp16(const unsigned int dst, const char * src) {
    if constexpr (cache_global) {
        cp_async_cg_16<0>(dst, src);
    } else {
        cp_async_ca_16(dst, src);
    }
}
template<int nthreads, int nrows, int row_bytes, bool cache_global>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_issue(const unsigned int dst32, const char * src, const int stride_bytes) {
    constexpr int pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes);
    const int tid = threadIdx.y * ggml_cuda_get_physical_warp_size() + threadIdx.x;
    if constexpr (row_bytes % 16 == 0) {
        constexpr int chunks_per_row = row_bytes / 16;
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 16;
            flash_attn_ext_turbo_stage_cp16<cache_global>(dst32 + row * pitch + off, src + (int64_t) row * stride_bytes + off);
        }
        return;
    }
    if (flash_attn_ext_turbo_stage_is_flat<row_bytes>(src, stride_bytes)) {
        constexpr int nbytes = nrows * row_bytes;
        static_assert(nbytes % 16 == 0, "flat staging needs a 16-byte multiple tile");
        for (int off = tid * 16; off < nbytes; off += nthreads * 16) {
            flash_attn_ext_turbo_stage_cp16<cache_global>(dst32 + off, src + off);
        }
    } else if (flash_attn_ext_turbo_stage_is_rounded<row_bytes>(stride_bytes)) {
        const int a = (int) ((uintptr_t) src & 15);           // 0, 4, 8 or 12: same for every row of the tile
        const char * base = src - a;                          // 16-byte aligned
        const int chunks_per_row = (a + row_bytes + 15) / 16; // <= pitch/16
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 16;
            flash_attn_ext_turbo_stage_cp16<cache_global>(dst32 + row * pitch + off, base + (int64_t) row * stride_bytes + off);
        }
    } else {
        static_assert(row_bytes % 4 == 0, "packed rows are 4-byte multiples");
        constexpr int chunks_per_row = row_bytes / 4;
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 4;
            cp_async_ca_4(dst32 + row * pitch + off, src + (int64_t) row * stride_bytes + off);
        }
    }
}

#include "fattn-kvrows-quant.cuh"

// fork: the SJ launcher requires scalar 4/4 records; the half-range margin bounds their K decode.
template<int D, int nbatch_fa, int nwarps>
static __device__ __forceinline__ bool fattn_sj_kvarn_k_finite(
        const fattn_sj_kvarn_ctx & kv, const int p0) {
    static_assert(D == 256 || D == 512, "SJ-KVaRN finite guard requires scalar 4/4 records");
    static_assert(nbatch_fa % 16 == 0 && nbatch_fa <= 128, "SJ-KVaRN finite guard requires one record tile");
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    if (kv.G != 128 || p0 < kv.S || p0 > kv.B - nbatch_fa) {
        return false;
    }
    const int g = (p0 - kv.S)/kv.G;
    const int t0 = (p0 - kv.S) - g*kv.G;
    if (t0 + nbatch_fa > kv.G) {
        return false;
    }
    const char * rec = fattn_sj_kvarn_rec(kv, g);
    float channel_bound = 0.0f;
    float token_bound = 0.0f;
    bool unsafe = false;
    for (int d = tid; d < D; d += nwarps*warp_size) {
        const float scale = __half2float(__ldg((const half *) (rec + kv.k_scale) + d));
        const float zero = __half2float(__ldg((const half *) (rec + kv.k_zero) + d));
        unsafe |= !isfinite(scale) || !isfinite(zero);
        channel_bound = fmaxf(channel_bound, 15.0f*fabsf(scale) + fabsf(zero));
    }
    for (int t = tid; t < nbatch_fa; t += nwarps*warp_size) {
        const float token = __half2float(__ldg((const half *) (rec + kv.k_tok) + t0 + t));
        unsafe |= !isfinite(token);
        token_bound = fmaxf(token_bound, fabsf(token));
    }
    __shared__ float bounds[2*nwarps];
    channel_bound = warp_reduce_max(channel_bound);
    token_bound = warp_reduce_max(token_bound);
    if (threadIdx.x == 0) {
        bounds[2*threadIdx.y + 0] = channel_bound;
        bounds[2*threadIdx.y + 1] = token_bound;
    }
    const bool finite = !__syncthreads_or(unsafe);
    for (int w = 0; w < nwarps; ++w) {
        channel_bound = fmaxf(channel_bound, bounds[2*w + 0]);
        token_bound = fmaxf(token_bound, bounds[2*w + 1]);
    }
    return finite && channel_bound <= 32768.0f && channel_bound*token_bound <= 32768.0f;
}

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps,
    bool use_logit_softcap, bool V_is_K_view, bool use_sparse, bool needs_fixup, bool is_fixup, bool last_iter, bool oob_check,
    typename T_A_KQ, typename T_B_KQ, typename T_C_KQ, typename T_A_VKQ, typename T_B_VKQ, typename T_C_VKQ,
    ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool preserve_cand = false, bool compact_q5g6 = false, bool early_v = false, bool skip_masked_body = false, bool use_kv_rows = false>
static __device__ __forceinline__ void flash_attn_ext_f16_iter(
        const float2 * const __restrict__ Q_f2,
        const half2  * const __restrict__ K_h2,
        const half2  * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const float slope,
        const float logit_softcap,
        const uint3 ne01,
        const int ne02,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        half2        * const __restrict__ tile_Q,
        half2        * const __restrict__ tile_K,
        half2        * const __restrict__ tile_V,
        half         * const __restrict__ tile_mask,
        T_B_KQ       * const __restrict__ Q_B,
        T_C_VKQ      * const __restrict__ VKQ_C,
        float        * const __restrict__ KQ_max,
        float        * const __restrict__ KQ_rowsum,
        const int jt,
        const int kb0,
        const int k_VKQ_sup,
        char         * const __restrict__ raw_K,
        char         * const __restrict__ raw_V,
        const fattn_sj_kvarn_ctx & kv,
        const bool q_is_finite,
        const int kb_next_in = -1, // [ROUNDFIX] next tile to prefetch (dead-tile skip); -1 = kb0 + 1
        int32_t * const __restrict__ tile_idx_base = nullptr,
        const int n_valid_rows = 0) {
    using query_layout = ggml_fattn_query_layout<ncols1, ncols2, compact_q5g6>;

#if defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    constexpr int  warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int  ncols           = ncols1 * ncols2;
    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr bool turbo_stage     = ggml_cuda_fattn_turbo_stage<DKQ, DV, ncols2, type_K, type_V>() && !oob_check;
    constexpr bool turbo_stage_v   = ggml_cuda_fattn_turbo_stage_v<DKQ, DV, ncols2, type_K, type_V>() && !oob_check;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp/ncols; // Number of parallel CUDA warps per Q column.
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa_t<type_K, preserve_cand>(DKQ, DV, ncols);
    // [GEMKV2] D=512 q8_0/q8_0 (fused loader, full rows): REQUIRED on Ampere for the (4,8) tile (its preserve_cand entry is
    // 128) and keeps the Turing/Volta compile passes from tripping the full-row asserts. The host launcher
    // (fattn-mma-turbo.cuh) applies the same override; keep both in step. Only Ampere launches these instances.
    constexpr int  nbatch_K2       = (type_K == GGML_TYPE_I8 || (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0)) && DKQ == 512 ? DKQ/2 : ggml_cuda_fattn_mma_get_nbatch_K2<preserve_cand>(DKQ, DV, ncols);
    constexpr int  nbatch_V2       = (type_K == GGML_TYPE_I8 || (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0)) && DV == 512 ? DV/2 : ggml_cuda_fattn_mma_get_nbatch_V2<preserve_cand>(DKQ, DV, ncols);
    constexpr bool Q_in_reg        = ggml_cuda_fattn_mma_get_Q_in_reg<preserve_cand> (DKQ, DV, ncols);
    // turbo4 KV is dequantized synchronously into SRAM in the load tile; the cp.async
    // multi-stage pipeline (nstages>1) would copy raw turbo bytes as half2 => garbage.
    // Force single-stage synchronous loading for the turbo path.
    constexpr bool is_sj_kvarn        = type_K == GGML_TYPE_I8; // SJ-KVaRN: f16 ring rows + sealed 4-bit body records
    constexpr bool is_turbo_kv     = !is_sj_kvarn && (type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16);
    constexpr int  nstages         = (is_turbo_kv || is_sj_kvarn) ? 0 : ggml_cuda_fattn_mma_get_nstages<preserve_cand>(DKQ, DV, ncols1, ncols2, use_sparse);

    constexpr bool swz = ggml_cuda_fattn_mma_get_swizzled<preserve_cand>(DKQ, DV, ncols1, ncols2);
    constexpr int stride_tile_K = ggml_cuda_fattn_mma_get_stride_tile(nbatch_K2, swz);
    constexpr int stride_tile_V = V_is_K_view ? stride_tile_K : ggml_cuda_fattn_mma_get_stride_tile(nbatch_V2, swz);

    constexpr bool has_kv_rows = use_kv_rows && !is_sj_kvarn && !use_sparse;
    int32_t * const tile_idx_cur  = has_kv_rows ? tile_idx_base + ((nstages > 1 || turbo_stage) ? (kb0 & 1) * nbatch_fa : 0) : nullptr;
    int32_t * const tile_idx_next = has_kv_rows && (nstages > 1 || turbo_stage) ? tile_idx_base + ((kb0 + 1) & 1) * nbatch_fa : nullptr;

    const int k_VKQ_0 = kb0 * nbatch_fa;
    const int k_VKQ_next = (kb_next_in >= 0 ? kb_next_in : kb0 + 1) * nbatch_fa;
#if defined(TURING_MMA_AVAILABLE)
    T_C_KQ KQ_C[nbatch_fa/(np*(cols_per_warp == 8 ? T_C_KQ::I : T_C_KQ::J))];
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];
#else // Volta
    T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];
#endif // defined(TURING_MMA_AVAILABLE)

    if constexpr (nstages > 1) {
        static_assert(!oob_check, "OOB check incompatible with multi-stage pipeline");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");
        static_assert(nbatch_K2 == DKQ/2, "batching not implemented for multi stage loading");
        constexpr bool use_cp_async = true;
        cp_async_wait_all();
        __syncthreads();
        flash_attn_ext_f16_load_tile<stride_tile_V, swz, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
            (V_h2, tile_V, nbatch_V2, stride_V, k_VKQ_0, k_VKQ_sup, use_sparse ? indices : tile_idx_cur);
    } else {
        // the sparse mask values are gathered per element, always load them synchronously
        constexpr bool use_cp_async = nstages == 1 && !use_sparse;
        if constexpr (!turbo_stage && has_kv_rows) {
            flash_attn_ext_kvrows_load_indices<nwarps, nbatch_fa>(tile_idx_cur, indices, k_VKQ_0, n_valid_rows);
        }
        if (mask_h) {
            flash_attn_ext_f16_load_mask<query_layout::mask_rows, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (mask_h, tile_mask, stride_mask, k_VKQ_0, k_VKQ_sup, jt*query_layout::token_step, ne01, indices);
        }
        if constexpr (!turbo_stage && has_kv_rows) {
            __syncthreads();
        }
    }

    bool skip_masked_kq = false;
    if constexpr (is_sj_kvarn) {
        if ((kv.resident_slots || skip_masked_body) && mask_h && k_VKQ_0 >= kv.S && k_VKQ_0 < kv.B) {
            // fork: keep the stream-K partition while avoiding records masked by every query.
            __syncthreads();
            bool live = false;
            const int tid = threadIdx.y*warp_size + threadIdx.x;
            for (int x = tid; x < query_layout::mask_rows*nbatch_fa; x += nwarps*warp_size) {
                const int row = x/nbatch_fa;
                const int key = x%nbatch_fa;
                if ((!oob_check || key < k_VKQ_sup) &&
                        __half2float(tile_mask[row*(nbatch_fa + 8) + key]) != -INFINITY) {
                    live = true;
                }
            }
            if (!__syncthreads_or(live)) {
                if (kv.resident_slots) {
                    return;
                }
                if constexpr (skip_masked_body) {
                    if (q_is_finite && slope == 1.0f && (!use_logit_softcap || isfinite(logit_softcap)) &&
                            kv.body_type == GGML_TYPE_F32 && kv.G == 128 && k_VKQ_0 + nbatch_fa <= kv.B) {
                        skip_masked_kq = fattn_sj_kvarn_k_finite<DKQ, nbatch_fa, nwarps>(kv, k_VKQ_0);
                    }
                }
            }
        }
    }

    // For MLA K and V have the same data.
    // Therefore, iterate over K in reverse and later re-use the data if possible.
#pragma unroll
    for (int k0_start = (DKQ/2-1) - (DKQ/2-1) % nbatch_K2; !skip_masked_kq && k0_start >= 0; k0_start -= nbatch_K2) {
        const int k0_stop = k0_start + nbatch_K2 < DKQ/2 ? k0_start + nbatch_K2 : DKQ/2;

        if constexpr (is_sj_kvarn) {
            // SJ-KVaRN: resolve the tile's first position to a body record (sealed 4-bit rows) or an exact ring row.
            // Tiles never straddle regions or the ring wrap (S % 64 == 0, cap % 128 == 0, B - S a multiple of G).
            static_assert(nbatch_K2 == DKQ/2, "SJ-KVaRN MMA load assumes full-row K tiles (nbatch_K2==DKQ/2)");
            const int k0_diff = k0_stop - k0_start;
            constexpr int nthreads_kv = nwarps * ggml_cuda_get_physical_warp_size();
            const int p0 = k_VKQ_0;
            if (p0 >= kv.S && p0 < kv.B) {
                const int g  = (p0 - kv.S) / kv.G;
                const int t0 = (p0 - kv.S) - g*kv.G;
                flash_attn_ext_sj_kvarn_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_kv, DKQ/2, oob_check, false>
                    (fattn_sj_kvarn_rec(kv, g), t0, kv, tile_K, k_VKQ_sup);
            } else {
                const int row0 = p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap;
                if (p0 < kv.S && kv.sink_type == GGML_TYPE_F16) {
                    const half2 * sink = (const half2 *) fattn_sj_kvarn_sink_row((const char *) K_h2, kv, stride_K*sizeof(half2), row0, false);
                    flash_attn_ext_f16_load_tile<stride_tile_K, swz, nwarps, nbatch_fa, false, oob_check, false>
                        (sink + k0_start, tile_K, k0_diff, kv.sink_stride/sizeof(half2), 0, k_VKQ_sup, nullptr);
                } else if (kv.type_k == GGML_TYPE_TQ6_0) {
                    flash_attn_ext_tq6_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_kv, DKQ/2, oob_check, false>
                        ((const char *) K_h2 + (size_t) row0*stride_K*sizeof(half2), tile_K,
                         stride_K*sizeof(half2), k0_start, k_VKQ_sup);
                } else if (kv.type_k == GGML_TYPE_Q8_0) {
                    flash_attn_ext_q8_0_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_kv, DKQ/2, oob_check>
                        ((const char *) K_h2 + (size_t) row0*stride_K*sizeof(half2), tile_K,
                         stride_K*sizeof(half2), k0_start, k_VKQ_sup);
                } else {
                    flash_attn_ext_f16_load_tile<stride_tile_K, swz, nwarps, nbatch_fa, false, oob_check, false>
                        (K_h2 + k0_start, tile_K, k0_diff, stride_K, row0, k_VKQ_sup, nullptr);
                }
            }
            __syncthreads();
        } else if constexpr (is_turbo_kv) {
            const int k0_diff = k0_stop - k0_start;
            // turbo4: stride_K is a RAW BYTE pitch (nb11). Dequantize the (sub)tile of
            // K columns [k0_start, k0_start+k0_diff) into SRAM, then a single sync.
            static_assert(type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_TURBO4_0 ||
                          type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO2_0 ||
                          type_K == GGML_TYPE_TQ6_0 || type_K == GGML_TYPE_TQ5_0,
                          "only q8_0, turbo2/3/4, tq6 or tq5 K supported on the compressed MMA path");
            static_assert(nbatch_K2 == DKQ/2, "turbo MMA load assumes full-row K tiles (nbatch_K2==DKQ/2)");
            constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
            const char * K_raw = has_kv_rows ? (const char *) K_h2 : (const char *) K_h2 + int64_t(k_VKQ_0) * stride_K;
            int K_pitch = stride_K;
            if constexpr (turbo_stage) {
                cp_async_wait_all();
                __syncthreads();
                if constexpr (early_v && !last_iter) {
                    constexpr int v_bytes = nbatch_fa * ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>();
                    char * next_V = raw_V + ((kb0 + 1) & 1) * v_bytes;
                    flash_attn_ext_turbo_stage_issue<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>(), true>
                        (ggml_cuda_cvta_generic_to_shared(next_V), (const char *) V_h2 + int64_t(k_VKQ_0 + nbatch_fa) * stride_V, stride_V);
                }
                int K_off;
                if constexpr (has_kv_rows) {
                    flash_attn_ext_turbo_stage_layout_rows<ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>()>((const char *) K_h2, stride_K, K_pitch, K_off);
                } else {
                    flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>()>(K_raw, stride_K, K_pitch, K_off);
                }
                K_raw = raw_K + K_off;
            }
            const int32_t * K_row_idx = (!turbo_stage && has_kv_rows) ? tile_idx_cur : nullptr;
            if constexpr (type_K == GGML_TYPE_Q8_0) {
                if constexpr (!turbo_stage && has_kv_rows) {
                    flash_attn_ext_q8_0_load_tile_rows<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check>
                        (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup, K_row_idx);
                } else {
                    flash_attn_ext_q8_0_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check>
                        (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup);
                }
            } else if constexpr (type_K == GGML_TYPE_TURBO4_0) {
                if constexpr (GGML_CUDA_TURBO4_FLAT_ALL && (DKQ/2) % 16 == 0) {
                    // turbo4 K is never staged (K staging is q8_0/tq6_0/tq5_0 only), so this reads global memory
                    if constexpr (!turbo_stage && has_kv_rows) {
                        flash_attn_ext_turbo4_load_tile_flat_rows<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check, !turbo_stage>
                            (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup, K_row_idx);
                    } else {
                        flash_attn_ext_turbo4_load_tile_flat<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check, !turbo_stage>
                            (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup);
                    }
                } else {
                    if constexpr (!turbo_stage && has_kv_rows) {
                        flash_attn_ext_turbo4_load_tile_rows<stride_tile_K, swz, nbatch_fa, nthreads_turbo, oob_check>
                            (K_raw, tile_K, k0_diff, stride_K, k0_start, k_VKQ_sup, K_row_idx);
                    } else {
                        flash_attn_ext_turbo4_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_turbo, oob_check>
                            (K_raw, tile_K, k0_diff, stride_K, k0_start, k_VKQ_sup);
                    }
                }
            } else if constexpr (type_K == GGML_TYPE_TQ6_0) {
                if constexpr (!turbo_stage && has_kv_rows) {
                    FA66_TQ6_LOADER_ROWS<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check, !turbo_stage FA66_NCOLS_ARG>
                        (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup, K_row_idx);
                } else {
                    FA66_TQ6_LOADER<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check, !turbo_stage FA66_NCOLS_ARG>
                        (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup);
                }
            } else if constexpr (type_K == GGML_TYPE_TQ5_0) {
                if constexpr (!turbo_stage && has_kv_rows) {
                    flash_attn_ext_tq5_load_tile_rows<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check, !turbo_stage>
                        (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup, K_row_idx);
                } else {
                    flash_attn_ext_tq5_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_turbo, DKQ/2, oob_check, !turbo_stage>
                        (K_raw, tile_K, K_pitch, k0_start, k_VKQ_sup);
                }
            } else if constexpr (type_K == GGML_TYPE_TURBO3_0) {
                if constexpr (!turbo_stage && has_kv_rows) {
                    flash_attn_ext_turbo3_load_tile_rows<stride_tile_K, swz, nbatch_fa, nthreads_turbo, oob_check>
                        (K_raw, tile_K, k0_diff, stride_K, k0_start, k_VKQ_sup, K_row_idx);
                } else {
                    flash_attn_ext_turbo3_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_turbo, oob_check>
                        (K_raw, tile_K, k0_diff, stride_K, k0_start, k_VKQ_sup);
                }
            } else {
                if constexpr (!turbo_stage && has_kv_rows) {
                    flash_attn_ext_turbo2_load_tile_rows<stride_tile_K, swz, nbatch_fa, nthreads_turbo, oob_check>
                        (K_raw, tile_K, k0_diff, stride_K, k0_start, k_VKQ_sup, K_row_idx);
                } else {
                    flash_attn_ext_turbo2_load_tile<stride_tile_K, swz, nbatch_fa, nthreads_turbo, oob_check>
                        (K_raw, tile_K, k0_diff, stride_K, k0_start, k_VKQ_sup);
                }
            }
            if constexpr (turbo_stage && !last_iter && has_kv_rows) {
                flash_attn_ext_kvrows_load_indices<nwarps, nbatch_fa>(tile_idx_next, indices, k_VKQ_next, n_valid_rows);
            }
            __syncthreads();
            if constexpr (turbo_stage && !last_iter) {
                // raw_K is consumed; stage the next tile's packed K while this tile computes
                if constexpr (has_kv_rows) {
                    flash_attn_ext_turbo_stage_issue_rows<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>(), true>
                        (ggml_cuda_cvta_generic_to_shared(raw_K), raw_K, (const char *) K_h2, stride_K, tile_idx_next);
                } else {
                    flash_attn_ext_turbo_stage_issue<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>(), true>
                        (ggml_cuda_cvta_generic_to_shared(raw_K), (const char *) K_h2 + int64_t(k_VKQ_next) * stride_K, stride_K);
                }
            }
        } else if constexpr (nstages <= 1) {
            // the width as a constant: for heads of 512 the compiler does not see that every tile is equally wide and keeps all loop variants of the loader
            const int k0_diff = (DKQ/2) % nbatch_K2 == 0 ? nbatch_K2 : k0_stop - k0_start;
            constexpr bool use_cp_async = nstages == 1;
            flash_attn_ext_f16_load_tile<stride_tile_K, swz, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (K_h2 + k0_start, tile_K, k0_diff, stride_K, k_VKQ_0, k_VKQ_sup, use_sparse ? indices : tile_idx_cur);
            if (use_cp_async) {
                cp_async_wait_all();
            }
            __syncthreads();
        }

        // Calculate tile of KQ:
        if constexpr (Q_in_reg) {
#pragma unroll
            for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np*T_A_KQ::I) {
                const int i_KQ_0 = i_KQ_00 + (threadIdx.y % np)*T_A_KQ::I;
#pragma unroll
                for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                    T_A_KQ K_A;
                    load_ldmatrix<swz>(K_A, tile_K, i_KQ_0, k_KQ_0 - k0_start, stride_tile_K);
                    if constexpr (cols_per_warp == 8) {
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[k_KQ_0/T_A_KQ::J]);
                    } else {
                        // Wide version of KQ_C is column-major
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                        // AMD matrix C is column-major.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[k_KQ_0/T_A_KQ::J]);
#else
                        // swap A and B for CUDA.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], Q_B[k_KQ_0/T_A_KQ::J], K_A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    }
                }
            }
        } else {
            constexpr int stride_tile_Q = DKQ/2 + 4;
#pragma unroll
            for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                load_ldmatrix(Q_B[0], tile_Q + (threadIdx.y / np)*(T_B_KQ::I*stride_tile_Q) + k_KQ_0, stride_tile_Q);

#pragma unroll
                for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np*T_A_KQ::I) {
                    const int i_KQ_0 = i_KQ_00 + (threadIdx.y % np)*T_A_KQ::I;

                    T_A_KQ K_A;
                    load_ldmatrix<swz>(K_A, tile_K, i_KQ_0, k_KQ_0 - k0_start, stride_tile_K);

                    if constexpr (cols_per_warp == 8) {
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[0]);
                    } else {
                        // Wide version of KQ_C is column-major
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                        // AMD matrix C is column-major.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[0]);
#else
                        // swap A and B for CUDA.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], Q_B[0], K_A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    }
                }
            }
        }

        if constexpr (nstages <= 1) {
            __syncthreads(); // Only needed if tile_K == tile_V.
        }
    }

    if (use_logit_softcap) {
        constexpr int stride = cols_per_warp == 8 ? np*T_C_KQ::I : np*T_C_KQ::J;
        static_assert(nbatch_fa % stride == 0, "bad loop size");
#pragma unroll
        for (int i = 0; i < nbatch_fa/stride; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_C[i].x[l] = logit_softcap*tanhf(KQ_C[i].x[l]);
            }
        }
    }

    float KQ_max_new[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max_new[col] = KQ_max[col];
    }
    float KQ_rowsum_add[cols_per_thread] = {0.0f};

    if constexpr (cols_per_warp == 8) {
        if (mask_h) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::I) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::I;
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i = i0 + T_C_KQ::get_i(l);
                    const int j = query_layout::mask_row(((threadIdx.y / np)*T_C_KQ::J + T_C_KQ::get_j(l)));

                    KQ_C[i00/(np*T_C_KQ::I)].x[l] += slope * __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
                }
            }
        }
        if constexpr (has_kv_rows) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::I) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::I;
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i = i0 + T_C_KQ::get_i(l);
                    if (tile_idx_cur[i] < 0) {
                        KQ_C[i00/(np*T_C_KQ::I)].x[l] = -INFINITY;
                    }
                }
            }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end.
        static_assert(nbatch_fa % (np*T_C_KQ::I) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::I + T_C_KQ::get_i(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = l % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[k0/(np*T_C_KQ::I)].x[l] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

        // Values per KQ column are spread across 8 threads:
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 16; offset >= 4; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[col], offset, warp_size));
            }
        }

        static_assert(nbatch_fa % (np*T_C_KQ::I) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::I + T_C_KQ::get_i(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = l % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_C[k0/(np*T_C_KQ::I)].x[l] = expf(KQ_C[k0/(np*T_C_KQ::I)].x[l] - KQ_max_new[KQ_idx]);
                    KQ_rowsum_add[KQ_idx] += KQ_C[k0/(np*T_C_KQ::I)].x[l];
                } else {
                    KQ_C[k0/(np*T_C_KQ::I)].x[l] = 0.0f;
                }
            }
        }
    } else { // not Turing mma or T_B_KQ::I > 8
        if (mask_h) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::J) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::J;

                // The mask is stored as 16 bit half values, loading them as 32 bit half2 values is preferred in terms of speed.
                // However, this is not possible for RDNA3 where 2 consecutive l indices are not consecutive in the mask memory layout.
#ifdef RDNA3
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i = i0 + T_C_KQ::get_j(l);
                    const int j = query_layout::mask_row(((threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l)));

                    KQ_C[i00/(np*T_C_KQ::J)].x[l] += __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
                }
#else
#pragma unroll
                for (int l0 = 0; l0 < T_C_KQ::ne; l0 += 2) {
                    const int i = (i0 + T_C_KQ::get_j(l0)) / 2;
                    const int j = query_layout::mask_row(((threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l0)));

                    const float2 tmp = __half22float2(((const half2 *)tile_mask)[j*(nbatch_fa/2 + 4) + i]);
                    KQ_C[i00/(np*T_C_KQ::J)].x[l0 + 0] += slope*tmp.x;
                    KQ_C[i00/(np*T_C_KQ::J)].x[l0 + 1] += slope*tmp.y;
                }
#endif // RDNA3
            }
        }
        if constexpr (has_kv_rows) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::J) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::J;
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i = i0 + T_C_KQ::get_j(l);
                    if (tile_idx_cur[i] < 0) {
                        KQ_C[i00/(np*T_C_KQ::J)].x[l] = -INFINITY;
                    }
                }
            }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end.
        static_assert(nbatch_fa % (np*T_C_KQ::J) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::J + T_C_KQ::get_j(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = (l/2) % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[(k0/(np*T_C_KQ::J))].x[l] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#if defined(TURING_MMA_AVAILABLE)
            // Values per KQ column are spread across 4 threads:
            constexpr int offset_first = 2;
            constexpr int offset_last  = 1;
#elif defined(AMD_MFMA_AVAILABLE)
            // MFMA: 4 threads per Q column (threadIdx.x % 16 == col, spaced by 16).
            constexpr int offset_first = 32;
            constexpr int offset_last  = 16;
#elif defined(AMD_WMMA_AVAILABLE)
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 16;
            constexpr int offset_last  = 16;
#else // Volta
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 2;
            constexpr int offset_last  = 2;
#endif // defined(TURING_MMA_AVAILABLE)
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFF, KQ_max_new[col], offset, warp_size));
            }
        }

        static_assert(nbatch_fa % (np*T_C_KQ::J) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::J + T_C_KQ::get_j(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = (l/2) % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = expf(KQ_C[(k0/(np*T_C_KQ::J))].x[l] - KQ_max_new[KQ_idx]);
                    KQ_rowsum_add[KQ_idx] += KQ_C[(k0/(np*T_C_KQ::J))].x[l];
                } else {
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = 0.0f;
                }
            }
        }
    }

    {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const float KQ_max_diff = KQ_max[col] - KQ_max_new[col];
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new[col];

            *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

            // Scale previous KQ_rowsum to account for a potential increase in KQ_max:
            KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_rowsum_add[col];
        }

#if defined(TURING_MMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>) {
            // [VACC32] FP32 value sums: thread column as for KQ_C (8 columns: l%2, 16: (l/2)%2)
#pragma unroll
            for (int i = 0; i < DV/16; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[(cols_per_warp == 8 ? l : l/2) % cols_per_thread];
                }
            }
        } else if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                    }
                }
            }
        }
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
            for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[0];
                }
            }
        }
#else // Volta
        const half2 KQ_max_scale_h2 = make_half2(
            KQ_max_scale[(threadIdx.x / 2) % 2], KQ_max_scale[(threadIdx.x / 2) % 2]);
#pragma unroll
        for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        }
#endif // defined(TURING_MMA_AVAILABLE)
    }

    // Convert KQ C tiles into B tiles for VKQ calculation:
    T_B_VKQ B[nbatch_fa/(np*2*T_B_VKQ::J)];
    static_assert(nbatch_fa % (np*2*T_B_VKQ::J) == 0, "bad loop size");
    if constexpr (cols_per_warp == 8) {
#pragma unroll
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            B[k] = get_transposed(get_half2(KQ_C[k]));
        }
    } else {
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            B[k] = get_half2(KQ_C[k]);
        }
    }

    if constexpr (nstages > 1) {
        static_assert(!use_sparse, "sparse gather not implemented for multi-stage loading");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");
        // Preload K tile for next iteration:
        constexpr bool use_cp_async = true;
        cp_async_wait_all();
        if constexpr (has_kv_rows) {
            if (!last_iter) {
                flash_attn_ext_kvrows_load_indices<nwarps, nbatch_fa>(tile_idx_next, indices, k_VKQ_0 + nbatch_fa, n_valid_rows);
            }
        }
        __syncthreads();
        if (!last_iter) {
            if (mask_h) {
                // [TILEROT] k_VKQ_next == k_VKQ_0 + nbatch_fa except under GGML_CUDA_FA_KVROT (wrap to tile 0)
                flash_attn_ext_f16_load_mask<query_layout::mask_rows, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                    (mask_h, tile_mask, stride_mask, k_VKQ_next, k_VKQ_sup, jt*query_layout::token_step, ne01, nullptr);
            }
            flash_attn_ext_f16_load_tile<stride_tile_K, swz, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (K_h2, tile_K, nbatch_K2, stride_K, k_VKQ_next, k_VKQ_sup, use_sparse ? indices : tile_idx_next);
        }
    }


    // Calculate VKQ tile, need to use logical rather than physical elements for i0 due to transposition of V:
#pragma unroll
    for (int i0_start = 0; i0_start < DV; i0_start += 2*nbatch_V2) {
        static_assert(DV % (2*nbatch_V2) == 0, "bad loop size");
        const int i0_stop = i0_start + 2*nbatch_V2;

        if constexpr (is_sj_kvarn) {
            static_assert(!V_is_K_view, "SJ-KVaRN MMA path never uses V_is_K_view");
            static_assert(nbatch_V2 == DV/2, "SJ-KVaRN MMA load assumes full-row V tiles (nbatch_V2==DV/2)");
            const int i0_diff = i0_stop - i0_start;
            constexpr int nthreads_kv = nwarps * ggml_cuda_get_physical_warp_size();
            const int p0 = k_VKQ_0;
            if (p0 >= kv.S && p0 < kv.B) {
                const int g  = (p0 - kv.S) / kv.G;
                const int t0 = (p0 - kv.S) - g*kv.G;
                flash_attn_ext_sj_kvarn_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_kv, DV/2, oob_check, true>
                    (fattn_sj_kvarn_rec(kv, g), t0, kv, tile_V, k_VKQ_sup);
            } else {
                const int row0 = p0 < kv.S ? p0 : kv.S + (p0 - kv.S) % kv.cap;
                if (p0 < kv.S && kv.sink_type == GGML_TYPE_F16) {
                    const half2 * sink = (const half2 *) fattn_sj_kvarn_sink_row((const char *) V_h2, kv, stride_V*sizeof(half2), row0, true);
                    flash_attn_ext_f16_load_tile<stride_tile_V, swz, nwarps, nbatch_fa, false, oob_check, false>
                        (sink + i0_start/2, tile_V, i0_diff/2, kv.sink_stride/sizeof(half2), 0, k_VKQ_sup, nullptr);
                } else if (kv.type_v == GGML_TYPE_TQ6_0) {
                    flash_attn_ext_tq6_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_kv, DV/2, oob_check, false>
                        ((const char *) V_h2 + (size_t) row0*stride_V*sizeof(half2), tile_V,
                         stride_V*sizeof(half2), i0_start/2, k_VKQ_sup);
                } else if (kv.type_v == GGML_TYPE_Q8_0) {
                    flash_attn_ext_q8_0_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_kv, DV/2, oob_check>
                        ((const char *) V_h2 + (size_t) row0*stride_V*sizeof(half2), tile_V,
                         stride_V*sizeof(half2), i0_start/2, k_VKQ_sup);
                } else {
                    flash_attn_ext_f16_load_tile<stride_tile_V, swz, nwarps, nbatch_fa, false, oob_check, false>
                        (V_h2 + i0_start/2, tile_V, i0_diff/2, stride_V, row0, k_VKQ_sup, nullptr);
                }
            }
            __syncthreads();
        } else if constexpr (is_turbo_kv) {
            const int i0_diff = i0_stop - i0_start;
            // turbo4 V: stride_V is a RAW BYTE pitch (nb21), V_is_K_view is false.
            // Dequantize the V (sub)tile of columns [i0_start/2, ...) into SRAM, then sync.
            static_assert(type_V == GGML_TYPE_Q8_0 || type_V == GGML_TYPE_TURBO4_0 || type_V == GGML_TYPE_TURBO3_0 ||
                          type_V == GGML_TYPE_TURBO2_0 || type_V == GGML_TYPE_TQ6_0 || type_V == GGML_TYPE_TQ5_0 ||
                          type_V == GGML_TYPE_Q5_1,
                          "only q8_0, q5_1, turbo2/3/4, tq6 or tq5 V supported on the MMA turbo path");
            static_assert(!V_is_K_view, "turbo MMA path never uses V_is_K_view");
            static_assert(nbatch_V2 == DV/2, "turbo MMA load assumes full-row V tiles (nbatch_V2==DV/2)");
            constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
            const char * V_raw = has_kv_rows ? (const char *) V_h2 : (const char *) V_h2 + int64_t(k_VKQ_0) * stride_V;
            int V_pitch = stride_V;
            if constexpr (turbo_stage_v) {
                int V_off; // landed with the K tile (waited on above)
                if constexpr (has_kv_rows) {
                    flash_attn_ext_turbo_stage_layout_rows<ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>((const char *) V_h2, stride_V, V_pitch, V_off);
                } else {
                    flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>(V_raw, stride_V, V_pitch, V_off);
                }
                constexpr int v_bytes = nbatch_fa * ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>();
                V_raw = raw_V + (early_v ? (kb0 & 1) * v_bytes : 0) + V_off;
            }
            const int32_t * V_row_idx = (!turbo_stage_v && has_kv_rows) ? tile_idx_cur : nullptr;
            if constexpr (type_V == GGML_TYPE_Q8_0) {
                // same conversion-free decode as the K tile: V rows are row-major [kv][DV] like K, transposed on ldmatrix
                if constexpr (!turbo_stage_v && has_kv_rows) {
                    flash_attn_ext_q8_0_load_tile_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup, V_row_idx);
                } else {
                    flash_attn_ext_q8_0_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup);
                }
            } else if constexpr (type_V == GGML_TYPE_Q5_1) {
                // SLOWKV q8_0/q5_1: unstaged V, decoded straight from global memory
                if constexpr (!turbo_stage_v && has_kv_rows) {
                    flash_attn_ext_q5_1_load_tile_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup, V_row_idx);
                } else {
                    flash_attn_ext_q5_1_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup);
                }
            } else if constexpr (type_V == GGML_TYPE_TURBO4_0) {
                if constexpr (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_TQ6_0 || type_K == GGML_TYPE_TQ5_0 ||
                              (GGML_CUDA_TURBO4_FLAT_ALL && (DV/2) % 16 == 0)) {
                    if constexpr (!turbo_stage_v && has_kv_rows) {
                        flash_attn_ext_turbo4_load_tile_flat_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v>
                            (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup, V_row_idx);
                    } else {
                        flash_attn_ext_turbo4_load_tile_flat<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v>
                            (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup);
                    }
                } else {
                    if constexpr (!turbo_stage_v && has_kv_rows) {
                        flash_attn_ext_turbo4_load_tile_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, oob_check>
                            (V_raw, tile_V, i0_diff/2, stride_V, i0_start/2, k_VKQ_sup, V_row_idx);
                    } else {
                        flash_attn_ext_turbo4_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_turbo, oob_check>
                            (V_raw, tile_V, i0_diff/2, stride_V, i0_start/2, k_VKQ_sup);
                    }
                }
            } else if constexpr (type_V == GGML_TYPE_TQ6_0) {
                if constexpr (!turbo_stage_v && has_kv_rows) {
                    FA66_TQ6_LOADER_ROWS<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v FA66_NCOLS_ARG>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup, V_row_idx);
                } else {
                    FA66_TQ6_LOADER<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v FA66_NCOLS_ARG>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup);
                }
            } else if constexpr (type_V == GGML_TYPE_TQ5_0) {
                if constexpr (!turbo_stage_v && has_kv_rows) {
                    flash_attn_ext_tq5_load_tile_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup, V_row_idx);
                } else {
                    flash_attn_ext_tq5_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v>
                        (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup);
                }
            } else if constexpr (type_V == GGML_TYPE_TURBO3_0) {
                if constexpr (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_TQ6_0 || type_K == GGML_TYPE_TQ5_0) {
                    if constexpr (!turbo_stage_v && has_kv_rows) {
                        flash_attn_ext_turbo3_load_tile_flat_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v>
                            (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup, V_row_idx);
                    } else {
                        flash_attn_ext_turbo3_load_tile_flat<stride_tile_V, swz, nbatch_fa, nthreads_turbo, DV/2, oob_check, !turbo_stage_v>
                            (V_raw, tile_V, V_pitch, i0_start/2, k_VKQ_sup);
                    }
                } else {
                    if constexpr (!turbo_stage_v && has_kv_rows) {
                        flash_attn_ext_turbo3_load_tile_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, oob_check>
                            (V_raw, tile_V, i0_diff/2, stride_V, i0_start/2, k_VKQ_sup, V_row_idx);
                    } else {
                        flash_attn_ext_turbo3_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_turbo, oob_check>
                            (V_raw, tile_V, i0_diff/2, stride_V, i0_start/2, k_VKQ_sup);
                    }
                }
            } else {
                if constexpr (!turbo_stage_v && has_kv_rows) {
                    flash_attn_ext_turbo2_load_tile_rows<stride_tile_V, swz, nbatch_fa, nthreads_turbo, oob_check>
                        (V_raw, tile_V, i0_diff/2, stride_V, i0_start/2, k_VKQ_sup, V_row_idx);
                } else {
                    flash_attn_ext_turbo2_load_tile<stride_tile_V, swz, nbatch_fa, nthreads_turbo, oob_check>
                        (V_raw, tile_V, i0_diff/2, stride_V, i0_start/2, k_VKQ_sup);
                }
            }
            __syncthreads();
            if constexpr (turbo_stage_v && !early_v && !last_iter) {
                if constexpr (has_kv_rows) {
                    flash_attn_ext_turbo_stage_issue_rows<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>(), true>
                        (ggml_cuda_cvta_generic_to_shared(raw_V), raw_V, (const char *) V_h2, stride_V, tile_idx_next);
                } else {
                    flash_attn_ext_turbo_stage_issue<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>(), true>
                        (ggml_cuda_cvta_generic_to_shared(raw_V), (const char *) V_h2 + int64_t(k_VKQ_next) * stride_V, stride_V);
                }
            }
        } else if constexpr (nstages <= 1) {
            if (!V_is_K_view || i0_stop > 2*nbatch_K2) {
                constexpr bool use_cp_async = nstages == 1;
                flash_attn_ext_f16_load_tile<stride_tile_V, swz, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                    (V_h2 + i0_start/2, tile_V, nbatch_V2, stride_V, k_VKQ_0, k_VKQ_sup, use_sparse ? indices : tile_idx_cur);
                if (use_cp_async) {
                    cp_async_wait_all();
                }
                __syncthreads();
            }
        }
        const half2 * tile_V_i = !V_is_K_view || i0_stop > 2*nbatch_K2 ? tile_V : tile_V + i0_start/2;

#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += T_A_VKQ::I) {
            static_assert((nbatch_fa/2) % (np*T_A_VKQ::J) == 0, "bad loop size");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa/2; k00 += np*T_A_VKQ::J) {
                const int k0 = k00 + (threadIdx.y % np)*T_A_VKQ::J;

                T_A_VKQ A; // Transposed in SRAM but not in registers, gets transposed on load.
                load_ldmatrix_trans<swz>(A, tile_V, 2*k0, (int)(tile_V_i - tile_V) + (i_VKQ_0 - i0_start)/2, stride_tile_V);
                if constexpr (T_B_KQ::I == 8) {
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[k00/(np*T_A_VKQ::J)]);
                } else {
                    // Wide version of VKQ_C is column-major.
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    // AMD matrix C is column-major.
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[k00/(np*T_A_VKQ::J)]);
#else
                    // swap A and B for CUDA.
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], B[k00/(np*T_A_VKQ::J)], A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                }
            }
        }
#else // Volta
        constexpr int i0_stride = 2*T_C_VKQ::J;
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += i0_stride) {
            static_assert(nbatch_fa % (np*T_A_VKQ::I) == 0, "bad loop size");
            static_assert(2*T_B_VKQ::J == T_A_VKQ::I, "bad tile sizes");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa; k00 += np*T_A_VKQ::I) {
                const int k0 = k00 + (threadIdx.y % np)*T_A_VKQ::I;

                T_A_VKQ A; // Transposed in both SRAM and registers, load normally.
                static_assert(!swz, "Volta has no ldmatrix");
                load_ldmatrix(A, tile_V_i + k0*stride_tile_V + (i_VKQ_0 - i0_start)/2, stride_tile_V);
                mma(VKQ_C[i_VKQ_0/i0_stride], B[k00/(np*T_A_VKQ::I)], A);
            }
        }
#endif // defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)

        if constexpr (nstages <= 1) {
            __syncthreads(); // Only needed if tile_K == tile_V.
        }
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup,
        scale, slope, logit_softcap, ne01, ne02,
        stride_K, stride_V, stride_mask,
        tile_Q, tile_K, tile_V, tile_mask,
        Q_B, VKQ_C, KQ_max, KQ_rowsum, kb0, kv, q_is_finite);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

#if defined(TURING_MMA_AVAILABLE)
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
// If there are only 8 columns, use thinner B tiles to avoid wasting compute:
template<int DKQ> struct mma_tile_sizes<DKQ, 8> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
// For very large head sizes, use thinner B tiles to reduce register pressure:
template<> struct mma_tile_sizes<256, 16> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
template<> struct mma_tile_sizes<512, 16> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
template<> struct mma_tile_sizes<512, 32> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
#elif defined(AMD_WMMA_AVAILABLE)
#ifdef RDNA3
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<80, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<112, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
#else
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR>;           // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR_SCRAMBLED>; // column-major
};
template<int ncols> struct mma_tile_sizes<80, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
template<int ncols> struct mma_tile_sizes<112, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
#endif // RDNA3
#elif defined(AMD_MFMA_AVAILABLE)
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16, 16, float>; // column-major
};
#else // Volta
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile< 8,  4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_C_KQ  = tile<32,  8, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile< 8,  4, half2, DATA_LAYOUT_J_MAJOR_MIRRORED>; // column-major
    using T_B_VKQ = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_C_VKQ = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
};
#endif // defined(TURING_MMA_AVAILABLE)

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps, bool use_logit_softcap, bool V_is_K_view, bool use_sparse, bool needs_fixup, bool is_fixup,
    ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool output_partial = false,
    bool preserve_cand = ggml_cuda_fattn_mma_cand_pair(type_K, type_V), bool compact_q5g6 = false, bool early_v = false, bool skip_masked_body = false, bool use_kv_rows = false,
    bool tile_rot = false, bool vacc32 = false>
static __device__ __forceinline__ void flash_attn_ext_f16_process_tile(
        const float2 * const __restrict__ Q_f2,
        const half2  * const __restrict__ K_h2,
        const half2  * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        const float  * const __restrict__ sinks_f,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const float slope,
        const float logit_softcap,
        const uint3 ne01,
        const int ne02,
        const int gqa_ratio,
        const int ne11,
        const int stride_Q1,
        const int stride_Q2,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        const int jt,
        const int zt_gqa,
        const int kb0_start,
        const int kb0_stop,
        const fattn_sj_kvarn_ctx & kv,
        const uint32_t * const __restrict__ live_bits = nullptr, // [ROUNDFIX] per-tile "any query sees a key" bits, nullptr = all live
        const int kb0_max = 0) { // [TILEROT] rotated tiles only: K/V tiles >= kb0_max are fully masked and skipped
    using query_layout = ggml_fattn_query_layout<ncols1, ncols2, compact_q5g6>;

#if defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols = ncols1 * ncols2;
    #if defined(AMPERE_MMA_AVAILABLE)
    constexpr int tile_key = ggml_cuda_fattn_mma_tile_key(DKQ, preserve_cand, true);
#else
    constexpr int tile_key = DKQ;
#endif
    using     T_A_KQ    = typename mma_tile_sizes<tile_key, ncols>::T_A_KQ;
    using     T_B_KQ    = typename mma_tile_sizes<tile_key, ncols>::T_B_KQ;
    using     T_C_KQ    = typename mma_tile_sizes<tile_key, ncols>::T_C_KQ;
    using     T_A_VKQ   = typename mma_tile_sizes<tile_key, ncols>::T_A_VKQ;
    using     T_B_VKQ   = typename mma_tile_sizes<tile_key, ncols>::T_B_VKQ;
    using T_C_VKQ_def   = typename mma_tile_sizes<tile_key, ncols>::T_C_VKQ;
#if defined(TURING_MMA_AVAILABLE)
    // [VACC32] same A/B tiles, FP32 accumulator (mma f32.f16.f16.f32); vacc32 = false leaves the FP16 tile
    using T_C_VKQ = std::conditional_t<vacc32, std::conditional_t<T_B_KQ::I == 8, tile<16, 8, float>, tile<16, 16, float>>, T_C_VKQ_def>;
#else
    using T_C_VKQ = T_C_VKQ_def;
#endif
#if defined(AMPERE_MMA_AVAILABLE)
    static_assert(!preserve_cand || T_B_KQ::I == (ncols == 8 ? 8 : 16), "CAND B tile width");
    static_assert(!preserve_cand || T_C_VKQ_def::J == (ncols == 8 ? 4 : 8), "CAND VKQ tile width");
#endif

    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp/ncols; // Number of parallel CUDA warps per Q column.
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa_t<type_K, preserve_cand>(DKQ, DV, ncols);
    constexpr int  nbatch_K2       = (type_K == GGML_TYPE_I8 || (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0)) && DKQ == 512 ? DKQ/2 : ggml_cuda_fattn_mma_get_nbatch_K2<preserve_cand>     (DKQ, DV, ncols);
    constexpr int  nbatch_V2       = (type_K == GGML_TYPE_I8 || (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0)) && DV == 512 ? DV/2 : ggml_cuda_fattn_mma_get_nbatch_V2<preserve_cand>     (DKQ, DV, ncols);
    constexpr int  nbatch_combine  = ggml_cuda_fattn_mma_get_nbatch_combine<preserve_cand>(DKQ, DV, ncols);
    constexpr bool Q_in_reg        = ggml_cuda_fattn_mma_get_Q_in_reg<preserve_cand>      (DKQ, DV, ncols);
    // Force single-stage synchronous loading for the turbo path (see iter for rationale).
    constexpr bool is_sj_kvarn        = type_K == GGML_TYPE_I8; // SJ-KVaRN: f16 ring rows + sealed 4-bit body records
    constexpr bool is_turbo_kv     = !is_sj_kvarn && (type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16);
    constexpr int  nstages         = (is_turbo_kv || is_sj_kvarn) ? 0 : ggml_cuda_fattn_mma_get_nstages<preserve_cand>(DKQ, DV, ncols1, ncols2, use_sparse);

    if (cols_per_warp > ncols) {
        NO_DEVICE_CODE;
        return;
    }

    static_assert(nwarps * (cols_per_warp/ncols2) % ncols1 == 0, "bad nwarps");

    constexpr int stride_tile_Q = DKQ/2     + 4;
    constexpr bool swz = ggml_cuda_fattn_mma_get_swizzled<preserve_cand>(DKQ, DV, ncols1, ncols2);
    constexpr int stride_tile_K = ggml_cuda_fattn_mma_get_stride_tile(nbatch_K2, swz);
    constexpr int stride_tile_V = V_is_K_view ? stride_tile_K : ggml_cuda_fattn_mma_get_stride_tile(nbatch_V2, swz);
    constexpr int stride_tile_KV_max = stride_tile_K > stride_tile_V ? stride_tile_K : stride_tile_V;

    extern __shared__ half2 tile_Q[];
    half2 * tile_K    = Q_in_reg              ? tile_Q                             : tile_Q + ncols     * stride_tile_Q;
    half2 * tile_V    =           nstages > 1 ? tile_K + nbatch_fa * stride_tile_K : tile_K;
    half  * tile_mask = (half *) (nstages > 1 ? tile_V + nbatch_fa * stride_tile_V : tile_V + nbatch_fa * stride_tile_KV_max);

    // raw compressed-tile staging buffers & kv_rows double-buffered tile_idx (must match the host launchers)
    constexpr bool turbo_stage   = ggml_cuda_fattn_turbo_stage<DKQ, DV, ncols2, type_K, type_V>();
    constexpr bool turbo_stage_v = ggml_cuda_fattn_turbo_stage_v<DKQ, DV, ncols2, type_K, type_V>();
    static_assert(!early_v || (turbo_stage_v && !use_sparse), "early V needs dense compressed staging");
    constexpr size_t raw_bytes = turbo_stage ?
        size_t(ggml_cuda_fattn_turbo_stage_bytes<DKQ, DV, ncols2, type_K, type_V>(nbatch_fa)) +
        (early_v ? size_t(nbatch_fa) * ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>() : 0) : 0;
    constexpr bool has_kv_rows = use_kv_rows && !is_sj_kvarn && !use_sparse;
    constexpr fattn_mma_kvrows_smem_layout smem_layout = ggml_cuda_fattn_mma_compute_smem_layout(
        Q_in_reg,
        size_t(ncols) * (DKQ/2 + 4) * sizeof(half2),
        size_t(nstages <= 1 ? nbatch_fa * stride_tile_KV_max : nbatch_fa * (stride_tile_K + stride_tile_V)) * sizeof(half2),
        size_t(query_layout::mask_rows) * (nbatch_fa/2 + 4) * sizeof(half2),
        size_t(nwarps * cols_per_warp) * (nbatch_combine + 4) * sizeof(half2),
        turbo_stage,
        raw_bytes,
        has_kv_rows,
        nbatch_fa);
    char * raw_K = turbo_stage ? (char *) tile_Q + smem_layout.stage_off : nullptr;
    char * raw_V = turbo_stage_v ? raw_K + nbatch_fa * ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>() : nullptr;
    int32_t * const tile_idx_base = has_kv_rows ? (int32_t *) ((char *) tile_Q + smem_layout.tile_idx_off) : nullptr;
    static_assert(!turbo_stage_v || (nbatch_fa * ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>()) % 16 == 0, "raw_V must stay 16-byte aligned");
    static_assert(!turbo_stage || nbatch_fa % 4 == 0, "flat staging needs a 16-byte multiple tile");

    T_B_KQ    Q_B[(Q_in_reg ? DKQ/(2*T_B_KQ::J) : 1)];
#if defined(TURING_MMA_AVAILABLE)
    T_C_VKQ VKQ_C[cols_per_warp == 8 ? DV/T_C_VKQ::I : (vacc32 ? DV/T_C_VKQ::J : DV/(2*T_C_VKQ::J))];
#elif defined(AMD_WMMA_256B_AVAILABLE)
    T_C_VKQ VKQ_C[DV % 32 != 0       ? DV/T_C_VKQ::J : DV/(2*T_C_VKQ::J)];
#elif defined(AMD_MFMA_AVAILABLE)
    T_C_VKQ VKQ_C[                                     DV/T_C_VKQ::J];
#elif defined(AMD_WMMA_AVAILABLE)
    T_C_VKQ VKQ_C[                                     DV/(2*T_C_VKQ::J)];
#else // Volta
    T_C_VKQ VKQ_C[                                     DV/(2*T_C_VKQ::J)];
#endif // defined(TURING_MMA_AVAILABLE)

    float KQ_rowsum[cols_per_thread] = {0.0f};
    float KQ_max[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max[col] = -FLT_MAX/2.0f;
    }

    // Load Q data into tile_Q, either temporarily or permanently.
    // Q in registers is faster, but register pressure is the biggest bottleneck.
    // The loading is done with decreasing granularity for D for better memory bandwidth.
    const half2 scale_h2 = make_half2(scale, scale);
    bool q_is_finite = true;
#pragma unroll
    for (int stride_k : {warp_size, warp_size/2, warp_size/4, warp_size/8}) {
        const int k0_start  = stride_k == warp_size ? 0 : DKQ/2 - (DKQ/2) % (2*stride_k);
        const int k0_stop   =                             DKQ/2 - (DKQ/2) % (1*stride_k);
        const int stride_jc = warp_size / stride_k;

        if (k0_start == k0_stop) {
            continue;
        }

#pragma unroll
        for (int jc0 = 0; jc0 < ncols; jc0 += nwarps*stride_jc) {
            const int jc = jc0 + threadIdx.y*stride_jc + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

            if (jc0 + nwarps*stride_jc > ncols && jc >= ncols) {
                break;
            }

            const int j = query_layout::token(jc);
            const int c = query_layout::head(jc);

            if ((ncols1 == 1 || jt*query_layout::token_step + j < int(ne01.z)) && (ncols2 == 1 || zt_gqa*ncols2 + c < gqa_ratio)) {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const float2 tmp = Q_f2[(jt*query_layout::token_step + j)*stride_Q1 + c*stride_Q2 + k];
                    const half2 q_value = scale_h2 * make_half2(tmp.x, tmp.y);
                    tile_Q[jc*stride_tile_Q + k] = q_value;
                    if constexpr (is_sj_kvarn && skip_masked_body) {
                        q_is_finite &= isfinite(__low2float(q_value)) && isfinite(__high2float(q_value));
                    }
                }
            } else {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    tile_Q[jc*stride_tile_Q + k] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    if constexpr (is_sj_kvarn && skip_masked_body) {
        q_is_finite = !__syncthreads_or(!q_is_finite);
    } else {
        __syncthreads();
    }

    if (Q_in_reg) {
        const int j0 = (threadIdx.y / np) * cols_per_warp;

#pragma unroll
        for (int k0 = 0; k0 < DKQ/2; k0 += T_B_KQ::J) {
            load_ldmatrix(Q_B[k0/T_B_KQ::J], tile_Q + j0*stride_tile_Q + k0, stride_tile_Q);
        }
    }

    __syncthreads();

    int kb0 = kb0_start;

    // [ROUNDFIX] dead-tile skip (GGML_CUDA_FA_SKIP_DEAD): a KV tile whose mask is -inf for every query row adds
    // exactly nothing (KQ_max unchanged, scale expf(0) = 1, rowsum + 0, VKQ + 0*V), so it is left out without
    // changing any bit of the result. The stream-K partition is unchanged; the last tile of the range always runs.
    constexpr bool can_skip_dead = is_turbo_kv && !use_sparse && !early_v && nstages <= 1;
    auto tile_live = [&](const int kb) -> bool {
        return (live_bits[kb >> 5] >> (kb & 31)) & 1u;
    };
    auto next_tile = [&](int kb) -> int {
        ++kb;
        if constexpr (can_skip_dead) {
            if (live_bits) {
                while (kb < kb0_stop - 1 && !tile_live(kb)) {
                    ++kb;
                }
            }
        }
        return kb;
    };
    if constexpr (can_skip_dead) {
        if (live_bits && kb0 < kb0_stop - 1 && !tile_live(kb0)) {
            kb0 = next_tile(kb0);
        }
    }

    // [TILEROT] port of upstream #32407 (GGML_CUDA_FA_KVROT=1, multi-stage f16 path only): the kernel hands in a rotated
    // range [kb0_start, kb0_stop) that may run past iter_k; tiles >= iter_k wrap to 0 and tiles >= kb0_max (fully masked)
    // are skipped. Each tile's math is unchanged; only the order of tiles (and which block reads which tile) changes.
    constexpr bool rotate = tile_rot && nstages > 1 && !use_sparse && !use_kv_rows && !compact_q5g6 && !early_v;
    int nkb_rot = 0;
    if constexpr (rotate) {
        nkb_rot = ggml_fa_tilerot_count(kb0_start, kb0_stop, kb0_max, (ne11 + nbatch_fa - 1) / nbatch_fa, &kb0);
    }

    // For !has_kv_rows without KV_max clamping, kb0_start < kb0_stop holds unconditionally.
    // When KV_max clamps kb0_stop <= kb0_start (e.g., compact SJ-KVaRN or sparse KV_max), skip dead tiles
    // and emit an empty partial (KQ_max = -FLT_MAX/2, KQ_rowsum = 0, VKQ_C = 0) instead of reading past KV_max.
    if (rotate ? nkb_rot > 0 : kb0 < kb0_stop) {
        if constexpr (nstages > 1) {
            static_assert(!use_sparse, "sparse gather not implemented for multi-stage loading");
            static_assert(nbatch_K2 == DKQ/2, "batching not implemented for multi-stage pipeline");
            constexpr bool use_cp_async = true;
            constexpr bool oob_check    = false;
            constexpr int  k_VKQ_sup    = nbatch_fa;
            int32_t * const tile_idx_0 = has_kv_rows ? tile_idx_base + (kb0 & 1) * nbatch_fa : nullptr;
            if constexpr (has_kv_rows) {
                flash_attn_ext_kvrows_load_indices<nwarps, nbatch_fa>(tile_idx_0, indices, kb0 * nbatch_fa, ne11);
                __syncthreads();
            }
            if (mask_h) {
                flash_attn_ext_f16_load_mask<query_layout::mask_rows, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                    (mask_h, tile_mask, stride_mask, kb0*nbatch_fa, k_VKQ_sup, jt*query_layout::token_step, ne01, nullptr);
            }
            flash_attn_ext_f16_load_tile<stride_tile_K, swz, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (K_h2, tile_K, nbatch_K2, stride_K, kb0*nbatch_fa, k_VKQ_sup, use_sparse ? indices : tile_idx_0);
        }

        if constexpr (turbo_stage) {
            constexpr int nthreads_turbo = nwarps * warp_size;
            int32_t * const tile_idx_0 = has_kv_rows ? tile_idx_base + (kb0 & 1) * nbatch_fa : nullptr;
            if constexpr (has_kv_rows) {
                flash_attn_ext_kvrows_load_indices<nwarps, nbatch_fa>(tile_idx_0, indices, kb0 * nbatch_fa, ne11);
                __syncthreads();
                flash_attn_ext_turbo_stage_issue_rows<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>(), true>
                    (ggml_cuda_cvta_generic_to_shared(raw_K), raw_K, (const char *) K_h2, stride_K, tile_idx_0);
                if constexpr (turbo_stage_v) {
                    constexpr int v_bytes = nbatch_fa * ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>();
                    char * first_V = raw_V + (early_v ? (kb0 & 1) * v_bytes : 0);
                    flash_attn_ext_turbo_stage_issue_rows<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>(), true>
                        (ggml_cuda_cvta_generic_to_shared(first_V), first_V, (const char *) V_h2, stride_V, tile_idx_0);
                }
            } else {
                flash_attn_ext_turbo_stage_issue<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>(), true>
                    (ggml_cuda_cvta_generic_to_shared(raw_K), (const char *) K_h2 + int64_t(kb0) * nbatch_fa * stride_K, stride_K);
                if constexpr (turbo_stage_v) {
                    constexpr int v_bytes = nbatch_fa * ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>();
                    // Stream-K segments can start at an odd KV tile.
                    char * first_V = raw_V + (early_v ? (kb0 & 1) * v_bytes : 0);
                    flash_attn_ext_turbo_stage_issue<nthreads_turbo, nbatch_fa, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>(), true>
                        (ggml_cuda_cvta_generic_to_shared(first_V), (const char *) V_h2 + int64_t(kb0) * nbatch_fa * stride_V, stride_V);
                }
            }
        }

        if constexpr (rotate) {
            constexpr bool oob_check = false;
            constexpr int  k_VKQ_sup = nbatch_fa;
            for (int ikb = 1; ikb < nkb_rot; ++ikb) {
                const int kb_next = ggml_fa_tilerot_next(kb0, kb0_max);
                constexpr bool last_iter = false;
                flash_attn_ext_f16_iter
                    <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                     T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows>
                    (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                     ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                     KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, raw_K, raw_V, kv, q_is_finite, kb_next, tile_idx_base, ne11);
                kb0 = kb_next;
            }
            constexpr bool last_iter = true;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, raw_K, raw_V, kv, q_is_finite, -1, tile_idx_base, ne11);
        } else if constexpr (ncols2 == 1 || use_sparse) {
            constexpr bool oob_check = true;
            for (int kb_next; kb0 < kb0_stop-1; kb0 = kb_next) {
                kb_next = next_tile(kb0);
                constexpr bool last_iter = false;
                constexpr int  k_VKQ_sup = nbatch_fa;
                flash_attn_ext_f16_iter
                    <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                     T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows>
                    (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                     ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                     KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, raw_K, raw_V, kv, q_is_finite, kb_next, tile_idx_base, ne11);
            }
            constexpr bool last_iter = true;
            const     int  k_VKQ_sup = min(nbatch_fa, ne11 - kb0*nbatch_fa);
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                  T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, raw_K, raw_V, kv, q_is_finite, -1, tile_idx_base, ne11);
        } else {
            constexpr bool oob_check = false;
            for (int kb_next; kb0 < kb0_stop-1; kb0 = kb_next) {
                kb_next = next_tile(kb0);
                constexpr bool last_iter = false;
                constexpr int  k_VKQ_sup = nbatch_fa;
                flash_attn_ext_f16_iter
                    <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                     T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows>
                    (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                     ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                     KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, raw_K, raw_V, kv, q_is_finite, kb_next, tile_idx_base, ne11);
            }
            constexpr bool last_iter = true;
            constexpr int  k_VKQ_sup = nbatch_fa;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, raw_K, raw_V, kv, q_is_finite, -1, tile_idx_base, ne11);
        }

        if constexpr (early_v) {
            // Drain raw staging before the combine area reuses shared memory.
            cp_async_wait_all();
            __syncthreads();
        }
    } else {
        constexpr int n_vkq = int(sizeof(VKQ_C) / sizeof(VKQ_C[0]));
#pragma unroll
        for (int i = 0; i < n_vkq; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
                    VKQ_C[i].x[l] = make_half2(0.0f, 0.0f);
                } else {
                    VKQ_C[i].x[l] = 0.0f;
                }
            }
        }
    }

    // With multi-stage loading there is no __syncthreads at the end of the iter,
    //     there can be a race condition on shared memory access for combining/writing back results.
    if constexpr (nstages > 1 && nwarps*cols_per_warp > nbatch_fa) {
        __syncthreads();
    }

    // Finally, sum up partial KQ rowsums.
    {
#if defined(TURING_MMA_AVAILABLE)
        // The partial sums are spread across 8/4 threads.
        constexpr int offset_first = cols_per_warp == 8 ? 16 : 2;
        constexpr int offset_last  = cols_per_warp == 8 ?  4 : 1;
#elif defined(AMD_MFMA_AVAILABLE)
        // The partial sums are spread across 4 threads (wavefront64, 16 cols).
        constexpr int offset_first = 32;
        constexpr int offset_last  = 16;
#elif defined(AMD_WMMA_AVAILABLE)
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 16;
        constexpr int offset_last  = 16;
#else // Volta
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 2;
        constexpr int offset_last  = 2;
#endif // defined(TURING_MMA_AVAILABLE)
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_rowsum[col] += __shfl_xor_sync(0xFFFFFFFF, KQ_rowsum[col], offset, warp_size);
            }
        }
    }

    // If attention sinks are used, potentially re-scale if KQ_max is small.
    // Also add the sink as a value to KQ_rowsum, this is done after synchronization of KQ_rowsum
    //     so it's being done unconditionally for every thread.
    if (!is_fixup && (np == 1 || threadIdx.y % np == 0) && sinks_f) {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const int jc = (threadIdx.y/np)*cols_per_warp + (cols_per_warp == 8 ? T_C_KQ::get_j(col) : T_C_KQ::get_i(2*col));
            const int c = query_layout::head(jc);
            const float sink = early_v && zt_gqa*ncols2 + c >= gqa_ratio ? -INFINITY : sinks_f[c];

            const float KQ_max_new = fmaxf(KQ_max[col], sink);
            const float KQ_max_diff = KQ_max[col] - KQ_max_new;
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new;

            *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

            const float KQ_max_add = expf(sink - KQ_max_new);
            KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_max_add;
        }

#if defined(TURING_MMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>) {
            // [VACC32] FP32 value sums: thread column as for KQ_C (8 columns: l%2, 16: (l/2)%2)
#pragma unroll
            for (int i = 0; i < DV/16; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[(cols_per_warp == 8 ? l : l/2) % cols_per_thread];
                }
            }
        } else if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                    }
                }
            }
        }
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
            for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[0];
                }
            }
        }
#else // Volta
        const int col = (threadIdx.x / 2) % 2;
        const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
        for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        }
#endif // defined(TURING_MMA_AVAILABLE)
    }

    // Combine VKQ accumulator values if np > 1.
    // It's also faster to do small writes to shared memory, then large write to VRAM than to do small writes to VRAM.
    // So also write VKQ accumulators to shared memory in column-major format if np == 1.

    constexpr int tile_stride = nbatch_combine + 4;
    static_assert((DV/2) % nbatch_combine == 0, "bad nbatch_combine");

    // [VACC32] the sums go through shared memory as FP16: divide them by the row sum first (every weight sum is at most
    // the row sum, so the quotient is no larger than the largest value) and multiply back when they are read
    float VKQ_div[cols_per_thread];
    if constexpr (vacc32) {
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            VKQ_div[col] = 1.0f/fmaxf(KQ_rowsum[col], 1.0f);
        }
    }

    if constexpr (cols_per_warp == 8) {
        const int jc_cwmo = (threadIdx.x % (2*T_C_VKQ_def::J)) / T_C_VKQ_def::J; // jc combine write meta offset
        const int jc_cwm = threadIdx.y*(2*T_C_VKQ_def::J) + 2*T_C_VKQ_def::get_j(-1) + jc_cwmo; // jc combine write meta
        const float2 KQ_cmr = make_float2(KQ_max[jc_cwmo], KQ_rowsum[jc_cwmo]); // KQ combine max rowsum

        if constexpr (swz) {
            __syncthreads();
        }

        if (((!needs_fixup && !is_fixup) || np > 1 || vacc32) && threadIdx.x < 2*T_C_VKQ_def::J) {
            // Use the 16 bytes of padding in each row to store the meta data: KQ max, KQ rowsum, KQ max scale.
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();

        if (np == 1) {
            // No combination is needed, the meta data can be directly written from registers to VRAM.
            if (needs_fixup && threadIdx.x < T_B_KQ::I) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
            if (is_fixup && threadIdx.x < T_B_KQ::I) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
        }
    } else {
        // jc_cwm = jc combine write meta
        // KQ_cmr = KQ combine max rowsum
        // Use the 16 bytes of padding in each Q column to store the meta data: KQ max, KQ rowsum, KQ max scale.
#if defined(TURING_MMA_AVAILABLE)
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ_def::get_i(threadIdx.x % 4);
        const float2 KQ_cmr = make_float2(KQ_max[threadIdx.x % cols_per_thread], KQ_rowsum[threadIdx.x % cols_per_thread]);
        const bool thread_should_write = threadIdx.x % 4 < cols_per_thread;
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ::get_i(0);
        const float2 KQ_cmr = make_float2(KQ_max[0], KQ_rowsum[0]);
        const bool thread_should_write = threadIdx.x / 16 < cols_per_thread;
#else // Volta
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_KQ::get_i(threadIdx.x & 2);
        const float2 KQ_cmr = make_float2(KQ_max[(threadIdx.x & 2) / 2], KQ_rowsum[(threadIdx.x & 2) / 2]);
        const bool thread_should_write = T_C_KQ::J == 8 || T_C_KQ::get_j(threadIdx.x & 2) < 8;
#endif // defined(TURING_MMA_AVAILABLE)

        if constexpr (swz) {
            __syncthreads();
        }

        if (((!needs_fixup && !is_fixup) || np > 1 || vacc32) && thread_should_write) {
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();

        if (np == 1) {
            // No combination is needed, the meta data can be directly written from registers to VRAM.
            if (needs_fixup && thread_should_write) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
            if (is_fixup && thread_should_write) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
        }
    }

    if (np > 1) {
        constexpr int nmeta = np*cols_per_warp >= warp_size ? np*cols_per_warp/warp_size : 1;

        float KQ_cmn;
        float KQ_cms[nmeta];
        float KQ_crs;

        const int jc_meta = threadIdx.y*cols_per_warp + (np*cols_per_warp < warp_size ? threadIdx.x % (np*cols_per_warp) : threadIdx.x);
        float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta*(tile_stride/2) + nbatch_combine/2;

        if (threadIdx.y % np == 0) {
            // Combine the meta data for parallel warps via shared memory.
            float2 meta[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                meta[imeta] = meta_ptr[imeta * warp_size * tile_stride/2];
            }

            KQ_cmn = meta[0].x; // KQ combine max new, max between all parallel warps.
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_cmn = fmaxf(KQ_cmn, meta[imeta].x);
            }
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < warp_size) {
                    KQ_cmn = fmaxf(KQ_cmn, __shfl_xor_sync(0xFFFFFFFF, KQ_cmn, offset, warp_size));
                }
            }

#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                KQ_cms[imeta] = expf(meta[imeta].x - KQ_cmn);
            }

            KQ_crs = KQ_cms[0]*meta[0].y; // KQ combine rowsum, scaled sum of all parallel warps.
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_crs += KQ_cms[imeta]*meta[imeta].y;
            }
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < warp_size) {
                    KQ_crs += __shfl_xor_sync(0xFFFFFFFF, KQ_crs, offset, warp_size);
                }
            }

            if constexpr (vacc32) {
                // the reader multiplies the sums of each warp by this factor: undo VKQ_div as well
#pragma unroll
                for (int imeta = 0; imeta < nmeta; ++imeta) {
                    KQ_cms[imeta] *= fmaxf(meta[imeta].y, 1.0f);
                }
            }
        }

        __syncthreads();

        if (threadIdx.y % np == 0) {
            // Write back combined meta data:
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                if (np*cols_per_warp >= warp_size || threadIdx.x < np*cols_per_warp) {
                    // Combined KQ max scale + rowsum.
                    meta_ptr[imeta * warp_size * tile_stride/2] = make_float2(KQ_cms[imeta], KQ_crs);
                    if constexpr (output_partial) {
                        // Partial outputs are scaled to the combined max KQ_cmn, so the exported
                        // meta must carry KQ_cmn (not the per-warp scale). Second free float2 of the row padding.
                        meta_ptr[imeta * warp_size * tile_stride/2 + 1] = make_float2(KQ_cmn, KQ_crs);
                    }
                }
            }

            // Combined KQ max + rowsum.
            static_assert(cols_per_warp <= warp_size);
            if (needs_fixup && (cols_per_warp == warp_size || threadIdx.x < cols_per_warp)) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[(threadIdx.y/np)*cols_per_warp + threadIdx.x] = make_float2(KQ_cmn, KQ_crs);
            }
            if (is_fixup && (cols_per_warp == warp_size || threadIdx.x < cols_per_warp)) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[(threadIdx.y/np)*cols_per_warp + threadIdx.x] = make_float2(KQ_cmn, KQ_crs);
            }
        }
    }

#pragma unroll
    for (int k00 = 0; k00 < DV/2; k00 += nbatch_combine) {
        if constexpr (cols_per_warp == 8 && std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>) {
            // [VACC32] 16 (D) x 8 (query) FP32 tiles, written transposed as FP16
            half * tile_Q_h = (half *) tile_Q;
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += 8) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    const int j = threadIdx.y*cols_per_warp + T_C_VKQ::get_j(l);
                    const int k = 2*k1 + T_C_VKQ::get_i(l);

                    tile_Q_h[j*(2*tile_stride) + k] = VKQ_C[(k00 + k1)/8].x[l]*(vacc32 ? VKQ_div[l % cols_per_thread] : 1.0f);
                }
            }
        } else if constexpr (cols_per_warp == 8) {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>, "bad VKQ type");
            const int jc_cwd = threadIdx.y*T_B_KQ::I + T_B_KQ::get_i(-1); // jc combine write data
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
                const T_B_KQ B = get_transposed(VKQ_C[(k00 + k1)/T_B_KQ::J]); // Conversion of C to B matrix puts it in column-major format.

#pragma unroll
                for (int l = 0; l < T_B_KQ::ne; ++l) {
                    const int k = k1 + T_B_KQ::get_j(l);

                    tile_Q[jc_cwd*tile_stride + k] = B.x[l];
                }
            }
        } else {
            const int j0 = threadIdx.y*cols_per_warp;
            if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
                if constexpr (T_C_VKQ::dl == DATA_LAYOUT_I_MAJOR) {
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
                        for (int l = 0; l < T_C_VKQ::ne; ++l) {
                            const int j = j0 + T_C_VKQ::get_i(l);
                            const int k = k1 + T_C_VKQ::get_j(l);

                            tile_Q[j*tile_stride + k] = VKQ_C[(k00 + k1)/T_C_VKQ::J].x[l];
                        }
                    }
                } else {
                    static_assert(T_C_VKQ::dl == DATA_LAYOUT_I_MAJOR_SCRAMBLED, "bad T_C_VKQ data layout");
                    using T_C_VKQ_us = tile<T_C_VKQ::I, T_C_VKQ::J, half2, DATA_LAYOUT_I_MAJOR>; // us == unscrambled
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
                        const T_C_VKQ_us VKQ_C_us = unscramble(VKQ_C[(k00 + k1)/T_C_VKQ::J]);
#pragma unroll
                        for (int l = 0; l < T_C_VKQ_us::ne; ++l) {
                            const int j = j0 + T_C_VKQ_us::get_i(l);
                            const int k = k1 + T_C_VKQ_us::get_j(l);

                            tile_Q[j*tile_stride + k] = VKQ_C_us.x[l];
                        }
                    }
                }
            } else {
                static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
                half * tile_Q_h = (half *) tile_Q;
#pragma unroll
                for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J/2) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        const int j = j0 + T_C_VKQ::get_i(l);
                        const int k = 2*k1 + T_C_VKQ::get_j(l);

                        tile_Q_h[j*(2*tile_stride) + k] = VKQ_C[(k00 + k1)/(T_C_VKQ::J/2)].x[l]*(vacc32 ? VKQ_div[(l/2) % cols_per_thread] : 1.0f);
                    }
                }
            }
        }

        __syncthreads();

        if (np == 1 || threadIdx.y % np == 0) {
            // The first 2*2*gridDim.x*ncols floats in dstk_fixup are for storing max. values and row sums.
            // The values after that are for the partial results of the individual blocks.
            float2 * dstk_fixup_data = dstk_fixup + gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2));

#pragma unroll
            for (int stride_k : {warp_size, warp_size/2, warp_size/4, warp_size/8}) {
                const int k0_start  = stride_k == warp_size ? 0 : nbatch_combine - nbatch_combine % (2*stride_k);
                const int k0_stop   =                             nbatch_combine - nbatch_combine % (1*stride_k);
                const int stride_jc = warp_size / stride_k;

                if (k0_start == k0_stop) {
                    continue;
                }

#pragma unroll
                for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += (nwarps/np)*stride_jc) {
                    const int jc_dst = jc0_dst + (threadIdx.y/np)*stride_jc + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                    if (jc0_dst + (nwarps/np)*stride_jc > ncols && jc_dst >= ncols) {
                        break;
                    }

                    const int jc_tile_K = (jc_dst/cols_per_warp)*(np*cols_per_warp) + jc_dst % cols_per_warp;

                    const int j_dst = query_layout::token(jc_dst);
                    const int c_dst = query_layout::head(jc_dst);

                    if (!is_fixup && ((ncols1 > 1 && jt*query_layout::token_step + j_dst >= int(ne01.z)) || (ncols2 > 1 && zt_gqa*ncols2 + c_dst >= gqa_ratio))) {
                        continue;
                    }

                    const float * meta_j = (const float *) tile_Q + jc_tile_K*tile_stride + nbatch_combine;
#pragma unroll
                    for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                        const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                        float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                        for (int ip = 0; ip < np; ++ip) {
                            const float KQ_crs = np == 1 ? (vacc32 ? fmaxf(meta_j[1], 1.0f) : 1.0f) : meta_j[ip*cols_per_warp * tile_stride + 0];
                            const float2 dstk_val_add = __half22float2(tile_Q[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);
                            dstk_val.x += dstk_val_add.x*KQ_crs;
                            dstk_val.y += dstk_val_add.y*KQ_crs;
                        }

                        if constexpr (!output_partial) {
                            if (!needs_fixup && !is_fixup) {
                                const float KQ_rowsum_j = meta_j[1];
                                if (KQ_rowsum_j == 0.0f) {
                                    dstk_val.x = 0.0f;
                                    dstk_val.y = 0.0f;
                                } else {
                                    dstk_val.x /= KQ_rowsum_j;
                                    dstk_val.y /= KQ_rowsum_j;
                                }
                            }
                        } else if (k00 == 0 && k == 0) {
                            const int row = (jt*ncols1 + j_dst)*ne02 + c_dst;
                            dstk_fixup[row] = make_float2(np == 1 ? meta_j[0] : meta_j[2], meta_j[1]);
                        }

                        if (is_fixup) {
                            dstk_fixup_data[jc_dst*(DV/2) + k00 + k] = dstk_val;
                        } else {
                            dstk[((jt*query_layout::token_step + j_dst)*ne02 + c_dst)*(DV/2) + k00 + k] = dstk_val;
                        }
                    }
                }
            }
        }
        if (np > 1 || nbatch_combine != DKQ/2) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dstk_fixup,
        scale, slope, logit_softcap, ne01, ne02, gqa_ratio,
        stride_Q1, stride_Q2, stride_K, stride_V, stride_mask,
        jt, kb0_start, kb0_stop, kv, live_bits, kb0_max);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

static constexpr __host__ __device__ bool ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(
        const int DKQ, const int DV, const int ncols1, const int ncols2) {
    return (DKQ == 512 && DV == 512 && ncols1 == 1 && ncols2 == 8) ||
           (DKQ == 576 && DV == 512 && ncols1 == 1 && ncols2 == 16) ||
           (DKQ == 256 && DV == 256 && ncols1 == 1 && ncols2 == 8) ||
           (DKQ == 256 && DV == 256 && ncols1 == 8 && ncols2 == 8) ||
           // [G16] GQA-12 prefill tiles: all heads of 4 (or 2) queries in one tile, K/V gathered once per KV head
           (DKQ == 256 && DV == 256 && (ncols1 == 4 || ncols1 == 2) && ncols2 == 16);
}

// [G16] GGML_CUDA_FA_SPARSE_G16=4|2: route sparse 256/256 attention with 8 < gqa <= 16 to the (4,16) or (2,16) tile
// instead of two (8,8) head groups. Unset = 4; 0 or other values keep the original routing.
static inline int ggml_cuda_fa_sparse_g16() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_FA_SPARSE_G16");
        const int v = env ? atoi(env) : 4;
        return (v == 2 || v == 4) ? v : 0;
    }();
    return value;
}

// [G16MINQ] the G16 tiles only pay for prompt-sized batches; a 5-8 row check step ran 8% slower with them.
// GGML_CUDA_FA_SPARSE_G16_MINQ=<n> (default 32): fewest query rows that may take the G16 tile. 5 = the old gate.
static inline int ggml_cuda_fa_sparse_g16_minq() {
    static const int value = [] {
        const char * env = getenv("GGML_CUDA_FA_SPARSE_G16_MINQ");
        const int v = env ? atoi(env) : 32;
        return v >= 5 ? v : 32;
    }();
    return value;
}

// [G16] one stderr line per call site the first time the G16 tile is taken (shows the gate and arms really ran it)
static inline void ggml_cuda_fa_sparse_g16_note(const char * site, const int g16) {
    static bool noted = false;
    if (!noted) {
        noted = true;
        fprintf(stderr, "[G16] %s: sparse tile (%d,16)\n", site, g16);
    }
}

template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool V_is_K_view, bool use_sparse,
    ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool output_partial = false,
    bool preserve_cand = ggml_cuda_fattn_mma_cand_pair(type_K, type_V), bool compact_q5g6 = false, bool early_v = false, bool skip_masked_body = false, bool use_kv_rows = false,
    bool tile_rot = false, bool vacc32 = false>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads<preserve_cand>(DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy<preserve_cand>(DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_ext_f16(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        const int  * KV_rows_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const char    * __restrict__ sj_kvarn_body,
        const int32_t * __restrict__ sj_kvarn_desc) {
    using query_layout = ggml_fattn_query_layout<ncols1, ncols2, compact_q5g6>;

    ggml_cuda_pdl_sync(); // TODO optimize placement
#if defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
    const char * GGML_CUDA_RESTRICT Q              = Q_ptr;
    const char * GGML_CUDA_RESTRICT K              = K_ptr;
    const char * GGML_CUDA_RESTRICT V              = V_ptr;
    const char * GGML_CUDA_RESTRICT mask           = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks          = sinks_ptr;
    // sparse: one index list per (sequence, query tile), the live count of each list follows the lists
    const int  * GGML_CUDA_RESTRICT sparse_indices = use_sparse ? KV_max_ptr : nullptr;
    const int  * GGML_CUDA_RESTRICT KV_max         = KV_max_ptr;
    float      * GGML_CUDA_RESTRICT dst            = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta       = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:
    if (use_logit_softcap && !(DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        NO_DEVICE_CODE;
        return;
    }
    if (DKQ == 192 && ncols2 != 8 && ncols2 != 16) {
        NO_DEVICE_CODE;
        return;
    }

    if (!ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2) && use_sparse) {
        NO_DEVICE_CODE;
        return;
    }
#ifdef VOLTA_MMA_AVAILABLE
    if (ncols1*ncols2 < 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // VOLTA_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    if (ncols1*ncols2 > 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_TURING

#if defined(AMD_WMMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || ncols2 == 1 || DKQ > 256) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_WMMA_AVAILABLE)

#if defined(AMD_MFMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || (DKQ > 256 && ncols1*ncols2 < 32 && !use_sparse)) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_MFMA_AVAILABLE)

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa_t<type_K, preserve_cand>(DKQ, DV, ncols);
    constexpr int nthreads  = ggml_cuda_fattn_mma_get_nthreads<preserve_cand>(DKQ, DV, ncols);
    constexpr int nwarps    = nthreads / warp_size;

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.

    // For turbo4 KV the kernel receives RAW quantized bytes (need_f16_K/V = false in the
    // launcher), so stride_K/stride_V must be the true byte pitch nb11/nb21 — the turbo
    // load tile does sizeof(block_turbo4_0)-driven pointer math off these byte strides.
    // For f16/q8 (the default), keep the existing half2-element pitch byte-identical.
    constexpr bool is_sj_kvarn    = type_K == GGML_TYPE_I8; // SJ-KVaRN: K/V pointers are the f16 ring tensors, body records separate
    constexpr bool is_turbo_kv = !is_sj_kvarn && (type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16);
    const int stride_Q1   = nb01 / sizeof(float2);
    const int stride_Q2   = nb02 / sizeof(float2);
    const int stride_K    = is_turbo_kv ? nb11 : nb11 / sizeof(half2);
    // INT_MIN marks contiguous I64 prefixes; an odd byte stride marks I32 packed words.
    const int stride_mask = nb31 == INT_MIN ? INT_MIN : (nb31 & 1) ? -(nb31 >> 2) : nb31 / int(sizeof(half));

    const int stride_V = V_is_K_view ? stride_K : (is_turbo_kv ? nb21 : nb21 / sizeof(half2));

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j = query_layout::query_tiles(ne01.z);
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    if (use_sparse) {
        KV_max = KV_max_ptr + int64_t(iter_j)*ne33*ne11;
    }

    // [ROUNDFIX] compressed-KV kernels get the per-tile live bits through the (otherwise unused) SJ-KVaRN descriptor slot;
    // when use_kv_rows (and !is_sj_kvarn && !use_sparse), that slot instead holds optional kv_rows_counts (src[8]).
    const uint32_t * live_bits_all = nullptr;
    if constexpr (is_turbo_kv && !use_sparse && !early_v && !use_kv_rows) {
        live_bits_all = (const uint32_t *) sj_kvarn_desc;
    }
    constexpr bool has_kv_rows_k = use_kv_rows && !is_sj_kvarn && !use_sparse;
    const int32_t * kv_counts_ptr = has_kv_rows_k ? sj_kvarn_desc : nullptr;
    const int live_words = (iter_k + 31) / 32;

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;

    // If the seams of 2 CUDA blocks fall within an output tile their results need to be combined.
    // For this we need to track both the block that starts the tile (needs_fixup) and the block that finishes the tile (is_fixup).
    // In the most general case >2 seams can fall into the same tile.

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    // [TILEROT] port of upstream #32407 (GGML_CUDA_FA_KVROT=1): rotate the K/V tile order so that kbc reads K/V tile
    // (kbc - kbc_tile) % iter_k instead of kbc % iter_k, kbc_tile = start of the CUDA block that started the output tile.
    // Concurrent stream-K blocks then read the same K/V tiles at the same time and can share them in L2. Multi-stage
    // (cp.async) f16 loading only: upstream measured a loss with single-stage loading. With rotation KV_max does not cut
    // kb0_stop; process_tile skips the fully masked tiles >= kb0_max instead.
    constexpr bool rotate = tile_rot && !is_sj_kvarn && !is_turbo_kv && !use_sparse && !use_kv_rows && !compact_q5g6 && !early_v &&
        ggml_cuda_fattn_mma_get_nstages<preserve_cand>(DKQ, DV, ncols1, ncols2, use_sparse) > 1;
    const int kbc0     = kbc;
    int       kbc_tile = kbc;
    if (rotate && kb0_start != 0) {
        // the CUDA block that holds the first kbc of this tile (inverse of the kbc formula above)
        kbc_tile = ggml_fa_tilerot_block_start(int64_t(kbc) - kb0_start, int64_t(iter_k)*iter_j*iter_z_gqa*ne12*ne03, gridDim.x);
    }

    while (kbc < kbc_stop && kb0_stop == iter_k) {
        // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
        const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
        const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
        const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
        const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

        const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

        const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
        const half2  * K_h2   = (const half2  *) (K + nb13*sequence + nb12*z_KV);
        const half   * mask_h = !mask ? nullptr :
            (const half *) (mask + nb33*(sequence % ne33) + (int64_t) nb32*(zt_Q % ne32));
        float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);
        float2 * dst_meta_tile = output_partial ?
            dst_meta + sequence*ne01.z*ne02 + zt_Q : dst_meta;

        const half2 * V_h2 = V_is_K_view ? K_h2 : (const half2 *) (V + nb23*sequence + nb22*z_KV);
        const float * sinks_f = sinks ? (const float *) sinks + zt_Q : nullptr;
        const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 :
                                  has_kv_rows_k ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

        const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

        fattn_sj_kvarn_ctx kv = {};
        if constexpr (is_sj_kvarn) {
            kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, DKQ, 4, 4, nb12, nb22);
        }

        const int n_valid_rows = (has_kv_rows_k && kv_counts_ptr) ? max(0, min(ne11, kv_counts_ptr[sequence])) : ne11;
        if (use_sparse) {
            kb0_stop = min(kb0_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
        } else if (has_kv_rows_k && kv_counts_ptr) {
            kb0_stop = min(kb0_stop, (n_valid_rows + nbatch_fa - 1) / nbatch_fa);
        } else if (KV_max && !rotate) {
            kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
        }
        const int kb0_max = rotate && KV_max ? KV_max[sequence*iter_j + jt] / nbatch_fa : iter_k;
        const int kb0_rot = rotate ? (kbc - kbc_tile) % iter_k : kb0_start;
        constexpr bool is_fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        if (kb0_start == 0) {
            constexpr bool needs_fixup = false; // CUDA block is working on an entire tile.
            flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, type_K, type_V, output_partial, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows, tile_rot, vacc32>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta_tile, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, n_valid_rows, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa,
                 kb0_rot, kb0_rot + kb0_stop - kb0_start, kv,
                 live_bits_all ? live_bits_all + int64_t((sequence % ne33)*iter_j + jt)*live_words : nullptr, kb0_max);
        } else {
            constexpr bool needs_fixup = true; // CUDA block is missing the beginning of a tile.
            flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, type_K, type_V, output_partial, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows, tile_rot, vacc32>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta_tile, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, n_valid_rows, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa,
                 kb0_rot, kb0_rot + kb0_stop - kb0_start, kv,
                 live_bits_all ? live_bits_all + int64_t((sequence % ne33)*iter_j + jt)*live_words : nullptr, kb0_max);
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;
        kbc_tile = kbc0;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }

    if (kbc >= kbc_stop) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index.
    const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
    const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
    const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
    const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
    const half2  * K_h2   = (const half2  *) (K + nb13*sequence + nb12*z_KV);
    const half   * mask_h = !mask ? nullptr :
        (const half *) (mask + nb33*(sequence % ne33) + (int64_t) nb32*(zt_Q % ne32));
    float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);
    float2 * dst_meta_tile = output_partial ?
        dst_meta + sequence*ne01.z*ne02 + zt_Q : dst_meta;

    const half2 * V_h2 = V_is_K_view ? K_h2 : (const half2 *) (V + nb23*sequence + nb22*z_KV);
    const float * sinks_f = sinks ? (const float *) sinks + zt_Q : nullptr;
    const int32_t * indices = use_sparse ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 :
                              has_kv_rows_k ? KV_rows_ptr + int64_t(sequence)*ne11 : nullptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

    fattn_sj_kvarn_ctx kv = {};
    if constexpr (is_sj_kvarn) {
        kv = fattn_sj_kvarn_make_ctx(sj_kvarn_body, sj_kvarn_desc, z_KV, DKQ, 4, 4, nb12, nb22);
    }

    const int n_valid_rows = (has_kv_rows_k && kv_counts_ptr) ? max(0, min(ne11, kv_counts_ptr[sequence])) : ne11;
    if (use_sparse) {
        kb0_stop = min(kb0_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
    } else if (has_kv_rows_k && kv_counts_ptr) {
        kb0_stop = min(kb0_stop, (n_valid_rows + nbatch_fa - 1) / nbatch_fa);
    } else if (KV_max && !rotate) {
        kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
    }
    const int kb0_max = rotate && KV_max ? KV_max[sequence*iter_j + jt] / nbatch_fa : iter_k;
    const int kb0_rot = rotate ? (kbc - kbc_tile) % iter_k : kb0_start;

    constexpr bool is_fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    constexpr bool needs_fixup = false;
    flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, use_sparse, needs_fixup, is_fixup, type_K, type_V, output_partial, preserve_cand, compact_q5g6, early_v, skip_masked_body, use_kv_rows, tile_rot, vacc32>
        (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta_tile, scale, slope, logit_softcap,
         ne01, ne02, gqa_ratio, n_valid_rows, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa,
         kb0_rot, kb0_rot + kb0_stop - kb0_start, kv,
         live_bits_all ? live_bits_all + int64_t((sequence % ne33)*iter_j + jt)*live_words : nullptr, kb0_max);
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, KV_rows_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33,
        sj_kvarn_body, sj_kvarn_desc);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2);

// fork: [TILEROT] Only the original FA node is eligible. Bounded prefill and SJ-KVaRN can both pass temporary f16 nodes here.
inline thread_local const ggml_tensor * ggml_cuda_fa_tilerot_root = nullptr;

static inline bool ggml_cuda_fa_tilerot_enabled() {
    static const bool on = [] {
        for (const char * name : { "GGML_CUDA_FA_KVROT", "GGML_CUDA_FA_TILEROT" }) {
            const char * env = getenv(name);
            if (env != nullptr && atoi(env) != 0) {
                return true;
            }
        }
        return false;
    }();
    return on;
}

// [VACC32] GGML_CUDA_FA_VACC32=1: the F16 K/V prompt kernel keeps its value sums V.P in FP32 instead of FP16
// (an FP16 sum over all keys drops small terms once it is large). 0 or unset: the FP16 kernel. The FP32 kernels are
// separate instantiations (fattn-mma-vacc32.cuh), NVIDIA Turing and newer, no logit softcap.
static inline bool ggml_cuda_fa_vacc32() {
    static const bool v = [] { const char * e = getenv("GGML_CUDA_FA_VACC32"); return e && atoi(e) != 0; }();
    return v;
}

static constexpr bool ggml_cuda_fattn_vacc32_shape(const int DKQ, const int DV, const int ncols, const bool output_partial) {
    return DKQ == DV && (DKQ == 64 || DKQ == 80 || DKQ == 96 || DKQ == 112 || DKQ == 128 || DKQ == 256) &&
        (!output_partial || (DKQ == 256 && ncols == 64));
}

template <int DKQ, int DV, int ncols1, int ncols2, bool output_partial>
fattn_kernel_t ggml_cuda_fattn_vacc32_kernel(bool use_sparse, bool use_kv_rows);

template <int DKQ, int DV, int ncols1, int ncols2, bool output_partial, bool preserve_cand = false>
static void ggml_cuda_flash_attn_ext_mma_f16_case_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        float * partial_dst, float2 * partial_meta) {
    const ggml_tensor * KQV = dst;
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    constexpr int ncols = ncols1 * ncols2;

    // [#39] The kernels below are instantiated with these K/V types (launch_fattn converts quantized K/V to f16 first),
    // so the host nbatch_fa reads the same typed helper as flash_attn_ext_f16<..., type_K, type_V> does on the device.
    constexpr ggml_type type_K = GGML_TYPE_F16;
    constexpr ggml_type type_V = GGML_TYPE_F16;

    const int  nthreads       = ggml_cuda_fattn_mma_get_nthreads<preserve_cand>      (DKQ, DV, ncols, cc);
    const int  nbatch_fa      = ggml_cuda_fattn_mma_get_nbatch_fa<preserve_cand>     (DKQ, DV, ncols, type_K, cc); // [#39] per K type
    const int  nbatch_K2      = ggml_cuda_fattn_mma_get_nbatch_K2<preserve_cand>     (DKQ, DV, ncols, cc);
    const int  nbatch_V2      = ggml_cuda_fattn_mma_get_nbatch_V2<preserve_cand>     (DKQ, DV, ncols, cc);
    const int  nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine<preserve_cand>(DKQ, DV, ncols, cc);
    const bool Q_in_reg       = ggml_cuda_fattn_mma_get_Q_in_reg<preserve_cand>      (DKQ, DV, ncols, cc);
    const int  nstages        = ggml_cuda_fattn_mma_get_nstages<preserve_cand>       (DKQ, DV, ncols1, ncols2, cc);

    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));
    const int warp_size_host = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nwarps         = nthreads / warp_size_host;

    constexpr bool V_is_K_view = DKQ == 576; // ggml_cuda_get_best_fattn_kernel sends a V of its own to the tile kernel

    // KV tile strides must match flash_attn_ext_f16_iter / _process_tile.
    const bool swizzled     = ggml_cuda_fattn_mma_get_swizzled<preserve_cand>(DKQ, DV, ncols1, ncols2, cc);
    const int stride_tile_K = ggml_cuda_fattn_mma_get_stride_tile(nbatch_K2, swizzled);
    const int stride_tile_V = V_is_K_view ? stride_tile_K : ggml_cuda_fattn_mma_get_stride_tile(nbatch_V2, swizzled);
    const size_t nbytes_shared_KV_1stage = nbatch_fa            * std::max(stride_tile_K,  stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_KV_2stage = nbatch_fa            *         (stride_tile_K + stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_Q         = ncols                * (DKQ/2 + 4)                             * sizeof(half2);
    const size_t nbytes_shared_mask      = ncols1               * (nbatch_fa/2 + 4)                       * sizeof(half2);
    const size_t nbytes_shared_combine   = nwarps*cols_per_warp * (nbatch_combine + 4)                    * sizeof(half2);

    const bool has_kv_rows = ggml_flash_attn_ext_get_kv_rows(dst) != nullptr;
    const size_t nbytes_shared_KV = nstages <= 1 ? nbytes_shared_KV_1stage : nbytes_shared_KV_2stage;
    const size_t nbytes_shared_total = ggml_cuda_fattn_mma_compute_smem_layout(
        Q_in_reg, nbytes_shared_Q, nbytes_shared_KV, nbytes_shared_mask, nbytes_shared_combine,
        false, 0, has_kv_rows, nbatch_fa).nbytes_total;
    const size_t nbytes_attr_kvrows = ggml_cuda_fattn_mma_compute_smem_layout(
        Q_in_reg, nbytes_shared_Q, nbytes_shared_KV, nbytes_shared_mask, nbytes_shared_combine,
        false, 0, true, nbatch_fa).nbytes_total;
    // raise the limit to the kv_rows size only when a kv_rows launch needs it (stock launches keep their own size)
    const size_t nbytes_attr = has_kv_rows ? nbytes_attr_kvrows : nbytes_shared_total;

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

#if defined(GGML_USE_HIP)
    using fattn_kernel_ptr_t = const void*;
#else
    using fattn_kernel_ptr_t = fattn_kernel_t;
#endif // defined(GGML_USE_HIP)
    auto raise_smem = [id, nbytes_attr](fattn_kernel_t fn, std::atomic<size_t> & raised) {
#if !defined(GGML_USE_MUSA)
        if (raised.load(std::memory_order_acquire) < nbytes_attr) {
            CUDA_CHECK(cudaFuncSetAttribute(reinterpret_cast<fattn_kernel_ptr_t>(fn), cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes_attr));
            raised.store(nbytes_attr, std::memory_order_release);
        }
#else
        GGML_UNUSED(fn); GGML_UNUSED(raised); GGML_UNUSED(id); GGML_UNUSED(nbytes_attr);
#endif
    };
    constexpr bool kv_rows_eligible = !output_partial && (DKQ == DV) &&
        (DKQ == 64 || DKQ == 80 || DKQ == 96 || DKQ == 112 || DKQ == 128 || DKQ == 256 || DKQ == 512);
    fattn_kernel_t fattn_kernel;
    bool use_sparse = false;
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
#if !defined(GGML_USE_MUSA)
        if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2)) {
            if (ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, ncols1, ncols2)) {
                constexpr bool use_sparse_kernel = true;
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
                use_sparse = true;
                static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                raise_smem(fattn_kernel, max_smem_raised[id]);
            } else if constexpr (kv_rows_eligible) {
                constexpr bool use_sparse_kernel = false;
                if (has_kv_rows) {
                    fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand, false, false, false, true>;
                    static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                    raise_smem(fattn_kernel, max_smem_raised[id]);
                } else {
                    fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
                    static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                    raise_smem(fattn_kernel, max_smem_raised[id]);
                }
            } else {
                constexpr bool use_sparse_kernel = false;
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
                static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                raise_smem(fattn_kernel, max_smem_raised[id]);
            }
        } else
#endif // !defined(GGML_USE_MUSA)
        {
            constexpr bool use_sparse_kernel = false;
            if constexpr (kv_rows_eligible) {
                if (has_kv_rows) {
                    fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand, false, false, false, true>;
                    static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                    raise_smem(fattn_kernel, max_smem_raised[id]);
                } else {
                    fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
                    static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                    raise_smem(fattn_kernel, max_smem_raised[id]);
                }
            } else {
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
                static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                raise_smem(fattn_kernel, max_smem_raised[id]);
            }
        }
    } else {
        constexpr bool use_logit_softcap = true;
        constexpr bool use_sparse_kernel = false;
        if constexpr (kv_rows_eligible && (DKQ == 128 || DKQ == 256 || DKQ == 512)) {
            if (has_kv_rows) {
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand, false, false, false, true>;
                static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                raise_smem(fattn_kernel, max_smem_raised[id]);
            } else {
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
                static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
                raise_smem(fattn_kernel, max_smem_raised[id]);
            }
        } else {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, use_sparse_kernel, type_K, type_V, output_partial, preserve_cand>;
            static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
            raise_smem(fattn_kernel, max_smem_raised[id]);
        }
    }

    // fork: [TILEROT] The kernel's type_K and type_V are always f16, even when launch_fattn converts a quantized cache.
    fattn_kernel_t tilerot_kernel = nullptr;
    if constexpr (!output_partial && !preserve_cand && ncols2 >= 2 && DKQ == DV && (DKQ == 128 || DKQ == 256)) {
        if (dst == ggml_cuda_fa_tilerot_root && dst->src[0]->ne[1] > 8 &&
                dst->src[1]->type == GGML_TYPE_F16 && dst->src[2]->type == GGML_TYPE_F16 && !dst->src[6] &&
                logit_softcap == 0.0f && !use_sparse && ggml_get_op_params_i32(dst, 4) == 0 && !has_kv_rows && nstages > 1) {
            tilerot_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, V_is_K_view, false, type_K, type_V, output_partial, preserve_cand,
                false, false, false, false, true>;
            static std::atomic<size_t> max_smem_raised[GGML_CUDA_MAX_DEVICES];
            raise_smem(tilerot_kernel, max_smem_raised[id]);
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (!preserve_cand && ggml_cuda_fattn_vacc32_shape(DKQ, DV, ncols, output_partial)) {
        if (logit_softcap == 0.0f && ggml_cuda_fa_vacc32() && GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) {
            fattn_kernel = ggml_cuda_fattn_vacc32_kernel<DKQ, DV, ncols1, ncols2, output_partial>(use_sparse, has_kv_rows && !use_sparse);
            static std::atomic<size_t> max_smem_raised[3][GGML_CUDA_MAX_DEVICES];
            raise_smem(fattn_kernel, max_smem_raised[use_sparse ? 2 : has_kv_rows ? 1 : 0][id]);
            static std::atomic<bool> noted;
            if (!noted.exchange(true)) {
                GGML_LOG_WARN("[VACC32] flash attention: FP32 value sums for F16 K/V (D=%d, %d query columns)\n", DKQ, ncols);
            }
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    const bool async_kv_preload = nstages == 2 && !use_sparse;
    launch_fattn<DV, ncols1, ncols2>
        (ctx, dst, fattn_kernel, nwarps, nbytes_shared_total, nbatch_fa, true, true, !output_partial, use_sparse, warp_size_host,
         partial_dst, partial_meta, 0, async_kv_preload, 0, false, SJ_FILL_ROUTE_STREAM, nullptr, tilerot_kernel);
}

template <int DKQ, int DV, int ncols1, int ncols2, bool output_partial>
static void ggml_cuda_flash_attn_ext_mma_f16_case_dispatch(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        float * partial_dst, float2 * partial_meta, bool preserve_cand = false) {
    if constexpr (ggml_cuda_fattn_mma_cand_shape(DKQ, DV, ncols1*ncols2)) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        if (ampere_mma_available(cc) && (preserve_cand || ggml_cuda_fattn_mma_cand_pair(dst->src[1]->type, dst->src[2]->type))) {
            ggml_cuda_flash_attn_ext_mma_f16_case_impl<DKQ, DV, ncols1, ncols2, output_partial, true>(ctx, dst, partial_dst, partial_meta);
            return;
        }
    }
    // Upstream pairs and unchanged shapes keep the upstream tile.
    ggml_cuda_flash_attn_ext_mma_f16_case_impl<DKQ, DV, ncols1, ncols2, output_partial>(ctx, dst, partial_dst, partial_meta);
}

template <int DKQ, int DV, int ncols1, int ncols2>
void ggml_cuda_flash_attn_ext_mma_f16_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool preserve_cand = false) {
    ggml_cuda_flash_attn_ext_mma_f16_case_dispatch<DKQ, DV, ncols1, ncols2, false>(
        ctx, dst, nullptr, nullptr, preserve_cand);
}

template <int DKQ, int DV, int ncols1, int ncols2>
void ggml_cuda_flash_attn_ext_mma_f16_partial_case(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        float * partial_dst, float2 * partial_meta) {
    GGML_ASSERT(partial_dst != nullptr && partial_meta != nullptr);
    ggml_cuda_flash_attn_ext_mma_f16_case_dispatch<DKQ, DV, ncols1, ncols2, true>(
        ctx, dst, partial_dst, partial_meta);
}


#define DECL_FATTN_MMA_F16_CASE(DKQ, DV, ncols1, ncols2)                          \
    template void ggml_cuda_flash_attn_ext_mma_f16_case                           \
    <DKQ, DV, ncols1, ncols2>(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool preserve_cand) \

#define DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(DKQ, DV, ncols)   \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 1,  1); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 2,  2); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 4,  4); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 8,  8); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/16, 16); \

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,   8)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  16)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  32)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  64)

extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 16,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 32,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  2,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 16,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  1,  8);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  2,  8);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  8);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  8);

// The number of viable configurations for Deepseek is very limited:
extern DECL_FATTN_MMA_F16_CASE(576, 512, 1, 16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 2, 16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 4, 16);

// Mistral Small 4 (DKQ=320, DV=256), GQA=32-only build:
extern DECL_FATTN_MMA_F16_CASE(320, 256,  1, 32);
extern DECL_FATTN_MMA_F16_CASE(320, 256,  2, 32);

// For GLM 4.7 Flash
extern DECL_FATTN_MMA_F16_CASE(576, 512,  4,  4);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  8,  4);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 16,  4);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  1, 32);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  2, 32);

// D=640: padded turbo KV cache for GLM-4.7 Flash (ncols2=16 only)
extern DECL_FATTN_MMA_F16_CASE(640, 512, 1, 16);
extern DECL_FATTN_MMA_F16_CASE(640, 512, 2, 16);
extern DECL_FATTN_MMA_F16_CASE(640, 512, 4, 16);
