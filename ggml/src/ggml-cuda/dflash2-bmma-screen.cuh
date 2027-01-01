#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda_runtime.h>
#endif

struct ggml_backend_buffer;
struct ggml_backend_cuda_context;
struct ggml_backend_graph_optimize_params;
struct ggml_cgraph;

// Zero-calibration 1-bit bmma (m16n8k256 xor.popc) vocabulary screen head with exact
// top-N_dense merge for DFlash-2 speculative drafting on Ampere (sm_80+).
//
// Pipeline:
//   - First-use GPU packer (gated on free VRAM >= 1024 MiB + allocation bytes,
//     clamped via Windows NVML physical-free helper when built in ggml-cuda):
//     builds immutable W_sign [n_vtiles][K/256][32][16 B], row_scale [n_vocab], and
//     normalized col_abs [K] directly from target output.weight.
//     Supports AIT5V_U2_512 (H256-rotated), Q4_K, IQ4_XS, Q4_0, Q8_0, F16, BF16, F32.
//   - Per-(device, stream) scratch buffers prevent cross-stream corruption.
//   - Stage 0: fast native Tensor-Core IMMA (u8/s8 x s8 m16n8k32 for quantized types,
//              tiled FP32 for float types) over [0, n_dense_aligned) -> top-K selection
//              + exact FP32 rescore of the dense top-64/128 finalists.
//   - Stage 1: 3-bitplane residual binary coding + bmma.xor.popc tail screen over
//              [n_dense_aligned / 16, n_vtiles) -> top-C_w candidates per warp/row.
//              Non-finite values and empty slots emit internal sentinel -1.
//   - Stage 2: exact FP32 rescore of screened tail candidates (skipping id < 0).
//   - Stage 3: exact top-K merge of dense finalists + rescored tail candidates with
//              isfinite() filtering. Direct API emits (-1, -INFINITY) sentinels by
//              default; graph fusion passes sentinel_id_neg1=false so unguarded
//              downstream consumers receive safe in-range id 0 (or id_map[0]) paired
//              with score -INFINITY.
//
// Environment controls:
//   LLAMA_DFLASH_BMMA_SCREEN=0|1   (default ON on sm_80+; off under LLAMA_DEFAULTS=legacy if unset)
//   LLAMA_DFLASH_BMMA_DENSE=<int>  (default 2048; rounded down to multiple of 16; e.g. 8192 selectable)
//   LLAMA_DFLASH_BMMA_CPW=1|2|4    (default 2; candidates per warp -> 1024/2048/4096 tail cands)

static constexpr size_t DF2_BMMA_MIN_FREE_VRAM_BYTES = 1024ULL * 1024ULL * 1024ULL; // 1024 MiB
static constexpr int    DF2_BMMA_DEFAULT_DENSE       = 2048;
static constexpr int    DF2_BMMA_DEFAULT_CPW         = 2;
static constexpr int    DF2_BMMA_MAX_ROWS            = 128;
static constexpr int    DF2_BMMA_MAX_TOPK            = 32;
static constexpr int    DF2_BMMA_MAX_K               = 8192; // AIT5V prep SMEM = 32768 + 9280 = 42048 B <= 49152 B
static constexpr int    DF2_BMMA_N_CTA               = 128;
static constexpr int    DF2_BMMA_WARPS               = 8;
static constexpr int    DF2_BMMA_N_WARPS_TOT         = DF2_BMMA_N_CTA * DF2_BMMA_WARPS; // 1024
static constexpr int    DF2_BMMA_DENSE_CHUNK         = 8192;

struct df2_bmma_screen_stage_ms {
    float prep_quant = 0.0f;
    float dense      = 0.0f;
    float bmma       = 0.0f;
    float rescore    = 0.0f;
    float merge      = 0.0f;
    float total      = 0.0f;
};

struct df2_bmma_screen_ctx {
    int          device      = -1;
    ggml_type    w_type      = GGML_TYPE_COUNT;
    const void * w_ptr       = nullptr;
    int          n_vocab     = 0;
    int          K           = 0;
    int          n_vtiles    = 0;
    int          n_g         = 0;
    size_t       w_row_bytes = 0; // 0 for slab types (AIT5V_U2_512)
    size_t       alloc_bytes = 0;

    // Immutable packed screen weights (~160.3 MiB for 202K x 6656)
    void  * w_sign           = nullptr; // uint4[n_vtiles * n_g * 32]
    float * row_scale        = nullptr; // float[n_vocab]
    float * col_abs          = nullptr; // float[K]

    // Dedicated scratch owned by this context (direct API).
    // In graph-fusion mode, scratch is allocated per (device, cudaStream_t).
    float   * h_work          = nullptr; // float[MAX_ROWS * K] (used for AIT5V H256-rotated h)
    int8_t  * h_q8            = nullptr; // int8_t[MAX_ROWS * K] (Stage-0 IMMA quantized activations)
    float   * h_xd            = nullptr; // float[MAX_ROWS * (K / 32)] (Stage-0 IMMA block scales)
    float   * h_xs            = nullptr; // float[MAX_ROWS * (K / 32)] (Stage-0 IMMA block sums)
    int32_t * h_row_valid     = nullptr; // int32_t[MAX_ROWS] (1 = all-finite row, 0 = non-finite)
    float   * dense_scores    = nullptr; // float[MAX_ROWS * DF2_BMMA_DENSE_CHUNK] (L2-resident dense scores)
    void    * h_bits          = nullptr; // uint2[3 * max_bt * n_g * 32]
    float   * h_alpha         = nullptr; // float[3 * MAX_ROWS]
    int32_t * cand_ids        = nullptr; // int32_t[MAX_ROWS * 4096]
    float   * cand_vals       = nullptr; // float[MAX_ROWS * 4096]
    int32_t * dense_part_ids  = nullptr; // int32_t[MAX_ROWS * 128]
    float   * dense_part_vals = nullptr; // float[MAX_ROWS * 128]
};

bool ggml_cuda_dflash_bmma_screen_enabled();
int  ggml_cuda_dflash_bmma_screen_dense();
int  ggml_cuda_dflash_bmma_screen_cpw();
bool ggml_cuda_dflash_bmma_screen_type_supported(ggml_type type, int64_t K, int64_t N);

uint64_t ggml_cuda_dflash_bmma_screen_fire_count();
uint64_t ggml_cuda_dflash_bmma_screen_skip_vram_count();

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Allocate and pack screen weights + scratch for w_ptr on the current CUDA device.
// Returns false cleanly (zero leak) if free VRAM < min_free_vram_bytes + alloc_bytes,
// if arguments are unsupported, or on any CUDA error.
bool ggml_cuda_dflash_bmma_screen_init(
        df2_bmma_screen_ctx & ctx,
        const void *          w_ptr,
        ggml_type             w_type,
        int                   n_vocab,
        int                   K,
        size_t                w_row_bytes,
        size_t                min_free_vram_bytes,
        cudaStream_t          stream);

void ggml_cuda_dflash_bmma_screen_free(df2_bmma_screen_ctx & ctx);

// Execute full 4-stage pipeline: prep/quant -> dense [0, n_dense_aligned) -> bmma tail ->
// exact FP32 rescore -> exact top-K merge.
// h_in: F32 [out_rows, K] on device.
// topk_ids: I32 [out_rows, top_k] on device.
// topk_vals: F32 [out_rows, top_k] on device (empty/non-finite slots get -INFINITY).
// optional id_map: I32 [n_vocab] remapping output IDs in-place (nullptr = identity).
// sentinel_id_neg1: true emits -1 for empty/non-finite slots; false emits safe in-range
//   id 0 (or id_map[0] when id_map != nullptr) paired with -INFINITY score.
// optional stage_ms: if non-null, records per-stage CUDA event timings (syncs stream).
bool ggml_cuda_dflash_bmma_screen_forward(
        df2_bmma_screen_ctx &      ctx,
        const float *              h_in,
        int                        out_rows,
        int                        top_k,
        int                        n_dense,
        int                        c_per_warp,
        float                      logit_scale,
        const int32_t *            id_map,
        int32_t *                  topk_ids,
        float *                    topk_vals,
        cudaStream_t               stream,
        df2_bmma_screen_stage_ms * stage_ms = nullptr,
        bool                       sentinel_id_neg1 = true);

// Clear cached pack/scratch/negative-cache contexts (call on shutdown or in tests).
void ggml_cuda_dflash_bmma_screen_clear_cache();

// Repack only vocab rows overlapping [byte_offset, byte_offset + byte_size) in place
// (keeping w_sign/row_scale/col_abs GPU addresses unchanged for captured CUDA graphs).
bool ggml_cuda_dflash_bmma_screen_repack_range(
        df2_bmma_screen_ctx & ctx,
        size_t                byte_offset,
        size_t                byte_size,
        cudaStream_t          stream);

// Sentinel-safe helper for callers checking selector lookups.
static inline __host__ __device__ bool df2_bmma_id_valid(int32_t id, int32_t n_vocab) {
    return id >= 0 && id < n_vocab;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

#ifndef DFLASH2_BMMA_SCREEN_STANDALONE
void ggml_cuda_dflash_bmma_screen_on_buffer_free(ggml_backend_buffer * buffer);
void ggml_cuda_dflash_bmma_screen_on_tensor_write(
        ggml_backend_buffer * buffer,
        const void *          tensor_data,
        size_t                offset,
        size_t                size,
        cudaStream_t          stream);

void ggml_cuda_dflash2_bmma_screen_optimize(
        ggml_cgraph *                        cgraph,
        ggml_backend_graph_optimize_params * params);

int ggml_cuda_try_fuse_dflash2_bmma_screen(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph *               cgraph,
        int                         i);
#endif
